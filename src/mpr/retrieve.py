"""Retrieval: text, image, or both.

Channels
    dense   CLIP text embedding of the query vs. product text embeddings (text.faiss)
    bm25    keyword match on name, category path, model number, features
    image   CLIP image embedding of the upload vs. primary product images (image.faiss)

Routes
    text         product words, no image: dense and bm25 fused with reciprocal rank fusion
    image        a photo, and the text has no product words ("what is this? how much?")
    image+text   a photo and product words: the photo picks the candidates and the words
                 re-rank them, score = image cosine + fusion_weight x word overlap
    none         nothing to search with (empty, or only question words and no image)

The first version ignored the text whenever an image was attached. Plain RRF of the image
and text lists is not the fix: on the sample, a category word in the text pulled every
product of that category above the photographed one (Hit@1 99% -> 31%). Anchoring on the
photo keeps what it found and lets the words break ties between look-alikes. Raw cosines are
kept on every hit because the guard needs calibrated scores; RRF scores are not.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
from PIL import Image

from mpr.index import Index
from mpr.text import content_tokens

RRF_K = 60
TEXT_MODES = ("dense", "bm25", "hybrid")
DEFAULT_FUSION_WEIGHT = 0.05


@dataclass
class Hit:
    row: int
    product_id: str
    score: float  # ranking score of the route; compare within one retrieval only
    text_cos: float | None = None
    image_cos: float | None = None
    bm25: float | None = None


@dataclass
class Retrieval:
    route: str
    hits: list[Hit]
    signals: dict = field(default_factory=dict)
    timings_ms: dict = field(default_factory=dict)

    @property
    def product_ids(self) -> list[str]:
        return [h.product_id for h in self.hits]


class Retriever:
    def __init__(
        self,
        index: Index,
        text_mode: str = "hybrid",
        text_with_image: bool = True,
        fusion_weight: float = DEFAULT_FUSION_WEIGHT,
        candidates: int = 50,
    ):
        if text_mode not in TEXT_MODES:
            raise ValueError(f"text_mode must be one of {TEXT_MODES}")
        self.index = index
        self.text_mode = text_mode
        self.text_with_image = text_with_image
        self.fusion_weight = fusion_weight
        self.candidates = candidates

    def _overlap(self, words: set[str], row: int) -> float:
        return len(words & self.index.keyword_tokens[row]) / len(words) if words else 0.0

    def search(
        self,
        text: str = "",
        image: Image.Image | None = None,
        k: int = 5,
        text_mode: str | None = None,
        text_with_image: bool | None = None,
        fusion_weight: float | None = None,
    ) -> Retrieval:
        text_mode = text_mode or self.text_mode
        text_with_image = self.text_with_image if text_with_image is None else text_with_image
        lam = self.fusion_weight if fusion_weight is None else fusion_weight
        idx, enc, c = self.index, self.index.encoder, self.candidates
        words = content_tokens(text)
        use_text = bool(words) and (image is None or text_with_image)
        timings: dict[str, float] = {}
        signals: dict = {"content_tokens": sorted(words)}

        text_lists: list[list[int]] = []
        text_cos: dict[int, float] = {}
        image_cos: dict[int, float] = {}
        bm25_scores: dict[int, float] = {}
        q_text = None
        image_ranked: list[int] = []

        if use_text:
            if text_mode in ("dense", "hybrid"):
                t = time.perf_counter()
                q_text = enc.encode_text([text])
                timings["encode_text"] = (time.perf_counter() - t) * 1000
                t = time.perf_counter()
                scores, rows = idx.text_index.search(q_text, min(c, idx.text_index.ntotal))
                timings["search_text"] = (time.perf_counter() - t) * 1000
                ranked = [int(r) for r in rows[0] if r >= 0]
                text_cos.update(zip(ranked, scores[0][: len(ranked)].tolist(), strict=True))
                text_lists.append(ranked)
                signals["top_text_cos"] = float(scores[0][0]) if ranked else 0.0
            if text_mode in ("bm25", "hybrid"):
                t = time.perf_counter()
                rows, scores = idx.bm25.search(text, c)
                timings["bm25"] = (time.perf_counter() - t) * 1000
                ranked = [int(r) for r in rows]
                bm25_scores.update(zip(ranked, scores.tolist(), strict=True))
                text_lists.append(ranked)
                signals["top_bm25"] = float(scores[0]) if len(scores) else 0.0

        if image is not None and idx.image_index.ntotal:
            t = time.perf_counter()
            q_image = enc.encode_images([image])
            timings["encode_image"] = (time.perf_counter() - t) * 1000
            t = time.perf_counter()
            scores, img_rows = idx.image_index.search(q_image, min(c, idx.image_index.ntotal))
            timings["search_image"] = (time.perf_counter() - t) * 1000
            for s, r in zip(scores[0], img_rows[0], strict=True):
                if r < 0:
                    continue
                prow = int(idx.image_product_rows[r])
                if prow not in image_cos:
                    image_cos[prow] = float(s)
                    image_ranked.append(prow)
            top = [image_cos[r] for r in image_ranked[:2]]
            signals["top_image_cos"] = top[0] if top else 0.0
            signals["image_margin"] = top[0] - top[1] if len(top) > 1 else top[0] if top else 0.0

        score: dict[int, float] = {}
        if image is not None and use_text:
            route = "image+text"
            for row in image_ranked:
                score[row] = image_cos[row] + lam * self._overlap(words, row)
        elif image is not None:
            route = "image"
            score = {row: image_cos[row] for row in image_ranked}
        elif use_text:
            route = "text"
            w = 1.0 / len(text_lists)
            for ranked in text_lists:
                for rank, row in enumerate(ranked):
                    score[row] = score.get(row, 0.0) + w / (RRF_K + rank + 1)
        else:
            route = "none"
        order = sorted(score, key=lambda r: (-score[r], r))[:k]

        hits = [
            Hit(
                row=row,
                product_id=str(idx.products["id"].iat[row]),
                score=score[row],
                text_cos=text_cos[row] if row in text_cos else self._exact_text_cos(q_text, row),
                image_cos=image_cos.get(row),
                bm25=bm25_scores.get(row),
            )
            for row in order
        ]
        if hits and words:
            overlaps = [self._overlap(words, h.row) for h in hits]
            signals["top_overlap"] = overlaps[0]
            signals["max_overlap"] = max(overlaps)
        else:
            signals["top_overlap"] = signals["max_overlap"] = 0.0
        return Retrieval(route=route, hits=hits, signals=signals, timings_ms=timings)

    def _exact_text_cos(self, q_text: np.ndarray | None, row: int) -> float | None:
        if q_text is None:
            return None
        return float(np.dot(q_text[0], self.index.text_index.reconstruct(int(row))))
