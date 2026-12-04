"""Evaluation. Every query and every gold label is generated from the catalog with a fixed
seed, so the benchmark is the same on every machine and needs no hand labelling.

Retrieval benchmark (`mpr results`, no language model):
    text_name          short form of a product title -> that product
    text_category      a category name ("card games") -> products in that category
    image_alt          the listing's second photo (not indexed) -> that product
    image_alt_text     the same photo plus the category name -> that product
    oov_text_holdout   name of a held-out product (kept out of the index) -> nothing
    oov_text_other     well-known products and non-shopping requests -> nothing
    oov_image_holdout  photo of a held-out product -> nothing

Products (and categories, and the out-of-catalog list) are split into dev and test by a hash.
Guard thresholds are fitted on dev and every guard number is reported on test.

End-to-end benchmark (`mpr eval`, needs a model), on test-split products only:
    qa_price, qa_category, qa_picture       text question about one product
    qa_image_price                          second photo + "how much is this?"
    qa_followup                             "tell me about X", then "how much is it?"
    qa_oov_text, qa_oov_image               must answer "not in the catalog"
A reply counts as correct only if it cites the right product AND contains the gold value
(price amount, category name or image URL) taken from the catalog.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import time
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import date
from importlib import resources
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from mpr import images, stats
from mpr.answer import Answer, Assistant
from mpr.guard import CALIBRATION_FILE, Thresholds, decide
from mpr.index import Index
from mpr.retrieve import Retrieval, Retriever
from mpr.stats import md_table, pct, rate_ci
from mpr.text import content_tokens

log = logging.getLogger(__name__)

KINDS = {
    "text_name": "short form of a product title",
    "text_category": "a category name",
    "image_alt": "second listing photo (not indexed)",
    "image_alt_text": "second photo + category name",
    "oov_text_holdout": "name of a held-out product",
    "oov_text_other": "well-known product / non-shopping request",
    "oov_image_holdout": "photo of a held-out product",
}
ANSWERABLE = ("text_name", "text_category", "image_alt", "image_alt_text")
TEXT_KINDS = ("text_name", "text_category", "oov_text_holdout", "oov_text_other")
# The configuration the assistant serves with, per query kind (image+text: the fitted weight).
PRODUCTION_CONFIG = {"image_alt": "image", "oov_image_holdout": "image"}
FUSION_GRID = (0.01, 0.02, 0.05, 0.1, 0.2, 0.5)
# Text route: CLIP's share of the RRF vote. 0 = BM25 only, 1 = CLIP only.
TEXT_CONFIGS = {
    "bm25": 0.0,
    "hybrid@0.1": 0.1,
    "hybrid@0.25": 0.25,
    "hybrid@0.5": 0.5,
    "dense": 1.0,
}
# Guard: refuse as many out-of-catalog queries as possible while passing at least this share
# of in-catalog ones (dev split). Photo answers: "confident" where top-1 precision >= target.
MIN_PASS = float(os.getenv("MPR_MIN_PASS", "0.9"))
PHOTO_PRECISION = 0.8
GUARD_TEMPLATES = (
    "Is the {x} in stock?",
    "I'm looking for the {x} for my nephew",
    "Where can I find the {x}?",
    "any details on the {x}",
    "Do you sell the {x} online",
    "{x} please",
)
K_EVAL = 10
V1_COSINE = 0.25  # the first version's fixed threshold


def split_of(key: str) -> str:
    return "dev" if int(hashlib.sha1(f"split:{key}".encode()).hexdigest()[:8], 16) % 2 else "test"


@dataclass
class Query:
    qid: str
    kind: str
    text: str
    image_ref: str | None
    gold_id: str | None
    gold_leaf: str | None
    split: str
    phrasing: str = "bare"  # bare | phrased (wrapped in a question; used by the guard only)

    @property
    def answerable(self) -> bool:
        return self.kind in ANSWERABLE


def load_out_of_catalog() -> dict:
    return yaml.safe_load(resources.files("mpr").joinpath("data/out_of_catalog.yml").read_text())


def build_queries(index: Index, n: int = 300, seed: int = 7) -> tuple[list[Query], dict]:
    rng = np.random.default_rng(seed)
    P, H = index.products, index.holdout
    notes: dict = {}

    def take(frame: pd.DataFrame) -> pd.DataFrame:
        if len(frame) <= n:
            return frame
        return frame.iloc[np.sort(rng.choice(len(frame), n, replace=False))]

    names = P["short_name"].str.lower()
    name_counts = names.value_counts()
    unique = P[names.map(name_counts) == 1]
    notes["text_name_ambiguous_dropped"] = int(len(P) - len(unique))
    queries: list[Query] = []
    for p in take(unique).itertuples():
        queries.append(
            Query(f"name-{p.id}", "text_name", p.short_name, None, p.id, None, split_of(p.id))
        )

    leaf_counts = P["leaf_category"].value_counts()
    leaves = pd.DataFrame({"leaf": leaf_counts[leaf_counts >= 5].index})
    for leaf in take(leaves)["leaf"]:
        queries.append(
            Query(f"cat-{leaf}", "text_category", leaf.lower(), None, None, leaf, split_of(leaf))
        )

    imaged = set(index.image_rows["product_row"].tolist())
    with_alt = P[[i in imaged and len(u) > 1 for i, u in enumerate(P["image_urls"])]]
    for p in take(with_alt).itertuples():
        alt = p.image_urls[1]
        queries.append(Query(f"img-{p.id}", "image_alt", "", alt, p.id, None, split_of(p.id)))
        queries.append(
            Query(
                f"imgtxt-{p.id}",
                "image_alt_text",
                p.leaf_category.lower(),
                alt,
                p.id,
                None,
                split_of(p.id),
            )
        )

    known = set(names)
    h_unique = H[~H["short_name"].str.lower().isin(known)]
    notes["oov_holdout_name_collisions_dropped"] = int(len(H) - len(h_unique))
    for p in take(h_unique).itertuples():
        queries.append(
            Query(
                f"oovname-{p.id}",
                "oov_text_holdout",
                p.short_name,
                None,
                None,
                None,
                split_of(p.id),
            )
        )
    # Variants often share a main photo across ids; such a "held-out" photo is in the index.
    photos = held_out_photos(index)
    notes["oov_holdout_photo_collisions_dropped"] = int(
        H["primary_image"].notna().sum() - len(photos)
    )
    for p in take(photos).itertuples():
        queries.append(
            Query(
                f"oovimg-{p.id}",
                "oov_image_holdout",
                "",
                p.primary_image,
                None,
                None,
                split_of(p.id),
            )
        )

    oov = load_out_of_catalog()
    dropped = []
    for text in oov["products"] + oov["other"]:
        words = content_tokens(text)
        if words and any(words <= kw for kw in index.keyword_tokens):
            dropped.append(text)
            continue
        queries.append(
            Query(f"oov-{text}", "oov_text_other", text, None, None, None, split_of(text))
        )
    notes["oov_other_collisions_dropped"] = dropped

    # Every text query once more inside a question, so the guard is fitted on the kind of
    # sentence it will see. These templates differ from the end-to-end questions on purpose.
    phrased = []
    for q in queries:
        if q.kind in TEXT_KINDS:
            t = GUARD_TEMPLATES[
                int(hashlib.sha1(q.qid.encode()).hexdigest()[:8], 16) % len(GUARD_TEMPLATES)
            ]
            phrased.append(Query(q.qid + "~phrased", q.kind, t.format(x=q.text), None,
                                 q.gold_id, q.gold_leaf, q.split, "phrased"))  # fmt: skip
    return queries + phrased, notes


def held_out_photos(index: Index) -> pd.DataFrame:
    """Held-out products whose primary photo is not also a photo of an indexed product."""
    indexed = {u for urls in index.products["image_urls"] for u in urls}
    H = index.holdout
    has = H["primary_image"].map(lambda u: isinstance(u, str) and bool(u) and u not in indexed)
    return H[has]


class QueryImages:
    """Fetches all query images once (cached on disk), decodes one at a time."""

    def __init__(self, index: Index, refs: list[str], cache_dir: Path):
        self.base = index.catalog_dir
        self.files, self.failed = images.prefetch(refs, self.base, cache_dir)

    def get(self, ref: str):
        if ref not in self.files:
            return None
        try:
            return images.open_rgb(self.files[ref])
        except images.ImageError:
            self.failed[ref] = "not_an_image"
            return None


def _configs(kind: str) -> list[tuple[str, dict]]:
    if kind in TEXT_KINDS:
        return [
            (name, {"text_mode": "hybrid", "dense_weight": w}) for name, w in TEXT_CONFIGS.items()
        ]
    if kind == "image_alt_text":
        return [("image", {"text_with_image": False})] + [
            (f"fusion@{w:g}", {"fusion_weight": w}) for w in FUSION_GRID
        ]
    return [("image", {})]


class MemoEncoder:
    """Encodes each query text and query image once, however many configurations use it."""

    def __init__(self, encoder):
        self.encoder, self.name, self.dim = encoder, encoder.name, encoder.dim
        self.texts: dict[str, np.ndarray] = {}
        self.images: dict[int, np.ndarray] = {}

    def encode_text(self, texts):
        missing = [t for t in dict.fromkeys(texts) if t not in self.texts]
        if missing:
            self.texts.update(zip(missing, self.encoder.encode_text(missing), strict=True))
        return np.stack([self.texts[t] for t in texts])

    def encode_images(self, imgs):
        missing = [im for im in imgs if id(im) not in self.images]
        if missing:
            vecs = self.encoder.encode_images(missing)
            self.images.update({id(im): v for im, v in zip(missing, vecs, strict=True)})
        return np.stack([self.images[id(im)] for im in imgs])


def run_retrieval(
    index: Index, queries: list[Query], qimages: QueryImages, serve_k: int = 5
) -> pd.DataFrame:
    """Search at k = 10 for the ranking metrics; guard signals are taken at the serving k."""
    memo = MemoEncoder(index.encoder)
    retriever = Retriever(index, encoder=memo)
    leaves = index.products["leaf_category"]
    rows = []
    t0 = time.perf_counter()
    for i, q in enumerate(queries, start=1):
        if i % 200 == 0:
            log.info("retrieval: %d/%d queries (%.0fs)", i, len(queries), time.perf_counter() - t0)
        memo.images.clear()  # one image per query; texts repeat across queries and stay cached
        image = qimages.get(q.image_ref) if q.image_ref else None
        if q.image_ref and image is None:
            continue
        for config, kwargs in _configs(q.kind):
            r = retriever.search(q.text, image, k=K_EVAL, **kwargs)
            ids = r.product_ids
            gold_rank = ids.index(q.gold_id) + 1 if q.gold_id in ids else None
            gold_hit = next((h for h in r.hits if h.product_id == q.gold_id), None)
            words = set(r.signals.get("content_tokens", []))
            served = r.hits[:serve_k]
            overlap = max((retriever._overlap(words, h.row) for h in served), default=0.0)
            cat_p5 = None
            if q.gold_leaf:
                top = [leaves.iat[h.row] for h in r.hits[:5]]
                cat_p5 = sum(t == q.gold_leaf for t in top) / max(len(top), 1)
            rows.append({
                "qid": q.qid, "kind": q.kind, "split": q.split, "config": config, "phrasing": q.phrasing,
                "production": config == PRODUCTION_CONFIG.get(q.kind, "hybrid"),
                "route": r.route, "n_hits": len(served), "gold_rank": gold_rank,
                "cat_top1": None if not q.gold_leaf else bool(r.hits) and leaves.iat[r.hits[0].row] == q.gold_leaf,
                "cat_p5": cat_p5,
                "gold_image_cos": gold_hit.image_cos if gold_hit else None,
                "top_text_cos": r.signals.get("top_text_cos"),
                "top_image_cos": r.signals.get("top_image_cos"),
                "max_overlap": overlap if words else 0.0,
                "max_coverage": max((retriever._coverage(q.text, h.row) for h in served), default=0.0),
                "image_margin": r.signals.get("image_margin"),
                "latency_ms": sum(r.timings_ms.values()),
            })  # fmt: skip
    return pd.DataFrame(rows)


def _hit(df: pd.DataFrame, k: int) -> pd.Series:
    return df["gold_rank"].notna() & (df["gold_rank"] <= k)


def retrieval_metrics(df: pd.DataFrame) -> pd.DataFrame:
    out = []
    for (kind, config), g in df[df["kind"].isin(ANSWERABLE)].groupby(
        ["kind", "config"], sort=False
    ):
        n = len(g)
        if kind == "text_category":
            k1 = int(g["cat_top1"].sum())
            out.append({"kind": kind, "config": config, "n": n, "hit1": k1 / n, "hit1_ci": rate_ci(k1, n),
                        "hit5": float(g["cat_p5"].mean()), "mrr10": float("nan"), "metric": "category"})  # fmt: skip
            continue
        k1, k5 = int(_hit(g, 1).sum()), int(_hit(g, 5).sum())
        rr = g["gold_rank"].map(lambda r: 0.0 if pd.isna(r) else 1.0 / r)
        out.append({"kind": kind, "config": config, "n": n, "hit1": k1 / n, "hit1_ci": rate_ci(k1, n),
                    "hit5": k5 / n, "mrr10": float(rr.mean()), "metric": "product"})  # fmt: skip
    return pd.DataFrame(out)


def paired(df: pd.DataFrame, kind: str, a: str, b: str) -> dict | None:
    g = df[df["kind"] == kind]
    ga = g[g["config"] == a].set_index("qid")
    gb = g[g["config"] == b].set_index("qid")
    common = ga.index.intersection(gb.index)
    if not len(common):
        return None
    if kind == "text_category":
        xa, xb = ga.loc[common, "cat_top1"].astype(bool), gb.loc[common, "cat_top1"].astype(bool)
    else:
        xa, xb = _hit(ga.loc[common], 1), _hit(gb.loc[common], 1)
    return {"kind": kind, "a": a, "b": b, "n": len(common), "a_hit1": float(xa.mean()),
            "b_hit1": float(xb.mean()), **stats.mcnemar_exact(xa.tolist(), xb.tolist())}  # fmt: skip


def _kind_hit1(g: pd.DataFrame) -> float:
    if not len(g):
        return float("nan")
    if g["kind"].iat[0] == "text_category":
        return float(g["cat_top1"].astype(bool).mean())
    return float(_hit(g, 1).mean())


def fit_text_config(df: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    """Hit@1 of each text configuration (mean of name and category lookup); chosen on dev."""
    rows = []
    for config, w in TEXT_CONFIGS.items():
        row = {"config": config, "dense_weight": w}
        for split in ("dev", "test"):
            parts = [
                _kind_hit1(
                    df[(df["kind"] == k) & (df["config"] == config) & (df["split"] == split)]
                )
                for k in ("text_name", "text_category")
            ]
            row[f"{split}_name"], row[f"{split}_category"] = parts
            row[f"{split}_mean"] = (
                float(np.nanmean(parts)) if not all(np.isnan(parts)) else float("nan")
            )
        rows.append(row)
    sweep = pd.DataFrame(rows)
    ranked = sweep.sort_values(["dev_mean", "dense_weight"], ascending=[False, True])
    return sweep, str(ranked.iloc[0]["config"])


def fit_fusion_weight(df: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    """Hit@1 of each image+text weight on dev and test; the weight is chosen on dev."""
    g = df[(df["kind"] == "image_alt_text") & df["config"].str.startswith("fusion@")]
    rows = []
    for config, gc in g.groupby("config"):
        w = float(config.split("@")[1])
        rows.append({"weight": w, **{f"{s}_hit1": float(_hit(gc[gc["split"] == s], 1).mean())
                                     for s in ("dev", "test")}})  # fmt: skip
    sweep = pd.DataFrame(rows, columns=["weight", "dev_hit1", "test_hit1"]).sort_values("weight")
    if sweep.empty:
        return sweep, FUSION_GRID[2]
    best = sweep.sort_values(["dev_hit1", "weight"], ascending=[False, True]).iloc[0]["weight"]
    return sweep, float(best)


# -- guard ---------------------------------------------------------------------------------
def _as_retrieval(row) -> Retrieval:
    signals = {
        k: row[k]
        for k in ("top_text_cos", "top_image_cos", "max_overlap", "max_coverage")
        if pd.notna(row[k])
    }
    return Retrieval(route=row["route"], hits=[None] * int(row["n_hits"]), signals=signals)


def answers(prod: pd.DataFrame, th: Thresholds | None) -> pd.Series:
    """Would the assistant pass these queries to the model? None = no guard at all."""
    if th is None:
        return prod["n_hits"] > 0
    return prod.apply(lambda r: decide(_as_retrieval(r), th)[0], axis=1)


def v1_rule(prod: pd.DataFrame) -> pd.Series:
    """The first version: answer whenever the top CLIP cosine is >= 0.25.

    Its cosine is always CLIP's, so text queries use `clip_text_cos` (the CLIP-only run of
    the same query) even when the served text configuration is BM25 only."""
    text_cos = prod["clip_text_cos"] if "clip_text_cos" in prod else prod["top_text_cos"]
    cos = prod["top_image_cos"].where(prod["route"].str.startswith("image"), text_cos)
    return (prod["n_hits"] > 0) & (cos.fillna(0) >= V1_COSINE)


def _balanced(pred: pd.Series, answerable: pd.Series) -> float:
    tpr = pred[answerable].mean() if answerable.any() else 1.0
    tnr = (~pred[~answerable]).mean() if (~answerable).any() else 1.0
    return float((tpr + tnr) / 2)


def _grid(values: pd.Series, steps: int, digits: int) -> list[float]:
    """Candidate thresholds: 0 and the quantiles of the observed scores."""
    v = values.dropna().to_numpy(dtype=float)
    if not len(v):
        return [0.0]
    return sorted({0.0, *np.round(np.quantile(v, np.linspace(0, 1, steps)), digits).tolist()})


def _constrained(pred: pd.Series, answerable: pd.Series) -> tuple[bool, float, float]:
    """(feasible, out-of-catalog refused, in-catalog passed) for one candidate threshold."""
    passed = float(pred[answerable].mean()) if answerable.any() else 1.0
    refused = float((~pred[~answerable]).mean()) if (~answerable).any() else 0.0
    return passed >= MIN_PASS, refused, passed


def calibrate(prod: pd.DataFrame) -> tuple[Thresholds, dict]:
    """Per route: the threshold that refuses the most out-of-catalog dev queries while still
    passing >= MIN_PASS of the in-catalog ones (ties: the one that passes more)."""
    dev = prod[prod["split"] == "dev"]
    text = dev[dev["kind"].isin(TEXT_KINDS)]
    t_ans = text["kind"].isin(ANSWERABLE)
    searched = (text["n_hits"] > 0) & (text["route"] != "none")  # decide() refuses the rest
    best = (False, -1.0, -1.0, 0.0, 0.0)
    best = (False, -1.0, -1.0, 0.0, 0.0, 1.0)
    for o in (0.0, 0.25, 1 / 3, 0.5, 2 / 3, 0.75, 1.0):
        for cov in (0.5, 0.6, 0.75, 0.8, 1.0, 1.01):  # 1.01 = coverage check off
            words = (text["max_overlap"] >= o - 1e-9) | (text["max_coverage"] >= cov - 1e-9)
            for c in _grid(text["top_text_cos"], 21, 3):
                pred = searched & words & (text["top_text_cos"].fillna(1.0) >= c)
                ok, refused, passed = _constrained(pred, t_ans)
                if ok and (refused, passed) > (best[1], best[2]):
                    best = (ok, refused, passed, o, c, cov)
    img = dev[dev["kind"].isin(("image_alt", "oov_image_holdout"))]
    i_ans = img["kind"].eq("image_alt")
    best_i = (False, -1.0, -1.0, 0.0)
    for c in _grid(img["top_image_cos"], 41, 4):
        ok, refused, passed = _constrained(img["top_image_cos"].fillna(0) >= c, i_ans)
        if ok and (refused, passed) > (best_i[1], best_i[2]):
            best_i = (ok, refused, passed, c)

    # Photo confidence: lowest cosine above which top-1 is right >= PHOTO_PRECISION of the time.
    alt = dev[dev["kind"] == "image_alt"]
    confident = 1.01
    for c in _grid(alt["top_image_cos"], 41, 4):
        sel = alt[alt["top_image_cos"] >= c]
        if len(sel) >= 20 and _hit(sel, 1).mean() >= PHOTO_PRECISION:
            confident = float(c)
            break
    th = Thresholds(
        min_overlap=round(float(best[3]), 4), min_coverage=round(float(best[5]), 4),
        text_cos=float(best[4]), image_cos=float(best_i[3]),
        image_confident_cos=confident,
        source=f"calibrated {date.today().isoformat()} on {len(dev):,} dev queries",
    )  # fmt: skip
    return th, {"min_pass": MIN_PASS, "text_dev_refused": best[1], "text_dev_passed": best[2],
                "image_dev_refused": best_i[1], "image_dev_passed": best_i[2],
                "dev_text_queries": len(text), "dev_image_queries": len(img)}  # fmt: skip


def photo_confidence(prod: pd.DataFrame, th: Thresholds) -> dict:
    """Test split: how often a photo answer is flagged uncertain, and Hit@1 in each group."""
    test = prod[prod["split"] == "test"]
    alt = test[test["kind"] == "image_alt"]
    conf = alt["top_image_cos"] >= th.image_confident_cos
    oov = test[test["kind"] == "oov_image_holdout"]
    return {
        "threshold": th.image_confident_cos,
        "in_catalog_confident_share": float(conf.mean()) if len(alt) else float("nan"),
        "hit1_confident": float(_hit(alt[conf], 1).mean()) if conf.any() else float("nan"),
        "hit1_uncertain": float(_hit(alt[~conf], 1).mean()) if (~conf).any() else float("nan"),
        "n_confident": int(conf.sum()), "n_uncertain": int((~conf).sum()),
        "oov_flagged_uncertain": float((oov["top_image_cos"] < th.image_confident_cos).mean()) if len(oov) else float("nan"),
    }  # fmt: skip


def guard_table(prod: pd.DataFrame, th: Thresholds) -> pd.DataFrame:
    test = prod[prod["split"] == "test"].copy()
    policies = {
        "no guard": answers(test, None),
        "v1: cosine >= 0.25": v1_rule(test),
        "default thresholds": answers(test, Thresholds()),
        "calibrated (this run)": answers(test, th),
    }
    rows = []
    for (policy, pred), phrasing in [
        (p, ph) for p in policies.items() for ph in ("bare", "phrased")
    ]:
        row = {"policy": policy, "phrasing": phrasing}
        for kind in KINDS:
            # photo queries have no phrasing variant: show them on the bare row only
            mask = (test["kind"] == kind) & (
                test["phrasing"].eq(phrasing) if kind in TEXT_KINDS else phrasing == "bare"
            )
            n = int(mask.sum())
            k = int(pred[mask].sum()) if kind in ANSWERABLE else int((~pred[mask]).sum())
            row[kind] = rate_ci(k, n)
            row[f"{kind}_rate"] = k / n if n else float("nan")
        sel = (
            test["phrasing"].eq(phrasing) if phrasing == "phrased" else test["phrasing"].eq("bare")
        )
        row["balanced"] = _balanced(pred[sel], test["kind"].isin(ANSWERABLE)[sel])
        rows.append(row)
    return pd.DataFrame(rows)


# -- report --------------------------------------------------------------------------------
def run_results(index: Index, out: Path, cache_dir: Path, n: int = 300, seed: int = 7,
                write_guard: bool = True) -> dict:  # fmt: skip
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    queries, notes = build_queries(index, n=n, seed=seed)
    refs = [q.image_ref for q in queries if q.image_ref]
    log.info("%d queries; fetching %d query images", len(queries), len(set(refs)))
    qimages = QueryImages(index, refs, cache_dir)
    df = run_retrieval(index, queries, qimages)
    bare_df = df[df["phrasing"] == "bare"]
    text_sweep, text_config = fit_text_config(bare_df)
    sweep, weight = fit_fusion_weight(bare_df)
    is_text = df["kind"].isin(TEXT_KINDS)
    df.loc[is_text, "production"] = df.loc[is_text, "config"] == text_config
    fused = df["kind"] == "image_alt_text"
    df.loc[fused, "production"] = df.loc[fused, "config"] == f"fusion@{weight:g}"
    # Both choices were made on dev, so every retrieval number is reported on test.
    test = bare_df[bare_df["split"] == "test"]
    shown = ~test["kind"].eq("image_alt_text") | test["config"].isin(
        ["image", f"fusion@{weight:g}"]
    )
    metrics = retrieval_metrics(test[shown])
    prod = df[df["production"]].copy()
    clip_cos = df[df["config"] == "dense"].set_index("qid")["top_text_cos"]
    prod["clip_text_cos"] = prod["qid"].map(clip_cos)
    th, calib = calibrate(prod)
    th.fusion_weight = weight
    th.dense_weight = TEXT_CONFIGS[text_config]
    th.index_fingerprint = index.manifest["fingerprint"]
    gtable = guard_table(prod, th)
    photo = photo_confidence(prod, th)
    if write_guard:
        th.save(index.dir / CALIBRATION_FILE)
    others = [c for c in ("dense", "hybrid@0.5", "bm25") if c != text_config]
    comparisons = [c for c in (
        *(paired(test, "text_name", text_config, o) for o in others),
        *(paired(test, "text_category", text_config, o) for o in others),
        paired(test, "image_alt_text", f"fusion@{weight:g}", "image"),
    ) if c]  # fmt: skip

    alt = df[(df["kind"] == "image_alt") & (df["config"] == "image")]
    near = alt["gold_image_cos"].fillna(0) >= 0.98
    alt_far = alt[~near]
    m, q = index.manifest, index.quality()
    summary = {
        "encoder": m["encoder"],
        "catalog_rows": q["rows_in"], "products_kept": q["kept"], "quarantined": q["quarantined"],
        "products_indexed": m["counts"]["products_indexed"], "held_out": m["counts"]["products_held_out"],
        "images_indexed": m["counts"]["images_indexed"], "image_failures": m["counts"]["image_failures"],
        "queries": dict(Counter(qq.kind for qq in queries)),
        "query_image_failures": len(qimages.failed),
        "guard": asdict(th), "calibration": calib,
        "alt_images_near_identical_share": float(near.mean()) if len(alt) else None,
        "alt_image_hit1_excluding_near_identical": float(_hit(alt_far, 1).mean()) if len(alt_far) else None,
        "runtime_s": round(time.perf_counter() - t0, 1),
    }  # fmt: skip
    served = {text_config, f"fusion@{weight:g}", "image"}
    for r in metrics.itertuples():  # test split; "served" = the configuration in production
        summary[f"{r.kind}_{r.config.replace('@', '_')}_hit1"] = r.hit1
        if r.config in served and not (r.kind == "image_alt_text" and r.config == "image"):
            summary[f"{r.kind}_served_hit1"] = r.hit1
            summary[f"{r.kind}_served_hit5"] = r.hit5
    summary["fusion_weight"] = weight
    summary["text_config"] = text_config
    summary["dense_weight"] = TEXT_CONFIGS[text_config]
    summary["photo_confidence"] = photo
    for phrasing, suffix in (("bare", ""), ("phrased", "_phrased")):
        rows_ = gtable[gtable["phrasing"] == phrasing].set_index("policy")
        for kind in KINDS:
            summary[f"guard_test_{kind}{suffix}"] = rows_.loc[
                "calibrated (this run)", f"{kind}_rate"
            ]
            summary[f"v1_test_{kind}{suffix}"] = rows_.loc["v1: cosine >= 0.25", f"{kind}_rate"]

    df.to_csv(out / "retrieval_by_query.csv", index=False)
    metrics.to_csv(out / "retrieval_metrics.csv", index=False)
    gtable.to_csv(out / "guard_test.csv", index=False)
    pd.DataFrame(comparisons).to_csv(out / "paired_comparisons.csv", index=False)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    sweep.to_csv(out / "fusion_weight_sweep.csv", index=False)
    text_sweep.to_csv(out / "text_config_sweep.csv", index=False)
    latency = measure_latency(index, queries, qimages, weight, TEXT_CONFIGS[text_config])
    latency.to_csv(out / "latency.csv", index=False)
    (out / "RESULTS.md").write_text(_results_md(index, q, queries, notes, metrics, comparisons,
                                                gtable, th, calib, latency, summary, sweep,
                                                text_sweep, text_config, photo))  # fmt: skip
    return summary


def measure_latency(
    index: Index,
    queries: list[Query],
    qimages: QueryImages,
    weight: float,
    dense_weight: float = 0.5,
    n: int = 100,
) -> pd.DataFrame:
    """Per-query latency as served: a fresh retriever, nothing pre-encoded."""
    retriever = Retriever(index, fusion_weight=weight, dense_weight=dense_weight)
    rows = []
    for kind in ("text_name", "image_alt", "image_alt_text"):
        for q in [x for x in queries if x.kind == kind][:n]:
            image = qimages.get(q.image_ref) if q.image_ref else None
            if q.image_ref and image is None:
                continue
            t = time.perf_counter()
            r = retriever.search(q.text, image, k=5)
            rows.append({"route": r.route, "latency_ms": (time.perf_counter() - t) * 1000})
    return pd.DataFrame(rows, columns=["route", "latency_ms"])


def _results_md(
    index, q, queries, notes, metrics, comparisons, gtable, th, calib, latency, summary, sweep,
    text_sweep, text_config, photo,
) -> str:  # fmt: skip
    m = index.manifest
    c = m["counts"]
    parts = [
        "# Results",
        "",
        f"Generated by `mpr results` from `{m['catalog_file']}` with encoder `{m['encoder']}`. "
        "Do not edit by hand.",
        "",
        "## Catalog",
        "",
        md_table(
            ["", "rows"],
            [
                ["raw rows", q["rows_in"]],
                ["kept", q["kept"]],
                ["quarantined", q["quarantined"]],
                *[[f"  {r}", v] for r, v in q["drop_reasons"].items()],
                *[[f"kept, flagged {f}", v] for f, v in q["flags"].items()],
            ],
        ),  # fmt: skip
        "",
        f"{len(q['empty_columns'])} of the raw columns are empty in every row: "
        + ", ".join(f"`{x}`" for x in q["empty_columns"])
        + ".",
        f"{q['leaf_categories']:,} leaf categories. Top categories: "
        + ", ".join(f"{k} ({v:,})" for k, v in q["top_categories"].items())
        + ".",
        "",
        "## Index",
        "",
        md_table(
            ["", ""],
            [
                ["products indexed", c["products_indexed"]],
                [f"held out of the index ({m['holdout_pct']}%)", c["products_held_out"]],
                ["primary images indexed", c["images_indexed"]],
                ["image failures", c["image_failures"]],
                *[[f"  {k}", v] for k, v in m["image_failure_reasons"].items()],
                ["build time (s)", m["timings_s"]["total"]],
            ],
        ),  # fmt: skip
        "",
        "## Benchmark",
        "",
        md_table(
            ["kind", "what the query is", "dev", "test"],
            [
                [
                    k,
                    d,
                    sum(
                        1
                        for x in queries
                        if x.kind == k and x.split == "dev" and x.phrasing == "bare"
                    ),
                    sum(
                        1
                        for x in queries
                        if x.kind == k and x.split == "test" and x.phrasing == "bare"
                    ),
                ]
                for k, d in KINDS.items()
            ],
        ),  # fmt: skip
        "",
        f"Dropped as ambiguous: {notes['text_name_ambiguous_dropped']:,} products whose short "
        f"name is shared with another product; {notes['oov_holdout_name_collisions_dropped']:,} "
        "held-out products whose short name matches an indexed product; "
        f"{notes['oov_holdout_photo_collisions_dropped']:,} held-out products whose photo is "
        "also an indexed product's photo; "
        f"{len(notes['oov_other_collisions_dropped'])} out-of-catalog queries that collide with "
        f"the catalog ({', '.join(notes['oov_other_collisions_dropped']) or 'none'}). "
        f"Query images that could not be fetched: {summary['query_image_failures']}. "
        'Each text query also runs once inside a question ("Is the ... in stock?", '
        '"I\'m looking for the ... for my nephew"); those phrased copies are used only by the '
        "guard, and their templates are not the end-to-end ones.",
        "",
        "## Retrieval (test split, k = 10)",
        "",
        "The text configuration and the photo + words weight are chosen on dev (sweeps below), "
        "so everything here is on test. Category rows: Hit@1 = the top product is in the "
        "category; the Hit@5 column holds precision@5 (share of the top 5 in the category).",
        "",
        md_table(
            ["kind", "config", "n", "Hit@1 (95% CI)", "Hit@5", "MRR@10"],
            [
                [
                    r.kind,
                    r.config,
                    r.n,
                    r.hit1_ci,
                    pct(r.hit5),
                    "–" if np.isnan(r.mrr10) else f"{r.mrr10:.3f}",
                ]
                for r in metrics.itertuples()
            ],
        ),  # fmt: skip
        "",
        f"Text: CLIP's share of the RRF vote with BM25 (0 = BM25 only, 1 = CLIP only). "
        f"Chosen on dev by mean Hit@1 over name and category lookup: `{text_config}`.",
        "",
        md_table(
            ["config", "CLIP share", "dev name", "dev category", "test name", "test category"],
            [
                [
                    r.config + (" (chosen)" if r.config == text_config else ""),
                    f"{r.dense_weight:g}",
                    pct(r.dev_name),
                    pct(r.dev_category),
                    pct(r.test_name),
                    pct(r.test_category),
                ]
                for r in text_sweep.itertuples()
            ],
        ),  # fmt: skip
        "",
        "Paired comparisons on the same test queries (Hit@1, exact McNemar):",
        "",
        md_table(
            ["kind", "A", "B", "n", "A", "B", "only A", "only B", "p"],
            [
                [
                    x["kind"],
                    x["a"],
                    x["b"],
                    x["n"],
                    pct(x["a_hit1"]),
                    pct(x["b_hit1"]),
                    x["only_a"],
                    x["only_b"],
                    f"{x['p']:.3g}",
                ]
                for x in comparisons
            ],
        ),  # fmt: skip
        "",
        f"Image + text: the photo picks the candidates and the words re-rank them "
        f"(image cosine + w x word overlap). w = {th.fusion_weight:g} was chosen on dev:",
        "",
        md_table(
            ["w", "dev Hit@1", "test Hit@1"],
            [
                [
                    f"{r.weight:g}" + (" (chosen)" if r.weight == th.fusion_weight else ""),
                    pct(r.dev_hit1),
                    pct(r.test_hit1),
                ]
                for r in sweep.itertuples()
            ],
        ),  # fmt: skip
        "",
        "Second listing photos that are near-copies of the indexed one (cosine >= 0.98): "
        f"{pct(summary['alt_images_near_identical_share'])}. Image Hit@1 without them: "
        f"{pct(summary['alt_image_hit1_excluding_near_identical'])}.",
        "",
        "## Guard (test split)",
        "",
        f"Fitted on dev: refuse as many out-of-catalog queries as possible while passing at "
        f"least {calib['min_pass']:.0%} of in-catalog ones, bare and phrased queries together. "
        f"A text query passes if >= {th.min_overlap:.2f} of its product words are in a top-5 "
        f"product's name or category, or >= {min(th.min_coverage, 1.0):.2f} of a top-5 product's "
        "short name is in the query"
        + (" (coverage check off)" if th.min_coverage > 1 else "")
        + f", and the text cosine is >= {th.text_cos:.3f}. Photos: image cosine >= "
        f"{th.image_cos:.3f} (dev: text refuses {pct(calib['text_dev_refused'])} and passes "
        f"{pct(calib['text_dev_passed'])}; image refuses {pct(calib['image_dev_refused'])} and "
        f"passes {pct(calib['image_dev_passed'])}). Answerable kinds show the share passed to "
        "the model; out-of-catalog kinds show the share refused.",
        "",
        md_table(
            ["policy", "phrasing", *KINDS, "balanced acc."],
            [
                [r["policy"], r["phrasing"], *[r[k] for k in KINDS], f"{r['balanced']:.3f}"]
                for _, r in gtable.iterrows()
            ],
        ),  # fmt: skip
        "",
        "## Photo answers (test split)",
        "",
        "A photo of a product the catalog does not carry is about as close to its nearest "
        "catalog photo as a second photo of a product it does carry, so a threshold cannot "
        "refuse one without refusing the other (table above). The image cosine does predict "
        f"whether the top match is right: above {photo['threshold']:.3f} (fitted on dev for "
        f">= {PHOTO_PRECISION:.0%} top-1 precision) an answer is confident; below it the answer "
        "is flagged `uncertain_image` and gets a fixed reply instead of the model: the photo "
        "may show a product the catalog does not carry, followed by the 3 closest items with "
        "prices.",
        "",
        md_table(
            ["", ""],
            [
                [
                    "in-catalog photos answered confidently",
                    f"{pct(photo['in_catalog_confident_share'])} ({photo['n_confident']})",
                ],
                ["Hit@1 when confident", pct(photo["hit1_confident"])],
                [
                    "Hit@1 when flagged uncertain",
                    f"{pct(photo['hit1_uncertain'])} ({photo['n_uncertain']})",
                ],
                ["out-of-catalog photos flagged uncertain", pct(photo["oov_flagged_uncertain"])],
            ],
        ),  # fmt: skip
        "",
        "## Retrieval latency (encode + search, per query, as served)",
        "",
        md_table(
            ["route", "n", "p50 ms", "p95 ms"],
            [
                [
                    route,
                    len(g),
                    stats.percentile(g["latency_ms"].tolist(), 0.5),
                    stats.percentile(g["latency_ms"].tolist(), 0.95),
                ]
                for route, g in latency.groupby("route")
            ],
        ),  # fmt: skip
        "",
    ]
    return "\n".join(parts)


# -- end to end ----------------------------------------------------------------------------
_AMOUNT = re.compile(r"\$\s*(\d[\d,]*(?:\.\d+)?)")
QA_KINDS = ("qa_price", "qa_category", "qa_picture", "qa_image_price", "qa_followup",
            "qa_oov_text", "qa_oov_image")  # fmt: skip


def build_qa(index: Index, n: int = 20, seed: int = 11) -> list[dict]:
    rng = np.random.default_rng(seed)
    P, H = index.products, index.holdout
    test = P[P["id"].map(split_of) == "test"]
    names = P["short_name"].str.lower()
    test = test[test["short_name"].str.lower().map(names.value_counts()) == 1]
    priced = test[test["price_min"].notna()]
    imaged = set(index.image_rows["product_row"].tolist())
    with_alt = priced[[index.row_of_id[i] in imaged and len(u) > 1 for i, u in zip(priced["id"], priced["image_urls"], strict=True)]]  # fmt: skip
    h_test = H[(H["id"].map(split_of) == "test") & ~H["short_name"].str.lower().isin(set(names))]

    def take(frame):
        if len(frame) <= n:
            return frame
        return frame.iloc[np.sort(rng.choice(len(frame), n, replace=False))]

    items = []
    for p in take(priced).itertuples():
        items.append(
            {
                "kind": "qa_price",
                "question": f"How much does the {p.short_name} cost?",
                "gold_id": p.id,
            }
        )
    for p in take(test).itertuples():
        items.append(
            {
                "kind": "qa_category",
                "question": f"What category is the {p.short_name} listed in?",
                "gold_id": p.id,
            }
        )
    for p in take(test[test["primary_image"].notna()]).itertuples():
        items.append(
            {
                "kind": "qa_picture",
                "question": f"Can you show me a picture of the {p.short_name}?",
                "gold_id": p.id,
            }
        )
    for p in take(with_alt).itertuples():
        items.append(
            {
                "kind": "qa_image_price",
                "question": "How much is this?",
                "image_ref": p.image_urls[1],
                "gold_id": p.id,
            }
        )
    for p in take(priced).itertuples():
        items.append(
            {
                "kind": "qa_followup",
                "pre": f"Tell me about the {p.short_name}.",
                "question": "How much is it?",
                "gold_id": p.id,
            }
        )
    oov = [f"How much does the {p.short_name} cost?" for p in h_test.itertuples()]
    oov += [
        f"Do you have the {t}?" for t in load_out_of_catalog()["products"] if split_of(t) == "test"
    ]
    for text in (
        [oov[i] for i in np.sort(rng.choice(len(oov), min(n, len(oov)), replace=False))]
        if oov
        else []
    ):
        items.append({"kind": "qa_oov_text", "question": text, "gold_id": None})
    photos = held_out_photos(index)
    for p in take(h_test[h_test["id"].isin(photos["id"])]).itertuples():
        items.append({"kind": "qa_oov_image", "question": "What is this product and how much is it?", "image_ref": p.primary_image, "gold_id": None})  # fmt: skip
    for i, it in enumerate(items):
        it["qid"] = f"{it['kind']}-{i}"
    return items


def grade(item: dict, ans, index: Index) -> tuple[bool, str]:
    cited = [s["id"] for s in ans.sources]
    if ans.status == "error":
        return False, "error"
    if item["gold_id"] is None:
        if not cited:
            return True, "ok"
        if "uncertain_image" in ans.flags:  # "may not be carried; the closest items are ..."
            return True, "hedged"
        return False, "answered_out_of_catalog"
    if not cited:
        return False, "refused"
    if item["gold_id"] not in cited:
        return False, "wrong_product"
    ok, outcome = _has_gold_value(item, ans.text, index)
    if ok and "uncertain_image" in ans.flags:  # right product among the "closest items"
        return True, "hedged"
    return ok, outcome


def _has_gold_value(item: dict, text: str, index: Index) -> tuple[bool, str]:
    p = index.products.iloc[index.row_of_id[item["gold_id"]]]
    if item["kind"] in ("qa_price", "qa_image_price", "qa_followup"):
        gold = {round(float(p["price_min"]), 2), round(float(p["price_max"]), 2)}
        found = {round(float(a.replace(",", "")), 2) for a in _AMOUNT.findall(text)}
        return (True, "ok") if gold & found else (False, "missing_value")
    if item["kind"] == "qa_category":
        return (
            (True, "ok") if p["leaf_category"].lower() in text.lower() else (False, "missing_value")
        )
    if item["kind"] == "qa_picture":
        return (
            (True, "ok")
            if p["primary_image"] and p["primary_image"] in text
            else (False, "missing_value")
        )
    return True, "ok"


def run_e2e(assistant: Assistant, items: list[dict], cache_dir: Path) -> pd.DataFrame:
    qimages = QueryImages(
        assistant.index, [i["image_ref"] for i in items if i.get("image_ref")], cache_dir
    )
    rows = []
    t0 = time.perf_counter()
    for i, it in enumerate(items, start=1):
        if i % 10 == 0:
            log.info("eval: %d/%d questions (%.0fs)", i, len(items), time.perf_counter() - t0)
        image = qimages.get(it["image_ref"]) if it.get("image_ref") else None
        if it.get("image_ref") and image is None:
            continue
        history = []
        t = time.perf_counter()
        try:
            if it.get("pre"):
                first = assistant.ask(it["pre"])
                history = [{"role": "user", "content": it["pre"]},
                           {"role": "assistant", "content": first.text,
                            "product_ids": [s["id"] for s in first.sources]}]  # fmt: skip
                t = time.perf_counter()
            ans = assistant.ask(it["question"], image, history)
        except Exception as exc:  # one bad reply must not lose the whole run
            ans = Answer("error", f"{type(exc).__name__}: {exc}", flags=["exception"])
        ok, mode = grade(it, ans, assistant.index)
        cited = [s["id"] for s in ans.sources]
        # the harmful case: naming a product with confidence, and it is not the one asked about
        confident_wrong = (
            bool(cited)
            and "uncertain_image" not in ans.flags
            and (it["gold_id"] is None or it["gold_id"] not in cited)
        )
        rows.append({
            "qid": it["qid"], "kind": it["kind"], "question": it["question"], "gold_id": it["gold_id"],
            "status": ans.status, "route": ans.route, "cited": ";".join(s["id"] for s in ans.sources),
            "correct": ok, "outcome": mode, "confident_wrong": confident_wrong,
            "flags": ";".join(ans.flags), "answer": ans.text,
            "latency_ms": (time.perf_counter() - t) * 1000, "llm_ms": ans.timings_ms.get("llm"),
        })  # fmt: skip
    return pd.DataFrame(rows)


def write_e2e(df: pd.DataFrame, out: Path, model: str, guard_on: bool, encoder: str) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    tag = re.sub(r"[^a-z0-9.]+", "-", model.lower()).strip("-") + ("" if guard_on else "_no-guard")
    ans_mask = df["kind"].isin([k for k in QA_KINDS if "oov" not in k])
    answered = df[df["status"] == "answered"]
    unsupported = answered["flags"].str.contains("unsupported_").sum()
    summary = {
        "model": model, "guard": guard_on, "encoder": encoder, "n": len(df), "date": date.today().isoformat(),
        "answerable_correct": float(df.loc[ans_mask, "correct"].mean()) if ans_mask.any() else None,
        "out_of_catalog_refused": float(df.loc[~ans_mask, "correct"].mean()) if (~ans_mask).any() else None,
        "unsupported_claim_rate": float(unsupported / len(answered)) if len(answered) else None,
        "bad_json": int(df["flags"].str.contains("llm_bad_json").sum()),
        "invalid_citations": int(df["flags"].str.contains("invalid_citation").sum()),
        "confidently_wrong": float(df["confident_wrong"].mean()) if len(df) else None,
        "photo_confidently_wrong": float(df.loc[df["kind"].isin(["qa_image_price", "qa_oov_image"]), "confident_wrong"].mean()) if df["kind"].isin(["qa_image_price", "qa_oov_image"]).any() else None,
        "latency_p50_ms": stats.percentile(df["latency_ms"].tolist(), 0.5),
        "latency_p95_ms": stats.percentile(df["latency_ms"].tolist(), 0.95),
        "by_kind": {k: float(g["correct"].mean()) for k, g in df.groupby("kind")},
        "outcomes": df["outcome"].value_counts().to_dict(),
    }  # fmt: skip
    rows = []
    for kind in QA_KINDS:
        g = df[df["kind"] == kind]
        if not len(g):
            continue
        oc = g["outcome"].value_counts()
        rows.append([kind, len(g), rate_ci(int(g["correct"].sum()), len(g)),
                     *(int(oc.get(x, 0)) for x in ("hedged", "refused", "wrong_product", "missing_value", "answered_out_of_catalog", "error")),
                     int(g["confident_wrong"].sum())])  # fmt: skip
    md = "\n".join(
        [
            f"# End-to-end evaluation: {model}" + ("" if guard_on else " (guard off)"),
            "",
            f"Generated by `mpr eval` on {summary['date']}; encoder `{encoder}`; {len(df)} questions "
            "about test-split products. Correct = cites the gold product and states the gold value; "
            "for out-of-catalog questions, cites nothing. Hedged = a photo flagged `uncertain_image` "
            "got the fixed reply (may not be carried; the 3 closest items with prices); it counts "
            "as correct for an out-of-catalog photo, and for an in-catalog photo when the right "
            "product and its price are among the 3. Confidently wrong = cites a product that is "
            "not the one asked about, without that flag.",
            "",
            md_table(
                [
                    "kind",
                    "n",
                    "correct (95% CI)",
                    "hedged (correct)",
                    "refused",
                    "wrong product",
                    "missing value",
                    "answered out-of-catalog",
                    "error",
                    "confidently wrong",
                ],
                rows,
            ),
            "",
            md_table(
                ["", ""],
                [
                    ["answerable questions correct", pct(summary["answerable_correct"])],
                    [
                        "out-of-catalog questions refused or hedged",
                        pct(summary["out_of_catalog_refused"]),
                    ],
                    [
                        "photo questions answered confidently wrong",
                        pct(summary["photo_confidently_wrong"]),
                    ],
                    [
                        "answers with a price or URL not in the context",
                        pct(summary["unsupported_claim_rate"]),
                    ],
                    ["replies that were not valid JSON", summary["bad_json"]],
                    [
                        "replies citing a label that was not in the context",
                        summary["invalid_citations"],
                    ],
                    [
                        "latency p50 / p95 (ms)",
                        f"{summary['latency_p50_ms']:,.0f} / {summary['latency_p95_ms']:,.0f}",
                    ],
                ],
            ),  # fmt: skip
            "",
        ]
    )
    (out / f"e2e_{tag}.md").write_text(md)
    df.to_csv(out / f"e2e_{tag}.csv", index=False)
    (out / f"e2e_{tag}.json").write_text(json.dumps(summary, indent=2, default=float))
    runs = out / "E2E_RUNS.md"
    if not runs.exists():
        runs.write_text(
            "# End-to-end runs\n\nOne row per `mpr eval`. Details in the linked file.\n\n"
            "| date | model | guard | encoder | n | answerable correct | out-of-catalog refused | unsupported claims | p50 ms | details |\n"
            "|---|---|---|---|---|---|---|---|---|---|\n"
        )
    with runs.open("a") as f:
        f.write(
            f"| {summary['date']} | {model} | {'on' if guard_on else 'off'} | {encoder} | {len(df)} | "
            f"{pct(summary['answerable_correct'])} | {pct(summary['out_of_catalog_refused'])} | "
            f"{pct(summary['unsupported_claim_rate'])} | {summary['latency_p50_ms']:,.0f} | "
            f"[e2e_{tag}.md](e2e_{tag}.md) |\n"
        )
    return summary
