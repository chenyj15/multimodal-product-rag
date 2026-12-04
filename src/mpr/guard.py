"""Input checks before retrieval, and the decision whether retrieval found the product at all.

Vector search always returns k neighbours. The old version passed them to the model even
when the guard had already said "no result", and its 0.25 cosine threshold never removed a
single candidate (every query in its own evaluation had 5 of 5 above it). Here a query that
fails the check is answered with "not in the catalog" without calling the model, and the
thresholds are fitted on a dev split by `mpr results` (written to <artifacts>/calibration.json,
together with the image+text fusion weight).
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

from mpr.retrieve import DEFAULT_FUSION_WEIGHT, Retrieval

SMALL_TALK = {
    "hi", "hello", "hey", "yo", "thanks", "thank you", "ok", "okay", "test", "testing",
    "good morning", "good evening", "你好", "您好", "嗨", "哈喽", "谢谢",
}  # fmt: skip

EMAIL = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
PHONE = re.compile(r"(?<!\d)(?:\+?1[\s.-]?)?(?:\(?\d{3}\)?[\s.-]?)\d{3}[\s.-]?\d{4}(?!\d)")


def redact_pii(text: str) -> tuple[str, bool]:
    out = PHONE.sub("[phone]", EMAIL.sub("[email]", text or ""))
    return out, out != (text or "")


@dataclass
class InputCheck:
    kind: str  # ok | empty | small_talk
    text: str
    flags: list[str]


def check_input(text: str, has_image: bool) -> InputCheck:
    text = (text or "").strip()
    text, redacted = redact_pii(text)
    flags = ["pii_redacted"] if redacted else []
    if not text and not has_image:
        return InputCheck("empty", text, flags)
    if not has_image and text.lower().strip(" !.?,。！") in SMALL_TALK:
        return InputCheck("small_talk", text, flags)
    return InputCheck("ok", text, flags)


CALIBRATION_FILE = "calibration.json"


@dataclass
class Thresholds:
    min_overlap: float = 0.5  # share of the query's product words found in a top-k product
    min_coverage: float = 1.0  # ... or share of a top-k product's short name found in the query
    text_cos: float = 0.0  # top dense cosine for text queries
    image_cos: float = 0.0  # top image cosine for image queries
    fusion_weight: float = DEFAULT_FUSION_WEIGHT  # image+text re-ranking, see retrieve.py
    dense_weight: float = 0.5  # text route: CLIP's share of the RRF vote, the rest is BM25
    image_confident_cos: float = 0.0  # photo answers below this are flagged uncertain_image
    source: str = "default (uncalibrated)"
    index_fingerprint: str = ""  # the build it was fitted on

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(asdict(self), indent=2))

    @classmethod
    def load(cls, artifacts: Path) -> Thresholds:
        """Fitted values if they belong to this build; defaults otherwise (and say why)."""
        artifacts = Path(artifacts)
        path = artifacts / CALIBRATION_FILE
        if not path.exists():
            return cls()
        th = cls(**json.loads(path.read_text()))
        manifest = artifacts / "manifest.json"
        if manifest.exists() and th.index_fingerprint:
            current = json.loads(manifest.read_text()).get("fingerprint")
            if current != th.index_fingerprint:
                return cls(
                    source="default (calibration.json is from another build; rerun mpr results)"
                )
        return th


def _text_ok(r: Retrieval, th: Thresholds) -> tuple[bool, str]:
    eps = 1e-3  # thresholds are stored rounded; 2/3 must pass a 0.6667 threshold
    words_match = r.signals.get("max_overlap", 0.0) >= th.min_overlap - eps
    names_match = r.signals.get("max_coverage", 0.0) >= th.min_coverage - eps
    if not (words_match or names_match):
        return False, "no_keyword_match"
    if r.signals.get("top_text_cos", 1.0) < th.text_cos:
        return False, "low_text_similarity"
    return True, "ok"


def _image_ok(r: Retrieval, th: Thresholds) -> tuple[bool, str]:
    if r.signals.get("top_image_cos", 0.0) < th.image_cos:
        return False, "low_image_similarity"
    return True, "ok"


def decide(r: Retrieval, th: Thresholds) -> tuple[bool, str]:
    """(answerable, reason). Not answerable means: do not present these hits as the answer."""
    if r.route == "none" or not r.hits:
        return False, "no_product_terms" if r.route == "none" else "no_results"
    if r.route == "text":
        return _text_ok(r, th)
    if r.route == "image":
        return _image_ok(r, th)
    image_ok, why_image = _image_ok(r, th)
    text_ok, why_text = _text_ok(r, th)
    if image_ok or text_ok:
        return True, "ok"
    return False, why_image
