"""Paths and settings. Everything can be overridden with an environment variable.

MPR_ARTIFACTS       index folder the assistant serves from (default artifacts/real)
MPR_IMAGE_CACHE     downloaded product images (default data/image_cache)
MPR_ENCODER         clip | hash, used by `mpr build` (default clip). Queries always use
                    the encoder recorded in the index manifest.
MPR_HOLDOUT_PCT     percent of products kept out of the index for evaluation (default 5)
MPR_MAX_REJECT_RATE catalog quality gate (default 0.25)
MPR_TOP_K           products passed to the model (default 5)
"""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

EXIT_REJECTED = 3  # a catalog file failed the layout check or the quality gate


def _path(var: str, default: Path) -> Path:
    value = os.getenv(var)
    return Path(value).expanduser() if value else default


def artifacts_dir() -> Path:
    return _path("MPR_ARTIFACTS", ROOT / "artifacts" / "real")


def image_cache_dir() -> Path:
    return _path("MPR_IMAGE_CACHE", ROOT / "data" / "image_cache")


def encoder_name() -> str:
    return os.getenv("MPR_ENCODER", "clip")


def holdout_pct() -> int:
    return int(os.getenv("MPR_HOLDOUT_PCT", "5"))


def max_reject_rate() -> float:
    return float(os.getenv("MPR_MAX_REJECT_RATE", "0.25"))


def top_k() -> int:
    return int(os.getenv("MPR_TOP_K", "5"))
