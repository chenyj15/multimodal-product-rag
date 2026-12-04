"""Product images: download once into a disk cache, decode on demand.

Image references are either http(s) URLs (the real catalog) or paths relative to the catalog
file (the synthetic sample). A reference that cannot be fetched or decoded is reported with a
reason and the product simply gets no image embedding.
"""

from __future__ import annotations

import hashlib
import io
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
from PIL import Image, UnidentifiedImageError

USER_AGENT = "multimodal-product-rag/0.1 (research project)"
MIN_SIDE = 32  # pixels; smaller downloads are placeholders, not product photos


class ImageError(RuntimeError):
    pass


def _is_url(ref: str) -> bool:
    return ref.startswith("http://") or ref.startswith("https://")


def cache_file(cache_dir: Path, url: str) -> Path:
    return cache_dir / f"{hashlib.sha1(url.encode()).hexdigest()[:24]}.img"


def ensure_local(ref: str, base_dir: Path | None, cache_dir: Path, timeout: float = 15) -> Path:
    """Return a local file for the reference, downloading it into the cache if needed."""
    if not _is_url(ref):
        path = Path(ref)
        if not path.is_absolute() and base_dir is not None:
            path = base_dir / path
        if not path.exists():
            raise ImageError("missing_file")
        return path
    target = cache_file(cache_dir, ref)
    if target.exists() and target.stat().st_size > 0:
        return target
    resp = None
    for attempt in range(3):
        try:
            resp = requests.get(ref, timeout=timeout, headers={"User-Agent": USER_AGENT})
        except requests.RequestException as exc:
            if attempt == 2:
                raise ImageError(f"request_failed:{type(exc).__name__}") from exc
            time.sleep(1 + attempt)
            continue
        if resp.status_code in (429, 500, 502, 503, 504) and attempt < 2:
            time.sleep(1 + attempt)
            continue
        break
    if resp.status_code != 200:
        raise ImageError(f"http_{resp.status_code}")
    try:
        img = Image.open(io.BytesIO(resp.content))
        size = img.size
        img.verify()
    except Exception as exc:  # Pillow raises many types on corrupt files
        raise ImageError("not_an_image") from exc
    if min(size) < MIN_SIDE:  # e.g. a 1x1 "image removed" pixel served with HTTP 200
        raise ImageError("too_small")
    cache_dir.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".part")
    tmp.write_bytes(resp.content)
    tmp.replace(target)
    return target


def open_rgb(source: str | Path | bytes | Image.Image) -> Image.Image:
    if isinstance(source, Image.Image):
        return source.convert("RGB")
    try:
        if isinstance(source, bytes):
            img = Image.open(io.BytesIO(source))
        else:
            img = Image.open(source)
        img.load()
    except (
        UnidentifiedImageError,
        OSError,
        ValueError,
        SyntaxError,
        Image.DecompressionBombError,
    ) as exc:
        raise ImageError("not_an_image") from exc
    return img.convert("RGB")


def prefetch(
    refs: list[str], base_dir: Path | None, cache_dir: Path, workers: int = 16
) -> tuple[dict[str, Path], dict[str, str]]:
    """Fetch many references in parallel. Returns (ok: ref -> file, failed: ref -> reason)."""
    ok: dict[str, Path] = {}
    failed: dict[str, str] = {}

    def one(ref: str):
        try:
            return ref, ensure_local(ref, base_dir, cache_dir), None
        except ImageError as exc:
            return ref, None, str(exc)
        except Exception as exc:  # never let one image abort a 10k-image build
            return ref, None, f"error:{type(exc).__name__}"

    unique = list(dict.fromkeys(refs))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for ref, path, err in pool.map(one, unique):
            if err is None:
                ok[ref] = path
            else:
                failed[ref] = err
    return ok, failed
