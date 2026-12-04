"""Build and load the product index.

`build` turns one catalog file into an artifacts folder:

    products.parquet      indexed products (row i = text vector i)
    holdout.parquet       products kept out of the index, used as "not in catalog" queries
    quarantine.csv        rejected raw lines with reason codes
    quality.json          counts behind the quality gate
    image_rows.parquet    image vector j -> product row
    image_failures.csv    images that could not be fetched or decoded, with the reason
    text.faiss            IndexFlatIP over CLIP text embeddings of the products
    image.faiss           IndexFlatIP over CLIP image embeddings of the primary images
    manifest.json         written last: fingerprint, encoder, counts, timings
    cache/                embedding cache, so a changed catalog only re-encodes changed rows

A rebuild of the same catalog with the same settings is skipped (same fingerprint).
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import cached_property
from pathlib import Path

import faiss
import numpy as np
import pandas as pd

from mpr import catalog, images
from mpr.bm25 import BM25
from mpr.encoders import Encoder, get_encoder

log = logging.getLogger(__name__)

INDEX_VERSION = 1


def is_holdout(product_id: str, pct: int) -> bool:
    """Deterministic: the same product is held out on every machine and every rebuild."""
    h = int(hashlib.sha1(f"holdout:{product_id}".encode()).hexdigest()[:8], 16)
    return h % 100 < pct


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fingerprint(catalog_sha: str, encoder: str, holdout_pct: int, limit: int | None) -> str:
    key = f"v{INDEX_VERSION}|{catalog_sha}|{encoder}|{holdout_pct}|{limit}"
    return hashlib.sha256(key.encode()).hexdigest()[:16]


class EmbeddingCache:
    """key -> vector, persisted as one .npz per encoder."""

    def __init__(self, path: Path, dim: int):
        self.path, self.dim = path, dim
        self.vecs: dict[str, np.ndarray] = {}
        if path.exists():
            data = np.load(path, allow_pickle=False)
            if data["vecs"].shape[1:] == (dim,):
                self.vecs = dict(zip(data["keys"].tolist(), data["vecs"], strict=True))

    @staticmethod
    def key(*parts: str) -> str:
        return hashlib.sha1("\x00".join(parts).encode()).hexdigest()

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        keys = np.array(list(self.vecs), dtype="U40")
        vecs = np.stack(list(self.vecs.values())) if self.vecs else np.zeros((0, self.dim))
        tmp = self.path.with_name(self.path.stem + ".tmp.npz")
        np.savez(tmp, keys=keys, vecs=vecs.astype("float32"))
        tmp.replace(self.path)


def _encode_texts(enc: Encoder, texts: list[str], cache: EmbeddingCache) -> tuple[np.ndarray, int]:
    keys = [cache.key(enc.name, "text", t) for t in texts]
    todo = sorted({i for i, k in enumerate(keys) if k not in cache.vecs})
    if todo:
        vecs = enc.encode_text([texts[i] for i in todo])
        for i, v in zip(todo, vecs, strict=True):
            cache.vecs[keys[i]] = v
    out = np.stack([cache.vecs[k] for k in keys]) if keys else np.zeros((0, enc.dim))
    return out.astype("float32"), len(todo)


def _encode_images(
    enc: Encoder, refs: list[str], files: dict[str, Path], cache: EmbeddingCache, batch: int = 64
) -> tuple[dict[str, np.ndarray], dict[str, str], int]:
    """Encode the fetched images; returns (ref -> vector, ref -> decode failure, n encoded)."""
    vectors: dict[str, np.ndarray] = {}
    failed: dict[str, str] = {}
    todo = []
    for ref in dict.fromkeys(refs):  # variants often share one photo: encode it once
        k = cache.key(enc.name, "image", ref)
        if k in cache.vecs:
            vectors[ref] = cache.vecs[k]
        else:
            todo.append(ref)
    for start in range(0, len(todo), batch):
        chunk, pics = [], []
        for ref in todo[start : start + batch]:
            try:
                pics.append(images.open_rgb(files[ref]))
                chunk.append(ref)
            except images.ImageError as exc:
                failed[ref] = str(exc)
        if pics:
            for ref, v in zip(chunk, enc.encode_images(pics), strict=True):
                vectors[ref] = v
                cache.vecs[cache.key(enc.name, "image", ref)] = v
        if start and start % (batch * 20) == 0:
            log.info("encoded %d/%d images", start, len(todo))
            cache.save()  # an interrupted build keeps the work done so far
    return vectors, failed, len(todo) - len(failed)


def _flat_ip(vectors: np.ndarray, dim: int) -> faiss.IndexFlatIP:
    index = faiss.IndexFlatIP(dim)
    if len(vectors):
        index.add(np.ascontiguousarray(vectors, dtype="float32"))
    return index


@dataclass
class BuildResult:
    status: str  # built | skipped
    manifest: dict


def build(
    catalog_path: str | Path,
    out_dir: str | Path,
    encoder_name: str,
    image_cache: str | Path,
    holdout_pct: int = 5,
    max_reject_rate: float = 0.25,
    limit: int | None = None,
    force: bool = False,
) -> BuildResult:
    t0 = time.perf_counter()
    catalog_path, out_dir, image_cache = Path(catalog_path), Path(out_dir), Path(image_cache)
    catalog_sha = file_sha256(catalog_path)
    manifest_path = out_dir / "manifest.json"

    # Fingerprint before loading anything heavy: a skipped rebuild never loads CLIP.
    fp = fingerprint(catalog_sha, encoder_name, holdout_pct, limit)
    if manifest_path.exists() and not force:
        old = json.loads(manifest_path.read_text())
        if old.get("fingerprint") == fp and old.get("index_version") == INDEX_VERSION:
            return BuildResult("skipped", old)

    raw = catalog.read_raw(catalog_path)  # LayoutError -> exit code 3
    if limit:
        raw = raw.head(limit)
    prepared = catalog.prepare(raw)
    try:
        catalog.check_gate(prepared.quality, max_reject_rate)
    except catalog.QualityGateError:
        rejected = out_dir / "_rejected"
        rejected.mkdir(parents=True, exist_ok=True)
        prepared.quarantine.to_csv(rejected / "quarantine.csv", index=False)
        (rejected / "quality.json").write_text(json.dumps(prepared.quality, indent=2))
        raise
    t_prepare = time.perf_counter() - t0

    products = prepared.products
    held = products["id"].map(lambda pid: is_holdout(pid, holdout_pct))
    holdout = products[held].reset_index(drop=True)
    products = products[~held].reset_index(drop=True)

    enc = get_encoder(encoder_name)
    out_dir.mkdir(parents=True, exist_ok=True)
    slug = enc.name.replace("/", "_").replace(":", "_")
    text_cache = EmbeddingCache(out_dir / "cache" / f"text_{slug}.npz", enc.dim)
    image_cache_vecs = EmbeddingCache(out_dir / "cache" / f"image_{slug}.npz", enc.dim)

    t1 = time.perf_counter()
    text_vecs, text_new = _encode_texts(enc, products["retrieval_text"].tolist(), text_cache)
    text_cache.save()
    t_text = time.perf_counter() - t1
    log.info("text embeddings: %d products, %d newly encoded", len(products), text_new)

    t2 = time.perf_counter()
    refs = [r for r in products["primary_image"].tolist() if isinstance(r, str) and r]
    files, fetch_failed = images.prefetch(refs, catalog_path.parent, image_cache)
    vectors, decode_failed, image_new = _encode_images(
        enc, [r for r in refs if r in files], files, image_cache_vecs
    )
    image_cache_vecs.save()
    t_images = time.perf_counter() - t2

    rows, vecs = [], []
    for product_row, ref in enumerate(products["primary_image"].tolist()):
        if isinstance(ref, str) and ref in vectors:
            rows.append({"image_row": len(rows), "product_row": product_row, "ref": ref})
            vecs.append(vectors[ref])
    image_rows = pd.DataFrame(rows, columns=["image_row", "product_row", "ref"])
    image_vecs = np.stack(vecs) if vecs else np.zeros((0, enc.dim), dtype="float32")
    failures = {**fetch_failed, **decode_failed}
    by_ref = dict(zip(products["primary_image"], products["id"], strict=False))
    failures_df = pd.DataFrame(
        [{"product_id": by_ref.get(r, ""), "ref": r, "reason": why} for r, why in failures.items()],
        columns=["product_id", "ref", "reason"],
    )

    products.to_parquet(out_dir / "products.parquet", index=False)
    holdout.to_parquet(out_dir / "holdout.parquet", index=False)
    prepared.quarantine.to_csv(out_dir / "quarantine.csv", index=False)
    (out_dir / "quality.json").write_text(json.dumps(prepared.quality, indent=2))
    image_rows.to_parquet(out_dir / "image_rows.parquet", index=False)
    failures_df.to_csv(out_dir / "image_failures.csv", index=False)
    faiss.write_index(_flat_ip(text_vecs, enc.dim), str(out_dir / "text.faiss"))
    faiss.write_index(_flat_ip(image_vecs, enc.dim), str(out_dir / "image.faiss"))

    manifest = {
        "index_version": INDEX_VERSION,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "fingerprint": fp,
        "catalog_file": catalog_path.name,
        "catalog_dir": str(catalog_path.resolve().parent),  # base for relative image paths
        "catalog_dir_in_repo": _relative_to_root(catalog_path.resolve().parent),
        "catalog_sha256": catalog_sha,
        "encoder": enc.name,
        "encoder_alias": encoder_name,
        "dim": enc.dim,
        "holdout_pct": holdout_pct,
        "limit": limit,
        "counts": {
            "rows_in": prepared.quality["rows_in"],
            "quarantined": prepared.quality["quarantined"],
            "products_kept": len(products) + len(holdout),
            "products_indexed": len(products),
            "products_held_out": len(holdout),
            "images_indexed": len(image_rows),
            "image_failures": len(failures_df),
            "text_newly_encoded": text_new,
            "images_newly_encoded": image_new,
        },
        "image_failure_reasons": failures_df["reason"].value_counts().to_dict(),
        "timings_s": {
            "prepare": round(t_prepare, 2),
            "text_embeddings": round(t_text, 2),
            "images": round(t_images, 2),
            "total": round(time.perf_counter() - t0, 2),
        },
    }
    tmp = manifest_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(manifest, indent=2))
    tmp.replace(manifest_path)  # written last: a folder with a manifest is complete
    return BuildResult("built", manifest)


def _relative_to_root(path: Path) -> str | None:
    from mpr.config import ROOT

    try:
        return str(path.relative_to(ROOT.resolve()))
    except ValueError:
        return None


class IndexNotBuilt(FileNotFoundError):
    pass


class Index:
    """Read-only view of an artifacts folder."""

    def __init__(self, out_dir: str | Path):
        self.dir = Path(out_dir)
        manifest_path = self.dir / "manifest.json"
        if not manifest_path.exists():
            raise IndexNotBuilt(
                f"no index in {self.dir}. Build one with `make run-sample` (synthetic) or "
                "`make real` (Amazon catalog)."
            )
        self.manifest = json.loads(manifest_path.read_text())
        if self.manifest.get("index_version") != INDEX_VERSION:
            raise IndexNotBuilt(f"{self.dir} was built by another version; rebuild with --force")
        self.products = pd.read_parquet(self.dir / "products.parquet")
        self.holdout = pd.read_parquet(self.dir / "holdout.parquet")
        self.image_rows = pd.read_parquet(self.dir / "image_rows.parquet")
        self.text_index = faiss.read_index(str(self.dir / "text.faiss"))
        self.image_index = faiss.read_index(str(self.dir / "image.faiss"))
        if self.text_index.ntotal != len(self.products):
            raise ValueError("text.faiss does not match products.parquet; rebuild with --force")
        if self.image_index.ntotal != len(self.image_rows):
            raise ValueError("image.faiss does not match image_rows.parquet; rebuild with --force")
        self.row_of_id = {pid: i for i, pid in enumerate(self.products["id"])}
        self.image_product_rows = self.image_rows["product_row"].to_numpy()

    @property
    def catalog_dir(self) -> Path:
        """Where relative image paths resolve; survives moving or re-cloning the repo."""
        from mpr.config import ROOT

        absolute = Path(self.manifest.get("catalog_dir", "."))
        rel = self.manifest.get("catalog_dir_in_repo")
        if not absolute.exists() and rel is not None and (ROOT / rel).exists():
            return ROOT / rel
        return absolute

    @property
    def encoder_name(self) -> str:
        return self.manifest["encoder"]

    @cached_property
    def encoder(self) -> Encoder:
        return get_encoder(self.encoder_name)

    @cached_property
    def bm25(self) -> BM25:
        return BM25(self.products["keyword_text"].tolist())

    @cached_property
    def keyword_tokens(self) -> list[set[str]]:
        """Per product: tokens of name + category path, for the guard's overlap check."""
        from mpr.text import tokens

        return [
            set(tokens(f"{n} {c}"))
            for n, c in zip(self.products["name"], self.products["category_path"], strict=True)
        ]

    @cached_property
    def short_tokens(self) -> list[set[str]]:
        """Per product: product words of its short name, for the guard's coverage check."""
        from mpr.text import content_tokens

        return [content_tokens(s) for s in self.products["short_name"]]

    def quality(self) -> dict:
        return json.loads((self.dir / "quality.json").read_text())
