"""Text and image encoders. All outputs are float32 and L2-normalised, so inner product is cosine.

clip   openai/clip-vit-base-patch32 (needs the `clip` extra: torch + transformers)
hash   deterministic, dependency-free stand-in used by the tests and the sample run.
       Text: signed feature hashing of words and character trigrams.
       Image: a fixed random projection of a 16x16 thumbnail.
       It has no cross-modal alignment and is not meant to be good, only predictable.
"""

from __future__ import annotations

import hashlib
import logging
import math
import os
from collections import Counter
from collections.abc import Sequence
from typing import Protocol

import numpy as np
from PIL import Image

from mpr.text import tokens

log = logging.getLogger(__name__)

CLIP_DEFAULT = "openai/clip-vit-base-patch32"


class Encoder(Protocol):
    name: str
    dim: int

    def encode_text(self, texts: Sequence[str]) -> np.ndarray: ...

    def encode_images(self, images: Sequence[Image.Image]) -> np.ndarray: ...


def normalize(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype="float32")
    if x.ndim == 1:
        x = x[None, :]
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return (x / np.maximum(norms, 1e-12)).astype("float32")


class HashEncoder:
    def __init__(self, dim: int = 512):
        self.dim = dim
        self.name = f"hash-{dim}"
        rng = np.random.default_rng(0)
        self._proj = rng.standard_normal((16 * 16 * 3, dim)).astype("float32")

    def _bucket(self, feature: str) -> tuple[int, float]:
        h = int.from_bytes(hashlib.blake2b(feature.encode(), digest_size=8).digest(), "little")
        return h % self.dim, 1.0 if (h >> 63) & 1 else -1.0

    def encode_text(self, texts: Sequence[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype="float32")
        for i, text in enumerate(texts):
            feats: Counter = Counter()
            for tok in tokens(text):
                feats[f"w:{tok}"] += 1.0
                padded = f"#{tok}#"
                for j in range(len(padded) - 2):
                    feats[f"c:{padded[j : j + 3]}"] += 0.5
            for feat, weight in feats.items():
                idx, sign = self._bucket(feat)
                out[i, idx] += sign * math.sqrt(weight)
        return normalize(out)

    def encode_images(self, images: Sequence[Image.Image]) -> np.ndarray:
        rows = []
        for img in images:
            thumb = img.convert("RGB").resize((16, 16), Image.BILINEAR)
            rows.append(np.asarray(thumb, dtype="float32").reshape(-1) / 255.0 - 0.5)
        if not rows:
            return np.zeros((0, self.dim), dtype="float32")
        return normalize(np.stack(rows) @ self._proj)


def _from_pretrained(cls, name: str, **kwargs):
    try:
        return cls.from_pretrained(name, local_files_only=True, **kwargs)
    except OSError:  # not cached yet
        return cls.from_pretrained(name, **kwargs)


class ClipEncoder:
    def __init__(self, model_name: str = CLIP_DEFAULT, device: str | None = None):
        try:
            import torch
            from transformers import CLIPModel, CLIPProcessor
        except ImportError as exc:  # pragma: no cover - depends on the environment
            raise ImportError(
                "the CLIP encoder needs torch and transformers: pip install -e '.[clip]'"
            ) from exc
        self._torch = torch
        self.device = (
            device or os.getenv("MPR_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        # openai/clip-vit-base-patch32 ships pytorch_model.bin only. Loaded online,
        # transformers also starts a background thread that downloads a converted
        # safetensors file from a PR branch (and keeps the process alive until it is done).
        # So: the local cache first, the network only for the very first download.
        self.processor = _from_pretrained(CLIPProcessor, model_name)
        try:
            model = _from_pretrained(CLIPModel, model_name, use_safetensors=False)
        except OSError:  # a model that only has safetensors
            model = _from_pretrained(CLIPModel, model_name)
        self.model = model.to(self.device).eval()
        self.dim = int(self.model.config.projection_dim)
        self.max_tokens = int(self.model.config.text_config.max_position_embeddings)
        self.name = f"clip:{model_name}"

    def encode_text(self, texts: Sequence[str], batch_size: int = 64) -> np.ndarray:
        torch = self._torch
        chunks = []
        with torch.no_grad():
            for start in range(0, len(texts), batch_size):
                batch = self.processor.tokenizer(
                    [str(t) for t in texts[start : start + batch_size]],
                    padding=True,
                    truncation=True,  # CLIP reads at most 77 tokens
                    max_length=self.max_tokens,
                    return_tensors="pt",
                ).to(self.device)
                pooled = self.model.text_model(
                    input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]
                ).pooler_output
                chunks.append(self.model.text_projection(pooled).cpu().numpy())
                if start and start % (batch_size * 40) == 0:
                    log.info("encoded %d/%d texts", start, len(texts))
        if not chunks:
            return np.zeros((0, self.dim), dtype="float32")
        return normalize(np.vstack(chunks))

    def encode_images(self, images: Sequence[Image.Image], batch_size: int = 32) -> np.ndarray:
        torch = self._torch
        chunks = []
        with torch.no_grad():
            for start in range(0, len(images), batch_size):
                batch = [im.convert("RGB") for im in images[start : start + batch_size]]
                pixels = self.processor.image_processor(images=batch, return_tensors="pt")[
                    "pixel_values"
                ].to(self.device, dtype=self.model.dtype)
                pooled = self.model.vision_model(pixel_values=pixels).pooler_output
                chunks.append(self.model.visual_projection(pooled).cpu().numpy())
        if not chunks:
            return np.zeros((0, self.dim), dtype="float32")
        return normalize(np.vstack(chunks))


_CACHE: dict[str, Encoder] = {}


def get_encoder(name: str) -> Encoder:
    """'hash', 'hash-256', 'clip' or 'clip:<hf model id>'. Loaded once per process."""
    if name not in _CACHE:
        if name == "hash" or name.startswith("hash-"):
            dim = int(name.split("-", 1)[1]) if "-" in name else 512
            _CACHE[name] = HashEncoder(dim)
        elif name == "clip" or name.startswith("clip:"):
            model = name.split(":", 1)[1] if ":" in name else CLIP_DEFAULT
            _CACHE[name] = ClipEncoder(model)
        else:
            raise ValueError(f"unknown encoder {name!r} (use clip or hash)")
    return _CACHE[name]
