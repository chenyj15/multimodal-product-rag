"""HTTP API: `uvicorn mpr.api:app` or `mpr serve`.

POST /api/chat
    {"messages": [{"role": "user", "content": "..."},
                  {"role": "assistant", "content": "...", "product_ids": ["..."]}, ...],
     "image_base64": "<optional, for the last user message; raw base64 or a data: URL>"}
    -> the Answer (see answer.py). Send `product_ids` back with assistant turns so a follow-up
       ("how much is it?") knows which product it is about.
GET /health -> index and model in use
"""

from __future__ import annotations

import base64
import binascii
from functools import lru_cache
from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from mpr import config, images
from mpr.answer import Assistant
from mpr.index import Index
from mpr.llm import client_from_env

MAX_IMAGE_BYTES = 8 * 1024 * 1024


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = ""
    product_ids: list[str] = Field(default_factory=list)


class ChatRequest(BaseModel):
    messages: list[ChatMessage] = Field(min_length=1)
    image_base64: str | None = None


@lru_cache(maxsize=1)
def default_assistant() -> Assistant:
    return Assistant(Index(config.artifacts_dir()), client_from_env(), k=config.top_k())


def decode_image(data: str):
    if data.startswith("data:"):
        data = data.split(",", 1)[-1]
    try:
        raw = base64.b64decode(data, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise HTTPException(400, "image_base64 is not valid base64") from exc
    if len(raw) > MAX_IMAGE_BYTES:
        raise HTTPException(413, "image larger than 8 MB")
    try:
        return images.open_rgb(raw)
    except images.ImageError as exc:
        raise HTTPException(400, "image could not be decoded") from exc


def create_app(get_assistant=default_assistant) -> FastAPI:
    app = FastAPI(title="Multimodal product RAG", version="0.1.0")

    @app.get("/health")
    def health() -> dict:
        a = get_assistant()
        m = a.index.manifest
        return {
            "status": "ok",
            "index": {
                "dir": str(a.index.dir),
                "encoder": m["encoder"],
                "products": m["counts"]["products_indexed"],
                "images": m["counts"]["images_indexed"],
            },
            "model": a.llm.name,
            "guard": a.thresholds.source,
        }

    @app.post("/api/chat")
    def chat(req: ChatRequest) -> dict:
        if req.messages[-1].role != "user":
            raise HTTPException(422, "the last message must be from the user")
        image = decode_image(req.image_base64) if req.image_base64 else None
        history = [m.model_dump() for m in req.messages[:-1]]
        return get_assistant().ask(req.messages[-1].content, image, history).to_dict()

    return app


app = create_app()
