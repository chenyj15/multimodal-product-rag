"""Chat clients. Every client returns the raw reply text; answer.py parses it.

Environment:
    MPR_LLM_PROVIDER  openai (default) | ollama | rule
    MPR_LLM_MODEL     default gpt-4o-mini (openai) / qwen2.5:7b (ollama)
    MPR_LLM_BASE_URL  default https://api.openai.com/v1 / http://localhost:11434
    OPENAI_API_KEY    for openai (or any OpenAI-compatible endpoint via MPR_LLM_BASE_URL)

`rule` is a deterministic stand-in with no model behind it. It reads the context block and
answers from the first product, so the sample run, the API and CI work with no key and no
network. Its scores say nothing about language models.
"""

from __future__ import annotations

import json
import os
import re
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Protocol

import requests

Message = dict[str, str]


class ChatClient(Protocol):
    name: str

    def complete(self, messages: Sequence[Message]) -> str: ...


class ModelUnavailable(RuntimeError):
    """The endpoint cannot serve requests; the message says how to fix it."""


RETRY_STATUS = {429, 500, 502, 503, 504}


def post_json(url: str, payload: dict, headers: dict, timeout: float, what: str,
              retries: int = 3) -> dict:  # fmt: skip
    """POST with backoff on rate limits and server errors; every failure is ModelUnavailable."""
    for attempt in range(retries + 1):
        try:
            resp = requests.post(url, json=payload, headers=headers, timeout=timeout)
        except requests.RequestException as exc:
            if attempt < retries:
                time.sleep(2**attempt)
                continue
            raise ModelUnavailable(f"could not reach {what} ({type(exc).__name__})") from exc
        if resp.status_code in RETRY_STATUS and attempt < retries:
            time.sleep(float(resp.headers.get("retry-after", 2**attempt)))
            continue
        if resp.status_code != 200:
            raise ModelUnavailable(f"{what} returned HTTP {resp.status_code}: {resp.text[:300]}")
        try:
            return resp.json()
        except ValueError as exc:
            raise ModelUnavailable(f"{what} returned a body that is not JSON") from exc
    raise AssertionError("unreachable")


@dataclass
class OpenAIClient:
    model: str = "gpt-4o-mini"
    base_url: str = "https://api.openai.com/v1"
    api_key: str = ""
    timeout_s: float = 60.0

    @property
    def name(self) -> str:
        return f"openai/{self.model}"

    def complete(self, messages: Sequence[Message]) -> str:
        if not self.api_key and "api.openai.com" in self.base_url:
            raise ModelUnavailable("OPENAI_API_KEY is not set (or use MPR_LLM_PROVIDER=ollama)")
        body = post_json(
            f"{self.base_url.rstrip('/')}/chat/completions",
            {
                "model": self.model,
                "messages": list(messages),
                "temperature": 0,
                "seed": 7,
                "response_format": {"type": "json_object"},
            },
            {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {},
            self.timeout_s,
            f"{self.base_url} (model {self.model})",
        )
        return body["choices"][0]["message"].get("content") or ""


@dataclass
class OllamaClient:
    model: str = "qwen2.5:7b"
    base_url: str = "http://localhost:11434"
    num_ctx: int = 8192
    timeout_s: float = 300.0

    @property
    def name(self) -> str:
        return f"ollama/{self.model}"

    def complete(self, messages: Sequence[Message]) -> str:
        try:
            body = post_json(
                f"{self.base_url.rstrip('/')}/api/chat",
                {
                    "model": self.model,
                    "messages": list(messages),
                    "stream": False,
                    "format": "json",
                    "options": {"temperature": 0, "seed": 7, "num_ctx": self.num_ctx},
                },
                {},
                self.timeout_s,
                f"Ollama at {self.base_url}",
                retries=1,
            )
        except ModelUnavailable as exc:
            hint = (f" Is `{self.model}` pulled? (`ollama pull {self.model}`)" if "404" in str(exc)
                    else " Start it with `brew services start ollama`.")  # fmt: skip
            raise ModelUnavailable(f"{exc}.{hint}") from exc
        return (body.get("message") or {}).get("content") or ""


_BLOCK = re.compile(r"^\[(P\d+)\]\s*$", re.MULTILINE)


def _blocks(prompt: str) -> list[tuple[str, dict[str, str]]]:
    """Parse the context blocks written by answer.build_context."""
    parts = _BLOCK.split(prompt)
    out = []
    for label, body in zip(parts[1::2], parts[2::2], strict=False):
        fields = {}
        for line in body.splitlines():
            if ": " in line and not line.startswith("- "):
                key, value = line.split(": ", 1)
                fields[key.strip().lower()] = value.strip()
        out.append((label, fields))
    return out


@dataclass
class RuleBasedClient:
    """Answers from the first product in the context, choosing the field by keyword."""

    name: str = "rule-based (no LLM)"

    def complete(self, messages: Sequence[Message]) -> str:
        prompt = messages[-1]["content"]
        question = prompt.rsplit("Question:", 1)[-1].lower()
        blocks = _blocks(prompt.split("Question:", 1)[0])
        if not blocks:
            return json.dumps(
                {"answer": "I could not find that product in the catalog.", "cited": []}
            )
        label, f = blocks[0]
        name = f.get("name", "this product")
        if any(w in question for w in ("price", "cost", "much", "cheap")):
            text = f"{name} costs {f.get('price', 'an unlisted price')}."
        elif "categor" in question:
            text = f"{name} is listed under {f.get('category', 'an unknown category')}."
        elif any(w in question for w in ("picture", "image", "photo", "look like")):
            text = f"Here is {name}: {f.get('image url', f.get('product url', ''))}"
        elif any(w in question for w in ("link", "url", "buy")):
            text = f"{name}: {f.get('product url', '')}"
        else:
            text = f"{name} ({f.get('category', '')}), {f.get('price', 'price not listed')}."
        return json.dumps({"answer": text, "cited": [label]})


@dataclass
class FakeClient:
    """For tests: canned replies, or a function of the messages."""

    replies: list[str] | None = None
    fn: Callable[[Sequence[Message]], str] | None = None
    name: str = "fake"
    calls: list[list[Message]] = field(default_factory=list)

    def complete(self, messages: Sequence[Message]) -> str:
        self.calls.append(list(messages))
        if self.fn is not None:
            return self.fn(messages)
        assert self.replies, "FakeClient ran out of replies"
        return self.replies.pop(0)


def client_from_env() -> ChatClient:
    provider = os.getenv("MPR_LLM_PROVIDER", "openai").lower()
    model = os.getenv("MPR_LLM_MODEL")
    if provider == "openai":
        return OpenAIClient(
            model=model or "gpt-4o-mini",
            base_url=os.getenv("MPR_LLM_BASE_URL", "https://api.openai.com/v1"),
            api_key=os.getenv("OPENAI_API_KEY", ""),
        )
    if provider == "ollama":
        return OllamaClient(
            model=model or "qwen2.5:7b",
            base_url=os.getenv("MPR_LLM_BASE_URL", "http://localhost:11434"),
        )
    if provider == "rule":
        return RuleBasedClient()
    raise ValueError(f"unknown MPR_LLM_PROVIDER {provider!r} (openai, ollama or rule)")
