"""Chat UI. `make app` runs the assistant in-process; set MPR_API_URL to talk to `mpr serve`."""

from __future__ import annotations

import base64
import os
from pathlib import Path

import requests
import streamlit as st

from mpr import config, images
from mpr.index import IndexNotBuilt

API_URL = os.getenv("MPR_API_URL", "").rstrip("/")

st.set_page_config(page_title="Product assistant", page_icon=":material/shopping_bag:")


@st.cache_resource
def _assistant(artifacts: str, provider: str, model: str):
    from mpr.answer import Assistant
    from mpr.index import Index
    from mpr.llm import client_from_env

    return Assistant(Index(artifacts), client_from_env(), k=config.top_k())


def local_assistant():
    # keyed on the settings, so a changed MPR_ARTIFACTS or model is not served from the cache
    return _assistant(
        str(config.artifacts_dir()),
        os.getenv("MPR_LLM_PROVIDER", ""),
        os.getenv("MPR_LLM_MODEL", ""),
    )


def ask(text: str, image_bytes: bytes | None, history: list[dict]) -> dict:
    if API_URL:
        payload = {
            "messages": [*history, {"role": "user", "content": text}],
            "image_base64": base64.b64encode(image_bytes).decode() if image_bytes else None,
        }
        resp = requests.post(f"{API_URL}/api/chat", json=payload, timeout=180)
        resp.raise_for_status()
        return resp.json()
    image = images.open_rgb(image_bytes) if image_bytes else None
    return local_assistant().ask(text, image, history).to_dict()


def image_source(ref, base: Path):
    if not isinstance(ref, str) or not ref:  # None, or NaN from pandas
        return None
    if ref.startswith("http"):
        return ref
    path = base / ref
    return str(path) if path.exists() else None


def render_cards(cards: list[dict], base: Path) -> None:
    cols = st.columns(min(len(cards), 3))
    for col, card in zip(cols, cards[:3], strict=False):
        with col:
            src = image_source(card.get("image_url"), base)
            if src:
                st.image(src)
            st.markdown(f"**{card['name'][:80]}**")
            st.caption(
                f"{card.get('price') or 'price not listed'} · {card['category'].split(' > ')[-1]}"
            )
            if card.get("url"):
                st.link_button("View listing", card["url"])


def render_assistant(msg: dict, base: Path, details: bool) -> None:
    st.markdown(msg["content"])
    meta = msg.get("meta", {})
    if msg.get("sources"):
        render_cards(msg["sources"], base)
    if msg.get("suggestions"):
        with st.expander("Closest items in the catalog (not a match)"):
            render_cards(msg["suggestions"], base)
    if details and meta:
        with st.expander("Retrieval details"):
            st.json(meta)


def main() -> None:
    st.title("Product assistant")
    try:
        assistant = None if API_URL else local_assistant()
    except IndexNotBuilt as exc:
        st.error(str(exc))
        return
    base = Path(assistant.index.manifest.get("catalog_dir", ".")) if assistant else Path(".")

    with st.sidebar:
        if assistant:
            m = assistant.index.manifest
            st.caption(f"Index: {m['counts']['products_indexed']:,} products, "
                       f"{m['counts']['images_indexed']:,} images, encoder `{m['encoder']}`")  # fmt: skip
            st.caption(f"Model: `{assistant.llm.name}`")
            st.caption(f"Guard: {assistant.thresholds.source}")
        else:
            st.caption(f"API: {API_URL}")
        details = st.toggle("Show retrieval details", value=False)
        if st.button("Clear chat"):
            st.session_state.messages = []

    st.session_state.setdefault("messages", [])
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            if msg["role"] == "user":
                if msg.get("image"):
                    st.image(msg["image"], width=160)
                st.markdown(msg["content"])
            else:
                render_assistant(msg, base, details)

    prompt = st.chat_input(
        "Ask about a product, or attach a photo",
        accept_file=True,
        file_type=["png", "jpg", "jpeg", "webp"],
    )
    if not prompt:
        return
    text = prompt if isinstance(prompt, str) else (prompt.text or "")
    files = [] if isinstance(prompt, str) else list(prompt.files or [])
    image_bytes = files[0].getvalue() if files else None
    history = [
        {"role": m["role"], "content": m["content"], "product_ids": m.get("product_ids", [])}
        for m in st.session_state.messages
    ]
    st.session_state.messages.append({"role": "user", "content": text, "image": image_bytes})
    with st.spinner("Searching the catalog"):
        try:
            ans = ask(text, image_bytes, history)
        except requests.RequestException as exc:
            ans = {
                "status": "error",
                "text": f"Could not reach the API: {exc}",
                "sources": [],
                "suggestions": [],
            }
        except images.ImageError:
            ans = {
                "status": "error",
                "text": "That file is not an image I can read.",
                "sources": [],
                "suggestions": [],
            }
    st.session_state.messages.append({
        "role": "assistant",
        "content": ans["text"],
        "product_ids": [s["id"] for s in ans.get("sources", [])],
        "sources": ans.get("sources", []),
        "suggestions": ans.get("suggestions", []),
        "meta": {k: ans.get(k) for k in ("status", "route", "model", "flags", "retrieved", "signals", "timings_ms")},
    })  # fmt: skip
    st.rerun()


main()
