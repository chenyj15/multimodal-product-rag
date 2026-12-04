import base64
import io

import pytest
from fastapi.testclient import TestClient

from mpr.api import create_app


@pytest.fixture()
def client(assistant):
    return TestClient(create_app(lambda: assistant))


def test_health(client, built):
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["index"]["products"] == built.index().manifest["counts"]["products_indexed"]
    assert body["model"] == "rule-based (no LLM)"


def test_text_chat(client, built):
    p = built.index().products.iloc[0]
    body = client.post(
        "/api/chat", json={"messages": [{"role": "user", "content": p.short_name}]}
    ).json()
    assert body["status"] == "answered"
    assert body["sources"][0]["id"] == p.id
    assert body["model"] == "rule-based (no LLM)"


def test_image_chat_and_follow_up(client, built):
    t = built.planted["twins"]
    data = base64.b64encode((built.data / t["query_image"]).read_bytes()).decode()
    first = client.post("/api/chat", json={
        "messages": [{"role": "user", "content": "countertop blender, how much?"}],
        "image_base64": f"data:image/png;base64,{data}",
    }).json()  # fmt: skip
    assert first["route"] == "image+text"
    assert first["sources"][0]["id"] == t["real_id"]
    follow = client.post("/api/chat", json={"messages": [
        {"role": "user", "content": "countertop blender, how much?"},
        {"role": "assistant", "content": first["text"], "product_ids": [t["real_id"]]},
        {"role": "user", "content": "Can you show me a picture?"},
    ]}).json()  # fmt: skip
    assert follow["route"] == "follow_up"
    assert follow["sources"][0]["id"] == t["real_id"]


def test_bad_requests(client):
    assert client.post("/api/chat", json={"messages": []}).status_code == 422
    r = client.post("/api/chat", json={"messages": [{"role": "assistant", "content": "hi"}]})
    assert r.status_code == 422
    r = client.post(
        "/api/chat", json={"messages": [{"role": "user", "content": "x"}], "image_base64": "%%%"}
    )
    assert r.status_code == 400
    not_image = base64.b64encode(io.BytesIO(b"plain text").getvalue()).decode()
    r = client.post(
        "/api/chat",
        json={"messages": [{"role": "user", "content": "x"}], "image_base64": not_image},
    )
    assert r.status_code == 400
