"""What happens when things go wrong: model errors, stale calibration, bad held-out photos."""

import json

import pytest

from mpr import cli, evaluate, llm
from mpr.answer import Assistant
from mpr.guard import CALIBRATION_FILE, Thresholds
from mpr.index import Index
from mpr.llm import FakeClient, ModelUnavailable, OpenAIClient


class FakeResponse:
    def __init__(self, status: int, body=None, headers=None):
        self.status_code, self._body, self.headers = status, body, headers or {}
        self.text = json.dumps(body) if body is not None else ""

    def json(self):
        return self._body


def chat_body(content):
    return {"choices": [{"message": {"content": content}}]}


@pytest.fixture()
def no_sleep(monkeypatch):
    monkeypatch.setattr(llm.time, "sleep", lambda s: None)


def test_rate_limit_is_retried(monkeypatch, no_sleep):
    replies = [FakeResponse(429, {}), FakeResponse(200, chat_body('{"answer": "a", "cited": []}'))]
    monkeypatch.setattr(llm.requests, "post", lambda *a, **k: replies.pop(0))
    assert OpenAIClient(api_key="k").complete([{"role": "user", "content": "x"}]).startswith("{")


@pytest.mark.parametrize("status", [400, 404, 500])
def test_http_errors_become_model_unavailable(monkeypatch, no_sleep, status):
    monkeypatch.setattr(llm.requests, "post", lambda *a, **k: FakeResponse(status, {"error": "x"}))
    with pytest.raises(ModelUnavailable, match=f"HTTP {status}"):
        OpenAIClient(api_key="k").complete([{"role": "user", "content": "x"}])


def test_null_content_is_an_empty_reply(monkeypatch):
    monkeypatch.setattr(llm.requests, "post", lambda *a, **k: FakeResponse(200, chat_body(None)))
    assert OpenAIClient(api_key="k").complete([{"role": "user", "content": "x"}]) == ""


def test_missing_key():
    with pytest.raises(ModelUnavailable, match="OPENAI_API_KEY"):
        OpenAIClient(api_key="").complete([{"role": "user", "content": "x"}])


def test_eval_without_a_working_model_writes_nothing(built, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("MPR_LLM_PROVIDER", "openai")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    out = tmp_path / "results"
    code = cli.main(["eval", "--artifacts", str(built.artifacts), "--out", str(out)])
    assert code == 1
    assert "nothing written" in capsys.readouterr().err
    assert not out.exists()


def test_a_crashing_reply_is_recorded_not_fatal(built):
    def boom(_):
        raise RuntimeError("model went away")

    a = Assistant(built.index(), FakeClient(fn=boom))
    items = [i for i in evaluate.build_qa(a.index, n=3) if i["kind"] == "qa_price"]
    df = evaluate.run_e2e(a, items, built.cache)
    assert len(df) == len(items)
    assert set(df["outcome"]) == {"error"}


def test_calibration_from_another_build_is_ignored(built, tmp_path):
    artifacts = built.copy_artifacts(tmp_path / "a")
    Thresholds(min_overlap=0.9, index_fingerprint="someotherbuild").save(
        artifacts / CALIBRATION_FILE
    )
    th = Thresholds.load(artifacts)
    assert th.min_overlap == Thresholds().min_overlap
    assert "another build" in th.source
    fp = Index(artifacts).manifest["fingerprint"]
    Thresholds(min_overlap=0.9, index_fingerprint=fp).save(artifacts / CALIBRATION_FILE)
    assert Thresholds.load(artifacts).min_overlap == 0.9


def test_held_out_photo_shared_with_an_indexed_product_is_not_a_negative(built):
    idx = built.index()
    before = len(evaluate.held_out_photos(idx))
    first = idx.holdout.index[idx.holdout["primary_image"].notna()][0]
    idx.holdout.loc[first, "primary_image"] = idx.products["image_urls"].iat[0][0]
    assert len(evaluate.held_out_photos(idx)) == before - 1


def test_guard_signals_are_taken_at_the_serving_k(built):
    idx = built.index()
    q = evaluate.Query("q", "text_name", idx.products["short_name"].iat[0], None, None, None, "dev")
    qimages = evaluate.QueryImages(idx, [], built.cache)
    df = evaluate.run_retrieval(idx, [q], qimages, serve_k=5)
    assert (df["n_hits"] <= 5).all()
