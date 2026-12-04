import pytest

from mpr import download
from mpr.config import ROOT


def test_find_catalog_picks_the_file_with_the_layout(built, tmp_path):
    assert download.find_catalog(built.data) == built.catalog
    (tmp_path / "other.csv").write_text("a,b\n1,2\n")
    assert download.find_catalog(tmp_path) is None


def test_download_without_a_token_explains_what_to_do(tmp_path, monkeypatch):
    monkeypatch.delenv("KAGGLE_USERNAME", raising=False)
    monkeypatch.delenv("KAGGLE_KEY", raising=False)
    monkeypatch.delenv("KAGGLE_API_TOKEN", raising=False)
    monkeypatch.setenv("KAGGLE_CONFIG_DIR", str(tmp_path / "nowhere"))
    with pytest.raises(download.DownloadError, match="kaggle.com/datasets/promptcloud"):
        download.download(tmp_path / "raw")


@pytest.mark.parametrize("where", ["env", "env_file", "access_token_file"])
def test_new_style_token_is_sent_as_bearer(built, tmp_path, monkeypatch, where):
    import io
    import zipfile

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("amazon.csv", built.catalog.read_text(encoding="utf-8"))
    seen = {}

    class Resp:
        status_code, content = 200, buf.getvalue()

    def fake_get(url, headers=None, auth=None, timeout=None):
        seen.update(headers=headers, auth=auth)
        return Resp()

    cfg = tmp_path / "kaggle"
    cfg.mkdir()
    monkeypatch.setenv("KAGGLE_CONFIG_DIR", str(cfg))
    monkeypatch.delenv("KAGGLE_API_TOKEN", raising=False)
    if where == "env":
        monkeypatch.setenv("KAGGLE_API_TOKEN", "KGAT_abc")
    elif where == "env_file":
        (tmp_path / "tok").write_text("KGAT_abc\n")
        monkeypatch.setenv("KAGGLE_API_TOKEN", str(tmp_path / "tok"))
    else:
        (cfg / "access_token").write_text("KGAT_abc\n")
    monkeypatch.setattr(download.requests, "get", fake_get)
    path = download.download(tmp_path / "raw")
    assert path.name == "amazon.csv"
    assert seen == {"headers": {"Authorization": "Bearer KGAT_abc"}, "auth": None}


def test_app_renders_and_answers(built, monkeypatch):
    testing = pytest.importorskip("streamlit.testing.v1")
    monkeypatch.setenv("MPR_ARTIFACTS", str(built.artifacts))
    monkeypatch.setenv("MPR_LLM_PROVIDER", "rule")
    monkeypatch.delenv("MPR_API_URL", raising=False)
    at = testing.AppTest.from_file(str(ROOT / "app" / "streamlit_app.py"), default_timeout=60).run()
    assert not at.exception, [e.value for e in at.exception]
    p = built.index().products.iloc[0]
    at.chat_input[0].set_value(f"How much is the {p.short_name}?").run()
    assert not at.exception, [e.value for e in at.exception]
    assert any(p["name"] in m.value for m in at.markdown)


def test_app_without_an_index_says_how_to_build_one(tmp_path, monkeypatch):
    testing = pytest.importorskip("streamlit.testing.v1")
    monkeypatch.setenv("MPR_ARTIFACTS", str(tmp_path / "none"))
    monkeypatch.delenv("MPR_API_URL", raising=False)
    at = testing.AppTest.from_file(str(ROOT / "app" / "streamlit_app.py"), default_timeout=60).run()
    assert any("make run-sample" in e.value for e in at.error)
