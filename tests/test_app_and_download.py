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
    monkeypatch.setenv("KAGGLE_CONFIG_DIR", str(tmp_path / "nowhere"))
    with pytest.raises(download.DownloadError, match="kaggle.com/datasets/promptcloud"):
        download.download(tmp_path / "raw")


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
