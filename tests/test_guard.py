from mpr import guard
from mpr.retrieve import Retriever


def test_input_checks():
    assert guard.check_input("", has_image=False).kind == "empty"
    assert guard.check_input("", has_image=True).kind == "ok"
    for text in ("hello", "Hi!", "你好", "thanks"):
        assert guard.check_input(text, has_image=False).kind == "small_talk"
    assert guard.check_input("hello", has_image=True).kind == "ok"
    check = guard.check_input(
        "email me at a.b@example.com or 312-555-0199 about skateboards", False
    )
    assert check.flags == ["pii_redacted"]
    assert "example.com" not in check.text and "555" not in check.text
    assert "skateboards" in check.text


def test_out_of_catalog_text_is_refused_with_default_thresholds(built):
    r = Retriever(built.index()).search("Samsung Galaxy S21 Ultra")
    ok, reason = guard.decide(r, guard.Thresholds())
    assert not ok and reason == "no_keyword_match"


def test_in_catalog_text_passes(built):
    p = built.index().products.iloc[0]
    r = Retriever(built.index()).search(p.short_name)
    assert guard.decide(r, guard.Thresholds()) == (True, "ok")


def test_nothing_to_search_is_not_answerable(built):
    r = Retriever(built.index()).search("what is it?")
    assert guard.decide(r, guard.Thresholds()) == (False, "no_product_terms")


def test_image_threshold(built):
    t = built.planted["twins"]
    r = Retriever(built.index()).search("", built.image(t["query_image"]))
    assert guard.decide(r, guard.Thresholds(image_cos=0.5))[0]
    assert guard.decide(r, guard.Thresholds(image_cos=1.01)) == (False, "low_image_similarity")


def test_thresholds_round_trip(tmp_path):
    th = guard.Thresholds(
        min_overlap=0.67, text_cos=0.71, image_cos=0.83, fusion_weight=0.1, source="x"
    )
    th.save(tmp_path / guard.CALIBRATION_FILE)
    assert guard.Thresholds.load(tmp_path) == th
    assert guard.Thresholds.load(tmp_path / "missing").source.startswith("default")


def test_extra_words_in_the_question_do_not_cause_a_refusal(built):
    """Strict word overlap alone refuses "What category is the X listed in?"; the coverage
    check (all of a product's short name is in the question) lets it through."""
    strict = guard.Thresholds(min_overlap=1.0, min_coverage=1.01)
    both = guard.Thresholds(min_overlap=1.0, min_coverage=1.0)
    r = Retriever(built.index())
    p = built.index().products.iloc[5]
    q = r.search(f"What category is the {p.short_name} listed in, for my nephew?")
    assert guard.decide(q, strict)[0] is False
    assert guard.decide(q, both) == (True, "ok")
    assert guard.decide(r.search("Do you have the Samsung Galaxy S21 Ultra?"), both)[0] is False
