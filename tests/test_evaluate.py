import json

import pandas as pd

from mpr import evaluate
from mpr.answer import Answer, Assistant
from mpr.guard import CALIBRATION_FILE, Thresholds
from mpr.index import Index
from mpr.llm import RuleBasedClient


def test_queries_are_deterministic_and_split_by_product(built):
    idx = built.index()
    a, notes = evaluate.build_queries(idx, n=50, seed=7)
    b, _ = evaluate.build_queries(idx, n=50, seed=7)
    assert [q.qid for q in a] == [q.qid for q in b]
    kinds = {q.kind for q in a}
    assert kinds == set(evaluate.KINDS)
    by_product: dict[str, set] = {}
    for q in a:
        if q.gold_id:
            by_product.setdefault(q.gold_id, set()).add(q.split)
    assert all(len(s) == 1 for s in by_product.values())
    held = set(idx.holdout["id"])
    assert not any(q.gold_id in held for q in a)


def test_results_report(built, tmp_path):
    artifacts = built.copy_artifacts(tmp_path / "a")
    out = tmp_path / "results"
    summary = evaluate.run_results(Index(artifacts), out, built.cache, n=300)
    text = (out / "RESULTS.md").read_text()
    for heading in (
        "## Catalog",
        "## Index",
        "## Benchmark",
        "## Retrieval",
        "## Guard (test split)",
    ):
        assert heading in text
    assert summary["quarantined"] == built.planted["quarantined"]
    assert summary["text_name_served_hit1"] > 0.95
    assert summary["text_config"] in evaluate.TEXT_CONFIGS
    th = Thresholds.load(artifacts)
    assert th.source.startswith("calibrated")
    assert th.fusion_weight in evaluate.FUSION_GRID
    assert th.dense_weight == evaluate.TEXT_CONFIGS[summary["text_config"]]
    assert json.loads((artifacts / CALIBRATION_FILE).read_text())["image_cos"] == th.image_cos
    # the guard has to refuse the out-of-catalog list on the held-out half
    assert summary["guard_test_oov_text_other"] > 0.9
    # and, by construction on dev, pass most in-catalog name lookups on test
    assert summary["guard_test_text_name"] >= 0.8
    for f in ("retrieval_by_query.csv", "retrieval_metrics.csv", "guard_test.csv", "summary.json"):
        assert (out / f).exists()


def test_end_to_end_with_the_rule_based_client(built, tmp_path):
    # as in `make results eval`: calibrate first, then answer with the fitted thresholds
    artifacts = built.copy_artifacts(tmp_path / "a")
    evaluate.run_results(Index(artifacts), tmp_path / "r", built.cache, n=300)
    a = Assistant(Index(artifacts), RuleBasedClient())
    items = evaluate.build_qa(a.index, n=10)
    assert {i["kind"] for i in items} == set(evaluate.QA_KINDS)
    df = evaluate.run_e2e(a, items, built.cache)
    summary = evaluate.write_e2e(df, tmp_path, a.llm.name, True, a.index.encoder_name)
    assert summary["answerable_correct"] == 1.0
    assert df[df["kind"] == "qa_oov_text"]["correct"].all()
    assert (tmp_path / "E2E_RUNS.md").read_text().count("| rule-based") == 1


def test_grading(built):
    idx = built.index()
    p = idx.products[idx.products["price_min"].notna()].iloc[0]
    other = idx.products.iloc[1]
    item = {"kind": "qa_price", "gold_id": p.id}

    def ans(text, ids, status="answered"):
        return Answer(status, text, sources=[{"id": i} for i in ids])

    assert evaluate.grade(item, ans(f"It is ${p.price_min:.2f}", [p.id]), idx) == (True, "ok")
    assert evaluate.grade(item, ans("It is cheap", [p.id]), idx) == (False, "missing_value")
    assert evaluate.grade(item, ans(f"${p.price_min:.2f}", [other.id]), idx) == (
        False,
        "wrong_product",
    )
    assert evaluate.grade(item, ans("not found", [], "not_found"), idx) == (False, "refused")
    oov = {"kind": "qa_oov_text", "gold_id": None}
    assert evaluate.grade(oov, ans("no", [], "not_found"), idx) == (True, "ok")
    assert evaluate.grade(oov, ans("yes", [p.id]), idx) == (False, "answered_out_of_catalog")


def test_v1_rule_is_the_old_fixed_threshold():
    prod = pd.DataFrame({
        "route": ["text", "image", "text"], "n_hits": [5, 5, 0],
        "top_text_cos": [0.8, None, 0.9], "top_image_cos": [None, 0.2, None],
    })  # fmt: skip
    assert evaluate.v1_rule(prod).tolist() == [True, False, False]
    # BM25-only serving has no CLIP text cosine; the v1 rule uses the CLIP run of the query
    prod["top_text_cos"] = [None, None, None]
    prod["clip_text_cos"] = [0.8, None, 0.9]
    assert evaluate.v1_rule(prod).tolist() == [True, False, False]


def test_hedged_photo_answer_to_an_out_of_catalog_photo_is_not_wrong(built):
    idx = built.index()
    oov = {"kind": "qa_oov_image", "gold_id": None}
    hedged = Answer("answered", "May not be carried; closest: ...", sources=[{"id": "x"}],
                    flags=["uncertain_image"])  # fmt: skip
    assert evaluate.grade(oov, hedged, idx) == (True, "hedged")


def test_text_queries_also_run_inside_a_question(built):
    queries, _ = evaluate.build_queries(built.index(), n=20)
    phrased = [q for q in queries if q.phrasing == "phrased"]
    assert phrased and all(q.kind in evaluate.TEXT_KINDS for q in phrased)
    assert all(q.text != q.qid for q in phrased)
    assert not any(t.split("{x}")[0] in ("How much does the ", "What category is the ")
                   for t in evaluate.GUARD_TEMPLATES)  # fmt: skip
