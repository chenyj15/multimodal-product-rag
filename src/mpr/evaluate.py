"""Evaluation. Every query and every gold label is generated from the catalog with a fixed
seed, so the benchmark is the same on every machine and needs no hand labelling.

Retrieval benchmark (`mpr results`, no language model):
    text_name          short form of a product title -> that product
    text_category      a category name ("card games") -> products in that category
    image_alt          the listing's second photo (not indexed) -> that product
    image_alt_text     the same photo plus the category name -> that product
    oov_text_holdout   name of a held-out product (kept out of the index) -> nothing
    oov_text_other     well-known products and non-shopping requests -> nothing
    oov_image_holdout  photo of a held-out product -> nothing

Products (and categories, and the out-of-catalog list) are split into dev and test by a hash.
Guard thresholds are fitted on dev and every guard number is reported on test.

End-to-end benchmark (`mpr eval`, needs a model), on test-split products only:
    qa_price, qa_category, qa_picture       text question about one product
    qa_image_price                          second photo + "how much is this?"
    qa_followup                             "tell me about X", then "how much is it?"
    qa_oov_text, qa_oov_image               must answer "not in the catalog"
A reply counts as correct only if it cites the right product AND contains the gold value
(price amount, category name or image URL) taken from the catalog.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import date
from importlib import resources
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from mpr import images, stats
from mpr.answer import Answer, Assistant
from mpr.guard import CALIBRATION_FILE, Thresholds, decide
from mpr.index import Index
from mpr.retrieve import Retrieval, Retriever
from mpr.stats import md_table, pct, rate_ci
from mpr.text import content_tokens

KINDS = {
    "text_name": "short form of a product title",
    "text_category": "a category name",
    "image_alt": "second listing photo (not indexed)",
    "image_alt_text": "second photo + category name",
    "oov_text_holdout": "name of a held-out product",
    "oov_text_other": "well-known product / non-shopping request",
    "oov_image_holdout": "photo of a held-out product",
}
ANSWERABLE = ("text_name", "text_category", "image_alt", "image_alt_text")
TEXT_KINDS = ("text_name", "text_category", "oov_text_holdout", "oov_text_other")
# The configuration the assistant serves with, per query kind (image+text: the fitted weight).
PRODUCTION_CONFIG = {"image_alt": "image", "oov_image_holdout": "image"}
FUSION_GRID = (0.01, 0.02, 0.05, 0.1, 0.2, 0.5)
K_EVAL = 10
V1_COSINE = 0.25  # the first version's fixed threshold


def split_of(key: str) -> str:
    return "dev" if int(hashlib.sha1(f"split:{key}".encode()).hexdigest()[:8], 16) % 2 else "test"


@dataclass
class Query:
    qid: str
    kind: str
    text: str
    image_ref: str | None
    gold_id: str | None
    gold_leaf: str | None
    split: str

    @property
    def answerable(self) -> bool:
        return self.kind in ANSWERABLE


def load_out_of_catalog() -> dict:
    return yaml.safe_load(resources.files("mpr").joinpath("data/out_of_catalog.yml").read_text())


def build_queries(index: Index, n: int = 300, seed: int = 7) -> tuple[list[Query], dict]:
    rng = np.random.default_rng(seed)
    P, H = index.products, index.holdout
    notes: dict = {}

    def take(frame: pd.DataFrame) -> pd.DataFrame:
        if len(frame) <= n:
            return frame
        return frame.iloc[np.sort(rng.choice(len(frame), n, replace=False))]

    names = P["short_name"].str.lower()
    name_counts = names.value_counts()
    unique = P[names.map(name_counts) == 1]
    notes["text_name_ambiguous_dropped"] = int(len(P) - len(unique))
    queries: list[Query] = []
    for p in take(unique).itertuples():
        queries.append(
            Query(f"name-{p.id}", "text_name", p.short_name, None, p.id, None, split_of(p.id))
        )

    leaf_counts = P["leaf_category"].value_counts()
    leaves = pd.DataFrame({"leaf": leaf_counts[leaf_counts >= 5].index})
    for leaf in take(leaves)["leaf"]:
        queries.append(
            Query(f"cat-{leaf}", "text_category", leaf.lower(), None, None, leaf, split_of(leaf))
        )

    imaged = set(index.image_rows["product_row"].tolist())
    with_alt = P[[i in imaged and len(u) > 1 for i, u in enumerate(P["image_urls"])]]
    for p in take(with_alt).itertuples():
        alt = p.image_urls[1]
        queries.append(Query(f"img-{p.id}", "image_alt", "", alt, p.id, None, split_of(p.id)))
        queries.append(
            Query(
                f"imgtxt-{p.id}",
                "image_alt_text",
                p.leaf_category.lower(),
                alt,
                p.id,
                None,
                split_of(p.id),
            )
        )

    known = set(names)
    h_unique = H[~H["short_name"].str.lower().isin(known)]
    notes["oov_holdout_name_collisions_dropped"] = int(len(H) - len(h_unique))
    for p in take(h_unique).itertuples():
        queries.append(
            Query(
                f"oovname-{p.id}",
                "oov_text_holdout",
                p.short_name,
                None,
                None,
                None,
                split_of(p.id),
            )
        )
    # Variants often share a main photo across ids; such a "held-out" photo is in the index.
    photos = held_out_photos(index)
    notes["oov_holdout_photo_collisions_dropped"] = int(
        H["primary_image"].notna().sum() - len(photos)
    )
    for p in take(photos).itertuples():
        queries.append(
            Query(
                f"oovimg-{p.id}",
                "oov_image_holdout",
                "",
                p.primary_image,
                None,
                None,
                split_of(p.id),
            )
        )

    oov = load_out_of_catalog()
    dropped = []
    for text in oov["products"] + oov["other"]:
        words = content_tokens(text)
        if words and any(words <= kw for kw in index.keyword_tokens):
            dropped.append(text)
            continue
        queries.append(
            Query(f"oov-{text}", "oov_text_other", text, None, None, None, split_of(text))
        )
    notes["oov_other_collisions_dropped"] = dropped
    return queries, notes


def held_out_photos(index: Index) -> pd.DataFrame:
    """Held-out products whose primary photo is not also a photo of an indexed product."""
    indexed = {u for urls in index.products["image_urls"] for u in urls}
    H = index.holdout
    has = H["primary_image"].map(lambda u: isinstance(u, str) and bool(u) and u not in indexed)
    return H[has]


class QueryImages:
    """Fetches all query images once (cached on disk), decodes one at a time."""

    def __init__(self, index: Index, refs: list[str], cache_dir: Path):
        self.base = Path(index.manifest.get("catalog_dir", "."))
        self.files, self.failed = images.prefetch(refs, self.base, cache_dir)

    def get(self, ref: str):
        if ref not in self.files:
            return None
        try:
            return images.open_rgb(self.files[ref])
        except images.ImageError:
            self.failed[ref] = "not_an_image"
            return None


def _configs(kind: str) -> list[tuple[str, dict]]:
    if kind in TEXT_KINDS:
        return [(m, {"text_mode": m}) for m in ("dense", "bm25", "hybrid")]
    if kind == "image_alt_text":
        return [("image", {"text_with_image": False})] + [
            (f"fusion@{w:g}", {"fusion_weight": w}) for w in FUSION_GRID
        ]
    return [("image", {})]


def run_retrieval(
    index: Index, queries: list[Query], qimages: QueryImages, serve_k: int = 5
) -> pd.DataFrame:
    """Search at k = 10 for the ranking metrics; guard signals are taken at the serving k."""
    retriever = Retriever(index)
    leaves = index.products["leaf_category"]
    rows = []
    for q in queries:
        image = qimages.get(q.image_ref) if q.image_ref else None
        if q.image_ref and image is None:
            continue
        for config, kwargs in _configs(q.kind):
            r = retriever.search(q.text, image, k=K_EVAL, **kwargs)
            ids = r.product_ids
            gold_rank = ids.index(q.gold_id) + 1 if q.gold_id in ids else None
            gold_hit = next((h for h in r.hits if h.product_id == q.gold_id), None)
            words = set(r.signals.get("content_tokens", []))
            served = r.hits[:serve_k]
            overlap = max((retriever._overlap(words, h.row) for h in served), default=0.0)
            cat_p5 = None
            if q.gold_leaf:
                top = [leaves.iat[h.row] for h in r.hits[:5]]
                cat_p5 = sum(t == q.gold_leaf for t in top) / max(len(top), 1)
            rows.append({
                "qid": q.qid, "kind": q.kind, "split": q.split, "config": config,
                "production": config == PRODUCTION_CONFIG.get(q.kind, "hybrid"),
                "route": r.route, "n_hits": len(served), "gold_rank": gold_rank,
                "cat_top1": None if not q.gold_leaf else bool(r.hits) and leaves.iat[r.hits[0].row] == q.gold_leaf,
                "cat_p5": cat_p5,
                "gold_image_cos": gold_hit.image_cos if gold_hit else None,
                "top_text_cos": r.signals.get("top_text_cos"),
                "top_image_cos": r.signals.get("top_image_cos"),
                "max_overlap": overlap if words else 0.0,
                "image_margin": r.signals.get("image_margin"),
                "latency_ms": sum(r.timings_ms.values()),
            })  # fmt: skip
    return pd.DataFrame(rows)


def _hit(df: pd.DataFrame, k: int) -> pd.Series:
    return df["gold_rank"].notna() & (df["gold_rank"] <= k)


def retrieval_metrics(df: pd.DataFrame) -> pd.DataFrame:
    out = []
    for (kind, config), g in df[df["kind"].isin(ANSWERABLE)].groupby(
        ["kind", "config"], sort=False
    ):
        n = len(g)
        if kind == "text_category":
            k1 = int(g["cat_top1"].sum())
            out.append({"kind": kind, "config": config, "n": n, "hit1": k1 / n, "hit1_ci": rate_ci(k1, n),
                        "hit5": float(g["cat_p5"].mean()), "mrr10": float("nan"), "metric": "category"})  # fmt: skip
            continue
        k1, k5 = int(_hit(g, 1).sum()), int(_hit(g, 5).sum())
        rr = g["gold_rank"].map(lambda r: 0.0 if pd.isna(r) else 1.0 / r)
        out.append({"kind": kind, "config": config, "n": n, "hit1": k1 / n, "hit1_ci": rate_ci(k1, n),
                    "hit5": k5 / n, "mrr10": float(rr.mean()), "metric": "product"})  # fmt: skip
    return pd.DataFrame(out)


def paired(df: pd.DataFrame, kind: str, a: str, b: str) -> dict | None:
    g = df[df["kind"] == kind]
    ga = g[g["config"] == a].set_index("qid")
    gb = g[g["config"] == b].set_index("qid")
    common = ga.index.intersection(gb.index)
    if not len(common):
        return None
    if kind == "text_category":
        xa, xb = ga.loc[common, "cat_top1"].astype(bool), gb.loc[common, "cat_top1"].astype(bool)
    else:
        xa, xb = _hit(ga.loc[common], 1), _hit(gb.loc[common], 1)
    return {"kind": kind, "a": a, "b": b, "n": len(common), "a_hit1": float(xa.mean()),
            "b_hit1": float(xb.mean()), **stats.mcnemar_exact(xa.tolist(), xb.tolist())}  # fmt: skip


def fit_fusion_weight(df: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    """Hit@1 of each image+text weight on dev and test; the weight is chosen on dev."""
    g = df[(df["kind"] == "image_alt_text") & df["config"].str.startswith("fusion@")]
    rows = []
    for config, gc in g.groupby("config"):
        w = float(config.split("@")[1])
        rows.append({"weight": w, **{f"{s}_hit1": float(_hit(gc[gc["split"] == s], 1).mean())
                                     for s in ("dev", "test")}})  # fmt: skip
    sweep = pd.DataFrame(rows, columns=["weight", "dev_hit1", "test_hit1"]).sort_values("weight")
    if sweep.empty:
        return sweep, FUSION_GRID[2]
    best = sweep.sort_values(["dev_hit1", "weight"], ascending=[False, True]).iloc[0]["weight"]
    return sweep, float(best)


# -- guard ---------------------------------------------------------------------------------
def _as_retrieval(row) -> Retrieval:
    signals = {
        k: row[k] for k in ("top_text_cos", "top_image_cos", "max_overlap") if pd.notna(row[k])
    }
    return Retrieval(route=row["route"], hits=[None] * int(row["n_hits"]), signals=signals)


def answers(prod: pd.DataFrame, th: Thresholds | None) -> pd.Series:
    """Would the assistant pass these queries to the model? None = no guard at all."""
    if th is None:
        return prod["n_hits"] > 0
    return prod.apply(lambda r: decide(_as_retrieval(r), th)[0], axis=1)


def v1_rule(prod: pd.DataFrame) -> pd.Series:
    """The first version: answer whenever the top cosine is >= 0.25."""
    cos = prod["top_image_cos"].where(prod["route"].str.startswith("image"), prod["top_text_cos"])
    return (prod["n_hits"] > 0) & (cos.fillna(0) >= V1_COSINE)


def _balanced(pred: pd.Series, answerable: pd.Series) -> float:
    tpr = pred[answerable].mean() if answerable.any() else 1.0
    tnr = (~pred[~answerable]).mean() if (~answerable).any() else 1.0
    return float((tpr + tnr) / 2)


def _grid(values: pd.Series, steps: int, digits: int) -> list[float]:
    """Candidate thresholds: 0 and the quantiles of the observed scores."""
    v = values.dropna().to_numpy(dtype=float)
    if not len(v):
        return [0.0]
    return sorted({0.0, *np.round(np.quantile(v, np.linspace(0, 1, steps)), digits).tolist()})


def calibrate(prod: pd.DataFrame) -> tuple[Thresholds, dict]:
    dev = prod[prod["split"] == "dev"]
    text = dev[dev["kind"].isin(TEXT_KINDS)]
    t_ans = text["kind"].isin(ANSWERABLE)
    searched = (text["n_hits"] > 0) & (text["route"] != "none")  # decide() refuses the rest
    best = (-1.0, 0.0, 0.0)
    for o in (0.0, 0.25, 1 / 3, 0.5, 2 / 3, 0.75, 1.0):
        for c in _grid(text["top_text_cos"], 21, 3):
            pred = searched & (text["max_overlap"] >= o) & (text["top_text_cos"].fillna(1.0) >= c)
            score = _balanced(pred, t_ans)
            if score > best[0] + 1e-9:
                best = (score, o, c)
    img = dev[dev["kind"].isin(("image_alt", "oov_image_holdout"))]
    i_ans = img["kind"].eq("image_alt")
    best_i = (-1.0, 0.0)
    for c in _grid(img["top_image_cos"], 41, 4):
        score = _balanced(img["top_image_cos"].fillna(0) >= c, i_ans)
        if score > best_i[0] + 1e-9:
            best_i = (score, c)
    th = Thresholds(
        min_overlap=float(best[1]), text_cos=float(best[2]), image_cos=float(best_i[1]),
        source=f"calibrated {date.today().isoformat()} on {len(dev):,} dev queries",
    )  # fmt: skip
    return th, {"text_dev_balanced_acc": best[0], "image_dev_balanced_acc": best_i[0],
                "dev_text_queries": len(text), "dev_image_queries": len(img)}  # fmt: skip


def guard_table(prod: pd.DataFrame, th: Thresholds) -> pd.DataFrame:
    test = prod[prod["split"] == "test"].copy()
    policies = {
        "no guard": answers(test, None),
        "v1: cosine >= 0.25": v1_rule(test),
        "default thresholds": answers(test, Thresholds()),
        "calibrated (this run)": answers(test, th),
    }
    rows = []
    for policy, pred in policies.items():
        row = {"policy": policy}
        for kind in KINDS:
            mask = test["kind"] == kind
            n = int(mask.sum())
            k = int(pred[mask].sum()) if kind in ANSWERABLE else int((~pred[mask]).sum())
            row[kind] = rate_ci(k, n)
            row[f"{kind}_rate"] = k / n if n else float("nan")
        ans = test["kind"].isin(ANSWERABLE)
        row["balanced"] = _balanced(pred, ans)
        rows.append(row)
    return pd.DataFrame(rows)


# -- report --------------------------------------------------------------------------------
def run_results(index: Index, out: Path, cache_dir: Path, n: int = 300, seed: int = 7,
                write_guard: bool = True) -> dict:  # fmt: skip
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    queries, notes = build_queries(index, n=n, seed=seed)
    qimages = QueryImages(index, [q.image_ref for q in queries if q.image_ref], cache_dir)
    df = run_retrieval(index, queries, qimages)
    sweep, weight = fit_fusion_weight(df)
    fused = df["kind"] == "image_alt_text"
    df.loc[fused, "production"] = df.loc[fused, "config"] == f"fusion@{weight:g}"
    # the weight was chosen on dev, so photo + words is reported on test only
    shown = ~fused | (df["config"].isin(["image", f"fusion@{weight:g}"]) & (df["split"] == "test"))
    metrics = retrieval_metrics(df[shown])
    prod = df[df["production"]].copy()
    th, calib = calibrate(prod)
    th.fusion_weight = weight
    th.index_fingerprint = index.manifest["fingerprint"]
    gtable = guard_table(prod, th)
    if write_guard:
        th.save(index.dir / CALIBRATION_FILE)
    comparisons = [c for c in (
        paired(df, "text_name", "hybrid", "dense"), paired(df, "text_name", "hybrid", "bm25"),
        paired(df, "text_category", "hybrid", "dense"),
        paired(df[df["split"] == "test"], "image_alt_text", f"fusion@{weight:g}", "image"),
    ) if c]  # fmt: skip

    alt = df[(df["kind"] == "image_alt") & (df["config"] == "image")]
    near = alt["gold_image_cos"].fillna(0) >= 0.98
    alt_far = alt[~near]
    m, q = index.manifest, index.quality()
    summary = {
        "encoder": m["encoder"],
        "catalog_rows": q["rows_in"], "products_kept": q["kept"], "quarantined": q["quarantined"],
        "products_indexed": m["counts"]["products_indexed"], "held_out": m["counts"]["products_held_out"],
        "images_indexed": m["counts"]["images_indexed"], "image_failures": m["counts"]["image_failures"],
        "queries": dict(Counter(qq.kind for qq in queries)),
        "query_image_failures": len(qimages.failed),
        "guard": asdict(th), "calibration": calib,
        "alt_images_near_identical_share": float(near.mean()) if len(alt) else None,
        "alt_image_hit1_excluding_near_identical": float(_hit(alt_far, 1).mean()) if len(alt_far) else None,
        "runtime_s": round(time.perf_counter() - t0, 1),
    }  # fmt: skip
    for r in metrics.itertuples():
        config = "fusion" if r.config.startswith("fusion@") else r.config
        summary[f"{r.kind}_{config}_hit1"] = r.hit1
        summary[f"{r.kind}_{config}_hit5"] = r.hit5
    summary["fusion_weight"] = weight
    cal = gtable[gtable["policy"] == "calibrated (this run)"].iloc[0]
    v1 = gtable[gtable["policy"] == "v1: cosine >= 0.25"].iloc[0]
    for kind in KINDS:
        summary[f"guard_test_{kind}"] = cal[f"{kind}_rate"]
        summary[f"v1_test_{kind}"] = v1[f"{kind}_rate"]

    df.to_csv(out / "retrieval_by_query.csv", index=False)
    metrics.to_csv(out / "retrieval_metrics.csv", index=False)
    gtable.to_csv(out / "guard_test.csv", index=False)
    pd.DataFrame(comparisons).to_csv(out / "paired_comparisons.csv", index=False)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    sweep.to_csv(out / "fusion_weight_sweep.csv", index=False)
    (out / "RESULTS.md").write_text(_results_md(index, q, queries, notes, metrics, comparisons,
                                                gtable, th, calib, prod, summary, sweep))  # fmt: skip
    return summary


def _results_md(
    index, q, queries, notes, metrics, comparisons, gtable, th, calib, prod, summary, sweep
) -> str:
    m = index.manifest
    c = m["counts"]
    parts = [
        "# Results",
        "",
        f"Generated by `mpr results` from `{m['catalog_file']}` with encoder `{m['encoder']}`. "
        "Do not edit by hand.",
        "",
        "## Catalog",
        "",
        md_table(
            ["", "rows"],
            [
                ["raw rows", q["rows_in"]],
                ["kept", q["kept"]],
                ["quarantined", q["quarantined"]],
                *[[f"  {r}", v] for r, v in q["drop_reasons"].items()],
                *[[f"kept, flagged {f}", v] for f, v in q["flags"].items()],
            ],
        ),  # fmt: skip
        "",
        f"{len(q['empty_columns'])} of the raw columns are empty in every row: "
        + ", ".join(f"`{x}`" for x in q["empty_columns"])
        + ".",
        f"{q['leaf_categories']:,} leaf categories. Top categories: "
        + ", ".join(f"{k} ({v:,})" for k, v in q["top_categories"].items())
        + ".",
        "",
        "## Index",
        "",
        md_table(
            ["", ""],
            [
                ["products indexed", c["products_indexed"]],
                [f"held out of the index ({m['holdout_pct']}%)", c["products_held_out"]],
                ["primary images indexed", c["images_indexed"]],
                ["image failures", c["image_failures"]],
                *[[f"  {k}", v] for k, v in m["image_failure_reasons"].items()],
                ["build time (s)", m["timings_s"]["total"]],
            ],
        ),  # fmt: skip
        "",
        "## Benchmark",
        "",
        md_table(
            ["kind", "what the query is", "dev", "test"],
            [
                [
                    k,
                    d,
                    sum(1 for x in queries if x.kind == k and x.split == "dev"),
                    sum(1 for x in queries if x.kind == k and x.split == "test"),
                ]
                for k, d in KINDS.items()
            ],
        ),  # fmt: skip
        "",
        f"Dropped as ambiguous: {notes['text_name_ambiguous_dropped']:,} products whose short "
        f"name is shared with another product; {notes['oov_holdout_name_collisions_dropped']:,} "
        "held-out products whose short name matches an indexed product; "
        f"{notes['oov_holdout_photo_collisions_dropped']:,} held-out products whose photo is "
        "also an indexed product's photo; "
        f"{len(notes['oov_other_collisions_dropped'])} out-of-catalog queries that collide with "
        f"the catalog ({', '.join(notes['oov_other_collisions_dropped']) or 'none'}). "
        f"Query images that could not be fetched: {summary['query_image_failures']}.",
        "",
        "## Retrieval (k = 10)",
        "",
        "Dev + test, except `image_alt_text` (test only: its fusion weight is chosen on dev). "
        "Category rows: Hit@1 = the top product is in the category; the Hit@5 column holds "
        "precision@5 (share of the top 5 in the category).",
        "",
        md_table(
            ["kind", "config", "n", "Hit@1 (95% CI)", "Hit@5", "MRR@10"],
            [
                [
                    r.kind,
                    r.config,
                    r.n,
                    r.hit1_ci,
                    pct(r.hit5),
                    "–" if np.isnan(r.mrr10) else f"{r.mrr10:.3f}",
                ]
                for r in metrics.itertuples()
            ],
        ),  # fmt: skip
        "",
        "Paired comparisons on the same queries (Hit@1, exact McNemar):",
        "",
        md_table(
            ["kind", "A", "B", "n", "A", "B", "only A", "only B", "p"],
            [
                [
                    x["kind"],
                    x["a"],
                    x["b"],
                    x["n"],
                    pct(x["a_hit1"]),
                    pct(x["b_hit1"]),
                    x["only_a"],
                    x["only_b"],
                    f"{x['p']:.3g}",
                ]
                for x in comparisons
            ],
        ),  # fmt: skip
        "",
        f"Image + text: the photo picks the candidates and the words re-rank them "
        f"(image cosine + w x word overlap). w = {th.fusion_weight:g} was chosen on dev:",
        "",
        md_table(
            ["w", "dev Hit@1", "test Hit@1"],
            [
                [
                    f"{r.weight:g}" + (" (chosen)" if r.weight == th.fusion_weight else ""),
                    pct(r.dev_hit1),
                    pct(r.test_hit1),
                ]
                for r in sweep.itertuples()
            ],
        ),  # fmt: skip
        "",
        "Second listing photos that are near-copies of the indexed one (cosine >= 0.98): "
        f"{pct(summary['alt_images_near_identical_share'])}. Image Hit@1 without them: "
        f"{pct(summary['alt_image_hit1_excluding_near_identical'])}.",
        "",
        "## Guard (test split)",
        "",
        f"Fitted on the dev split: product-word overlap >= {th.min_overlap:.2f}, text cosine >= "
        f"{th.text_cos:.3f}, image cosine >= {th.image_cos:.3f} (dev balanced accuracy: text "
        f"{calib['text_dev_balanced_acc']:.3f}, image {calib['image_dev_balanced_acc']:.3f}). "
        "Answerable kinds show the share passed to the model; out-of-catalog kinds show the "
        "share refused.",
        "",
        md_table(
            ["policy", *KINDS, "balanced acc."],
            [
                [r["policy"], *[r[k] for k in KINDS], f"{r['balanced']:.3f}"]
                for _, r in gtable.iterrows()
            ],
        ),  # fmt: skip
        "",
        "## Retrieval latency (encode + search, per query)",
        "",
        md_table(
            ["route", "n", "p50 ms", "p95 ms"],
            [
                [
                    route,
                    len(g),
                    stats.percentile(g["latency_ms"].tolist(), 0.5),
                    stats.percentile(g["latency_ms"].tolist(), 0.95),
                ]
                for route, g in prod.groupby("route")
            ],
        ),  # fmt: skip
        "",
    ]
    return "\n".join(parts)


# -- end to end ----------------------------------------------------------------------------
_AMOUNT = re.compile(r"\$\s*(\d[\d,]*(?:\.\d+)?)")
QA_KINDS = ("qa_price", "qa_category", "qa_picture", "qa_image_price", "qa_followup",
            "qa_oov_text", "qa_oov_image")  # fmt: skip


def build_qa(index: Index, n: int = 20, seed: int = 11) -> list[dict]:
    rng = np.random.default_rng(seed)
    P, H = index.products, index.holdout
    test = P[P["id"].map(split_of) == "test"]
    names = P["short_name"].str.lower()
    test = test[test["short_name"].str.lower().map(names.value_counts()) == 1]
    priced = test[test["price_min"].notna()]
    imaged = set(index.image_rows["product_row"].tolist())
    with_alt = priced[[index.row_of_id[i] in imaged and len(u) > 1 for i, u in zip(priced["id"], priced["image_urls"], strict=True)]]  # fmt: skip
    h_test = H[(H["id"].map(split_of) == "test") & ~H["short_name"].str.lower().isin(set(names))]

    def take(frame):
        if len(frame) <= n:
            return frame
        return frame.iloc[np.sort(rng.choice(len(frame), n, replace=False))]

    items = []
    for p in take(priced).itertuples():
        items.append(
            {
                "kind": "qa_price",
                "question": f"How much does the {p.short_name} cost?",
                "gold_id": p.id,
            }
        )
    for p in take(test).itertuples():
        items.append(
            {
                "kind": "qa_category",
                "question": f"What category is the {p.short_name} listed in?",
                "gold_id": p.id,
            }
        )
    for p in take(test[test["primary_image"].notna()]).itertuples():
        items.append(
            {
                "kind": "qa_picture",
                "question": f"Can you show me a picture of the {p.short_name}?",
                "gold_id": p.id,
            }
        )
    for p in take(with_alt).itertuples():
        items.append(
            {
                "kind": "qa_image_price",
                "question": "How much is this?",
                "image_ref": p.image_urls[1],
                "gold_id": p.id,
            }
        )
    for p in take(priced).itertuples():
        items.append(
            {
                "kind": "qa_followup",
                "pre": f"Tell me about the {p.short_name}.",
                "question": "How much is it?",
                "gold_id": p.id,
            }
        )
    oov = [f"How much does the {p.short_name} cost?" for p in h_test.itertuples()]
    oov += [
        f"Do you have the {t}?" for t in load_out_of_catalog()["products"] if split_of(t) == "test"
    ]
    for text in (
        [oov[i] for i in np.sort(rng.choice(len(oov), min(n, len(oov)), replace=False))]
        if oov
        else []
    ):
        items.append({"kind": "qa_oov_text", "question": text, "gold_id": None})
    photos = held_out_photos(index)
    for p in take(h_test[h_test["id"].isin(photos["id"])]).itertuples():
        items.append({"kind": "qa_oov_image", "question": "What is this product and how much is it?", "image_ref": p.primary_image, "gold_id": None})  # fmt: skip
    for i, it in enumerate(items):
        it["qid"] = f"{it['kind']}-{i}"
    return items


def grade(item: dict, ans, index: Index) -> tuple[bool, str]:
    cited = [s["id"] for s in ans.sources]
    if ans.status == "error":
        return False, "error"
    if item["gold_id"] is None:
        return (True, "ok") if not cited else (False, "answered_out_of_catalog")
    if not cited:
        return False, "refused"
    if item["gold_id"] not in cited:
        return False, "wrong_product"
    p = index.products.iloc[index.row_of_id[item["gold_id"]]]
    text = ans.text
    if item["kind"] in ("qa_price", "qa_image_price", "qa_followup"):
        gold = {round(float(p["price_min"]), 2), round(float(p["price_max"]), 2)}
        found = {round(float(a.replace(",", "")), 2) for a in _AMOUNT.findall(text)}
        return (True, "ok") if gold & found else (False, "missing_value")
    if item["kind"] == "qa_category":
        return (
            (True, "ok") if p["leaf_category"].lower() in text.lower() else (False, "missing_value")
        )
    if item["kind"] == "qa_picture":
        return (
            (True, "ok")
            if p["primary_image"] and p["primary_image"] in text
            else (False, "missing_value")
        )
    return True, "ok"


def run_e2e(assistant: Assistant, items: list[dict], cache_dir: Path) -> pd.DataFrame:
    qimages = QueryImages(
        assistant.index, [i["image_ref"] for i in items if i.get("image_ref")], cache_dir
    )
    rows = []
    for it in items:
        image = qimages.get(it["image_ref"]) if it.get("image_ref") else None
        if it.get("image_ref") and image is None:
            continue
        history = []
        t = time.perf_counter()
        try:
            if it.get("pre"):
                first = assistant.ask(it["pre"])
                history = [{"role": "user", "content": it["pre"]},
                           {"role": "assistant", "content": first.text,
                            "product_ids": [s["id"] for s in first.sources]}]  # fmt: skip
                t = time.perf_counter()
            ans = assistant.ask(it["question"], image, history)
        except Exception as exc:  # one bad reply must not lose the whole run
            ans = Answer("error", f"{type(exc).__name__}: {exc}", flags=["exception"])
        ok, mode = grade(it, ans, assistant.index)
        rows.append({
            "qid": it["qid"], "kind": it["kind"], "question": it["question"], "gold_id": it["gold_id"],
            "status": ans.status, "route": ans.route, "cited": ";".join(s["id"] for s in ans.sources),
            "correct": ok, "outcome": mode, "flags": ";".join(ans.flags), "answer": ans.text,
            "latency_ms": (time.perf_counter() - t) * 1000, "llm_ms": ans.timings_ms.get("llm"),
        })  # fmt: skip
    return pd.DataFrame(rows)


def write_e2e(df: pd.DataFrame, out: Path, model: str, guard_on: bool, encoder: str) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    tag = re.sub(r"[^a-z0-9.]+", "-", model.lower()).strip("-") + ("" if guard_on else "_no-guard")
    ans_mask = df["kind"].isin([k for k in QA_KINDS if "oov" not in k])
    answered = df[df["status"] == "answered"]
    unsupported = answered["flags"].str.contains("unsupported_").sum()
    summary = {
        "model": model, "guard": guard_on, "encoder": encoder, "n": len(df), "date": date.today().isoformat(),
        "answerable_correct": float(df.loc[ans_mask, "correct"].mean()) if ans_mask.any() else None,
        "out_of_catalog_refused": float(df.loc[~ans_mask, "correct"].mean()) if (~ans_mask).any() else None,
        "unsupported_claim_rate": float(unsupported / len(answered)) if len(answered) else None,
        "bad_json": int(df["flags"].str.contains("llm_bad_json").sum()),
        "invalid_citations": int(df["flags"].str.contains("invalid_citation").sum()),
        "latency_p50_ms": stats.percentile(df["latency_ms"].tolist(), 0.5),
        "latency_p95_ms": stats.percentile(df["latency_ms"].tolist(), 0.95),
        "by_kind": {k: float(g["correct"].mean()) for k, g in df.groupby("kind")},
        "outcomes": df["outcome"].value_counts().to_dict(),
    }  # fmt: skip
    rows = []
    for kind in QA_KINDS:
        g = df[df["kind"] == kind]
        if not len(g):
            continue
        oc = g["outcome"].value_counts()
        rows.append([kind, len(g), rate_ci(int(g["correct"].sum()), len(g)),
                     *(int(oc.get(x, 0)) for x in ("refused", "wrong_product", "missing_value", "answered_out_of_catalog", "error"))])  # fmt: skip
    md = "\n".join(
        [
            f"# End-to-end evaluation: {model}" + ("" if guard_on else " (guard off)"),
            "",
            f"Generated by `mpr eval` on {summary['date']}; encoder `{encoder}`; {len(df)} questions "
            "about test-split products. Correct = cites the gold product and states the gold value.",
            "",
            md_table(
                [
                    "kind",
                    "n",
                    "correct (95% CI)",
                    "refused",
                    "wrong product",
                    "missing value",
                    "answered out-of-catalog",
                    "error",
                ],
                rows,
            ),
            "",
            md_table(
                ["", ""],
                [
                    ["answerable questions correct", pct(summary["answerable_correct"])],
                    ["out-of-catalog questions refused", pct(summary["out_of_catalog_refused"])],
                    [
                        "answers with a price or URL not in the context",
                        pct(summary["unsupported_claim_rate"]),
                    ],
                    ["replies that were not valid JSON", summary["bad_json"]],
                    [
                        "replies citing a label that was not in the context",
                        summary["invalid_citations"],
                    ],
                    [
                        "latency p50 / p95 (ms)",
                        f"{summary['latency_p50_ms']:,.0f} / {summary['latency_p95_ms']:,.0f}",
                    ],
                ],
            ),  # fmt: skip
            "",
        ]
    )
    (out / f"e2e_{tag}.md").write_text(md)
    df.to_csv(out / f"e2e_{tag}.csv", index=False)
    (out / f"e2e_{tag}.json").write_text(json.dumps(summary, indent=2, default=float))
    runs = out / "E2E_RUNS.md"
    if not runs.exists():
        runs.write_text(
            "# End-to-end runs\n\nOne row per `mpr eval`. Details in the linked file.\n\n"
            "| date | model | guard | encoder | n | answerable correct | out-of-catalog refused | unsupported claims | p50 ms | details |\n"
            "|---|---|---|---|---|---|---|---|---|---|\n"
        )
    with runs.open("a") as f:
        f.write(
            f"| {summary['date']} | {model} | {'on' if guard_on else 'off'} | {encoder} | {len(df)} | "
            f"{pct(summary['answerable_correct'])} | {pct(summary['out_of_catalog_refused'])} | "
            f"{pct(summary['unsupported_claim_rate'])} | {summary['latency_p50_ms']:,.0f} | "
            f"[e2e_{tag}.md](e2e_{tag}.md) |\n"
        )
    return summary
