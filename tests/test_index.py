import csv
import shutil

import pandas as pd

from mpr import index


def test_manifest_counts(built):
    m = built.index().manifest
    c = m["counts"]
    assert c["rows_in"] == built.planted["rows_in"]
    assert c["products_kept"] == built.planted["kept"]
    assert c["products_indexed"] + c["products_held_out"] == c["products_kept"]
    assert c["image_failures"] == built.planted["image_failures"]
    assert m["image_failure_reasons"] == {"missing_file": 1}
    failures = pd.read_csv(built.artifacts / "image_failures.csv")
    assert failures["product_id"].tolist() == [built.planted["missing_image_id"]]
    # products without a usable image get no image vector; everything else does
    idx = built.index()
    no_image = idx.products["primary_image"].isna().sum()
    assert c["images_indexed"] == len(idx.products) - no_image - c["image_failures"]


def test_rebuild_is_skipped(built):
    result = index.build(built.catalog, built.artifacts, "hash", built.cache, holdout_pct=5)
    assert result.status == "skipped"


def test_changed_catalog_only_encodes_new_rows(built, tmp_path):
    artifacts = built.copy_artifacts(tmp_path / "a")
    rows = list(csv.DictReader(built.catalog.open(encoding="utf-8")))
    extra = dict(rows[0])
    extra["Uniq Id"] = "f" * 32
    extra["Product Name"] = "Fenwick Velvet Gift Box with Ribbon"
    path = tmp_path / "data" / "catalog.csv"
    path.parent.mkdir()
    shutil.copytree(built.data / "images", path.parent / "images")
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows([*rows, extra])
    result = index.build(path, artifacts, "hash", built.cache, holdout_pct=5)
    assert result.status == "built"
    held = index.is_holdout(extra["Uniq Id"], 5)
    assert result.manifest["counts"]["text_newly_encoded"] == (0 if held else 1)
    assert result.manifest["counts"]["images_newly_encoded"] == 0  # same photo as rows[0]


def test_holdout_is_deterministic_and_disjoint(built):
    idx = built.index()
    assert set(idx.products["id"]).isdisjoint(idx.holdout["id"])
    assert all(index.is_holdout(pid, 5) for pid in idx.holdout["id"])
    assert not any(index.is_holdout(pid, 5) for pid in idx.products["id"])
    twins = built.planted["twins"]
    assert {twins["toy_id"], twins["real_id"]} <= set(idx.products["id"])


def test_index_rows_line_up(built):
    idx = built.index()
    assert idx.text_index.ntotal == len(idx.products)
    assert idx.image_index.ntotal == len(idx.image_rows)
    for r in idx.image_rows.itertuples():
        assert idx.products["primary_image"].iat[r.product_row] == r.ref
