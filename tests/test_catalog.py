import csv
import json

import pandas as pd
import pytest

from mpr import catalog, cli, sample
from mpr.text import content_tokens, short_name


def test_planted_defects_are_quarantined_with_their_reason(built):
    q = json.loads((built.artifacts / "quality.json").read_text())
    p = built.planted
    assert (q["rows_in"], q["kept"], q["quarantined"]) == (
        p["rows_in"],
        p["kept"],
        p["quarantined"],
    )
    assert q["drop_reasons"] == p["drop_reasons"]
    assert q["flags"] == p["flags"]
    assert q["kept"] + q["quarantined"] == q["rows_in"]
    quarantine = pd.read_csv(built.artifacts / "quarantine.csv")
    assert len(quarantine) == p["quarantined"]


def test_first_copy_of_a_repeated_id_wins(built):
    raw = catalog.read_raw(built.catalog)
    dup_ids = raw["Uniq Id"][raw["Uniq Id"].duplicated() & (raw["Uniq Id"] != "")].unique()
    assert len(dup_ids) == 3
    idx = built.index()
    kept = pd.concat([idx.products, idx.holdout])
    for uid in dup_ids:
        first = raw[raw["Uniq Id"] == uid].iloc[0]
        row = kept[kept["id"] == uid].iloc[0]
        assert row["name"] == first["Product Name"]
        assert "(2-Pack)" not in row["name"]


def test_cleaning_rules(built):
    idx = built.index()
    products = pd.concat([idx.products, idx.holdout])
    for urls in products["image_urls"]:
        assert not any("transparent-pixel" in u for u in urls)
    for feats in products["features"]:
        assert not any("make sure this fits" in f.lower() for f in feats)
    assert products["category_path"].str.contains(" > ").all()
    assert (products["leaf_category"] == products["category_path"].str.split(" > ").str[-1]).all()


@pytest.mark.parametrize(
    "text, expected",
    [("$14.99", (14.99, 14.99)), ("$5.31 - $11.07", (5.31, 11.07)), ("$1,299.00", (1299.0, 1299.0)),
     ("Currently unavailable.", (None, None)), ("", (None, None))],
)  # fmt: skip
def test_parse_price(text, expected):
    assert catalog.parse_price(text) == expected


def test_short_name_is_the_head_of_the_title():
    assert (
        short_name(
            "KidKraft Wooden Espresso Smoothie Set with Pretend Fruits & Vegetables Play Food"
        )
        == "KidKraft Wooden Espresso Smoothie Set"
    )
    assert short_name("Spot It! Card Game, 2-8 players") == "Spot It! Card Game"
    # brand-first titles: a too-short head is extended to the next separator
    assert (
        short_name("Buffalo Games - New York Twilight - 300 Large Piece Jigsaw Puzzle")
        == "Buffalo Games - New York Twilight"
    )
    assert (
        short_name("The Kids Room by Stupell Yellow Dump Truck with Blue Border Canvas")
        == "The Kids Room by Stupell Yellow Dump Truck"
    )
    assert short_name("LEGO") == "LEGO"
    assert content_tokens("How much does it cost?") == set()
    assert content_tokens("red bamboo longboard") == {"red", "bamboo", "longboard"}


def test_wrong_layout_exits_with_code_3(tmp_path, capsys):
    path = sample.write_broken(tmp_path / "broken")
    with pytest.raises(catalog.LayoutError):
        catalog.read_raw(path)
    code = cli.main(
        ["build", "--catalog", str(path), "--artifacts", str(tmp_path / "a"), "--encoder", "hash"]
    )
    assert code == 3
    assert "missing required columns" in capsys.readouterr().err
    assert not (tmp_path / "a" / "manifest.json").exists()


def test_quality_gate_rejects_a_mostly_bad_file(tmp_path, built):
    rows = list(csv.DictReader(built.catalog.open(encoding="utf-8")))
    for r in rows[: int(len(rows) * 0.4)]:
        r["Category"] = ""
    path = tmp_path / "bad.csv"
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=catalog.RAW_COLUMNS)
        w.writeheader()
        w.writerows(rows)
    code = cli.main(
        ["build", "--catalog", str(path), "--artifacts", str(tmp_path / "a"), "--encoder", "hash"]
    )
    assert code == 3
    assert (tmp_path / "a" / "_rejected" / "quarantine.csv").exists()
    assert not (tmp_path / "a" / "manifest.json").exists()
