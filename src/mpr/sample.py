"""Deterministic synthetic catalog in the real 28-column layout, with images.

Fictional brands only. Planted in it (and recorded in _planted.json so tests can check
the pipeline finds each one):

    defects     8 bad rows: 2 placeholder names, 2 without category, 3 repeated Uniq Ids
                (one exact re-delivery), 1 without Uniq Id
    flags       2 products with only a placeholder image, 1 unparseable price, 1 empty
                price, 1 with only boilerplate features, 1 image file that does not exist
    twins       a toy blender and a real countertop blender with the same photo, in
                different categories: image search alone cannot tell them apart, the
                words "countertop blender" can (this is the mixer -> toy blender failure
                from the first version of the project)
    alt images  every product has a second photo (shifted, rescaled, noisy) that is not
                indexed and serves as an image query
"""

from __future__ import annotations

import csv
import json
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from mpr.catalog import RAW_COLUMNS
from mpr.index import is_holdout

PLACEHOLDER = (
    "https://images-na.ssl-images-amazon.com/images/G/01/x-locale/common/transparent-pixel.jpg"
)
GENERIC = "Make sure this fits by entering your model number."

CATEGORIES = [
    ("Toys & Games | Building Toys | Building Sets", ["Building Set", "Brick Kit", "Construction Set"],
     ["{n} interlocking bricks", "compatible with major brick brands", "includes building guide"], (200, 60, 50)),
    ("Toys & Games | Games & Accessories | Card Games", ["Card Game", "Party Card Game", "Matching Game"],
     ["for 2 to {n} players", "rounds take about 15 minutes", "includes {n} cards"], (40, 90, 200)),
    ("Toys & Games | Pretend Play | Play Kitchen Sets", ["Play Kitchen Set", "Pretend Cooking Set", "Tea Party Set"],
     ["{n} pieces of play food", "wooden accessories", "encourages role play"], (240, 190, 40)),
    ("Sports & Outdoors | Skateboarding | Skateboards", ["Skateboard", "Longboard", "Cruiser Board"],
     ["{n}-ply maple deck", "ABEC-{n} bearings", "for riders up to 220 lbs"], (60, 160, 80)),
    ("Home & Kitchen | Kitchen & Dining | Blenders", ["Blender", "Personal Blender", "Countertop Blender"],
     ["{n}-watt motor", "BPA-free {n}-oz jar", "pulse and ice crush settings"], (120, 120, 130)),
    ("Toys & Games | Stuffed Animals & Plush Toys | Plush Figures", ["Plush Bear", "Plush Unicorn", "Plush Dinosaur"],
     ["{n} inches tall", "super soft fabric", "surface washable"], (220, 120, 200)),
]  # fmt: skip
BRANDS = ["Brightwood", "Kestrel", "Nimbus", "Larkspur", "Quillon", "Tamarack", "Ostrava",
          "Fenwick", "Halcyon", "Marlowe"]  # fmt: skip
ADJECTIVES = ["Classic", "Deluxe", "Mini", "Pro", "Junior", "Rainbow", "Wooden", "Turbo",
              "Cozy", "Galaxy", "Arctic", "Sunset"]  # fmt: skip
PER_CATEGORY = 20
HOLDOUT_PCT = 5


def _render(bg, shape: int, color, pos, size: int, alt: bool, rng: np.random.Generator):
    img = Image.new("RGB", (64, 64), bg)
    d = ImageDraw.Draw(img)
    x, y = pos
    if alt:  # a second photo of the same product: moved, resized, noisy
        x, y, size = x + int(rng.integers(-3, 4)), y + int(rng.integers(-3, 4)), size + 2
    box = [x - size, y - size, x + size, y + size]
    if shape == 0:
        d.ellipse(box, fill=color)
    elif shape == 1:
        d.rectangle(box, fill=color)
    else:
        d.polygon([(x, y - size), (x - size, y + size), (x + size, y + size)], fill=color)
    d.rectangle([4, 54, 4 + (shape + 1) * 12, 60], fill=tuple(255 - c for c in color))
    arr = np.asarray(img, dtype="int16")
    if alt:
        arr = arr + rng.normal(0, 6, arr.shape).astype("int16")
    return Image.fromarray(np.clip(arr, 0, 255).astype("uint8"))


def _uid(rng: random.Random, avoid_holdout: bool = False) -> str:
    while True:
        uid = f"{rng.getrandbits(128):032x}"
        if not avoid_holdout or not is_holdout(uid, HOLDOUT_PCT):
            return uid


def _asin(rng: random.Random) -> str:
    return "B0" + "".join(rng.choice("ABCDEFGHJKLMNPQRSTUVWXYZ0123456789") for _ in range(8))


def _row(**kw) -> dict:
    row = dict.fromkeys(RAW_COLUMNS, "")
    row.update(kw)
    return row


def generate(out: str | Path, seed: int = 42) -> dict:
    out = Path(out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    nrng = np.random.default_rng(seed)
    rows: list[dict] = []
    planted: dict = {"twins": {}}

    def add_product(cat_idx: int, j: int, name: str | None = None, image_key=None, **override):
        path, nouns, feats, bg = CATEGORIES[cat_idx]
        brand = rng.choice(BRANDS)
        noun = nouns[j % len(nouns)]
        model = f"{brand[:2].upper()}-{rng.randint(100, 999)}{j}"
        name = name or f"{brand} {rng.choice(ADJECTIVES)} {noun} {model} with Accessories for Kids"
        uid = override.pop("uid", None) or _uid(rng)
        asin = _asin(rng)
        price = round(rng.uniform(8, 160), 2)
        price_text = (
            f"${price:.2f}" if j % 7 else f"${price:.2f} - ${price + rng.randint(5, 40):.2f}"
        )
        features = [f.format(n=rng.randint(3, 12) * (10 if "watt" in f else 1)) for f in feats]
        shape, color = rng.randrange(3), tuple(rng.randrange(256) for _ in range(3))
        pos, size = (rng.randint(18, 46), rng.randint(18, 44)), rng.randint(7, 14)
        if image_key is not None:  # twins share one rendering, background included
            shape, color, pos, size, bg = image_key
        refs = []
        for k in range(2):
            ref = f"images/{uid}_{k}.png"
            _render(bg, shape, color, pos, size, alt=k == 1, rng=nrng).save(out / ref)
            refs.append(ref)
        row = _row(**{
            "Uniq Id": uid,
            "Product Name": name,
            "Category": path,
            "Selling Price": price_text,
            "Model Number": model,
            "About Product": " | ".join([GENERIC, *features]),
            "Product Specification": f"ProductDimensions:10x8x3inches|ItemWeight:1.2pounds|Itemmodelnumber:{model}",
            "Technical Details": f"Item Weight: 1.2 pounds|Manufacturer recommended age: 5 years and up|Item model number: {model}",
            "Shipping Weight": "1.5 pounds",
            "Image": "|".join([*refs, PLACEHOLDER]),
            "Product Url": f"https://www.amazon.com/{name.split(' with ')[0].replace(' ', '-')}/dp/{asin}",
            "Is Amazon Seller": "Y",
        })  # fmt: skip
        row.update(override)
        rows.append(row)
        return row

    for c in range(len(CATEGORIES)):
        for j in range(PER_CATEGORY):
            add_product(c, j)

    twin_look = (0, (230, 230, 235), (32, 30), 13, (250, 250, 250))
    toy = add_product(2, 1, name="Brightwood Smoothie Station Play Blender with Pretend Fruit",
                      image_key=twin_look, uid=_uid(rng, avoid_holdout=True))  # fmt: skip
    real = add_product(4, 2, name="Kestrel PowerBlend 600 Countertop Blender with 48 oz Jar",
                       image_key=twin_look, uid=_uid(rng, avoid_holdout=True))  # fmt: skip
    planted["twins"] = {
        "toy_id": toy["Uniq Id"],
        "real_id": real["Uniq Id"],
        "query_image": f"images/{real['Uniq Id']}_1.png",
        "query_text": "countertop blender",
    }

    # Flags: kept rows with a known problem.
    good = [r for r in rows if r["Uniq Id"] not in (toy["Uniq Id"], real["Uniq Id"])]
    for r in good[3:5]:
        r["Image"] = PLACEHOLDER
    good[10]["Selling Price"] = "Currently unavailable."
    good[11]["Selling Price"] = ""
    good[12]["About Product"] = GENERIC
    good[13]["Image"] = f"images/{good[13]['Uniq Id']}_missing.png"
    planted["missing_image_id"] = good[13]["Uniq Id"]

    # Defects: rows that must end up in the quarantine.
    bad = [
        _row(**{**good[20], "Uniq Id": _uid(rng), "Product Name": "-"}),
        _row(**{**good[21], "Uniq Id": _uid(rng), "Product Name": ""}),
        _row(**{**good[22], "Uniq Id": _uid(rng), "Category": ""}),
        _row(**{**good[23], "Uniq Id": _uid(rng), "Category": " | "}),
        _row(**good[30]),  # exact re-delivery of a row
        _row(**{**good[31], "Product Name": good[31]["Product Name"] + " (2-Pack)"}),
        _row(**{**good[32], "Selling Price": "$1.00"}),
        _row(**{**good[33], "Uniq Id": ""}),
    ]
    order = list(range(len(rows) + len(bad)))
    rng.shuffle(order)
    combined = rows + bad
    # Shuffle, but keep every original before its duplicate so "first copy wins" is defined.
    originals = {r["Uniq Id"]: i for i, r in enumerate(rows)}
    final = sorted(range(len(combined)), key=lambda i: order[i])
    seen, out_rows = set(), []
    deferred = []
    for i in final:
        r = combined[i]
        if i >= len(rows) and r["Uniq Id"] in originals and r["Uniq Id"] not in seen:
            deferred.append(r)
            continue
        seen.add(r["Uniq Id"])
        out_rows.append(r)
    out_rows += deferred

    with (out / "catalog.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=RAW_COLUMNS)
        writer.writeheader()
        writer.writerows(out_rows)

    planted.update({
        "rows_in": len(out_rows),
        "kept": len(rows),
        "quarantined": len(bad),
        "drop_reasons": {"missing_id": 1, "duplicate_id": 3, "invalid_name": 2, "missing_category": 2},
        "flags": {"no_image": 2, "price_unparsed": 1, "no_price": 1, "no_features": 1},
        "image_failures": 1,
        "holdout_pct": HOLDOUT_PCT,
        "seed": seed,
    })  # fmt: skip
    (out / "_planted.json").write_text(json.dumps(planted, indent=2))
    return planted


def write_broken(out: str | Path) -> Path:
    """A file in another PromptCloud Amazon layout (2020 listing crawl): must be rejected."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "catalog.csv"
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["Crawl Timestamp", "Pageurl", "Title", "Price", "Five Star", "Total Ratings"])
        w.writerow(["2020-11-01 10:00:00 +0000", "https://www.amazon.com/dp/B000000000",
                    "Some product", "$9.99", "70%", "120"])  # fmt: skip
    return path
