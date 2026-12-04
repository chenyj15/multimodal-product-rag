"""Raw catalog CSV -> clean product table + reason-coded quarantine + quality report.

The input is the PromptCloud "Amazon Product Dataset 2020" layout (28 columns, most of them
empty). Every raw line ends up in exactly one place: the product table or the quarantine,
so `kept + quarantined == rows_in` always holds.

Drop reasons (row goes to quarantine):
    missing_id        empty Uniq Id
    duplicate_id      Uniq Id seen earlier in the file (the first copy is kept)
    invalid_name      empty or placeholder product name ("-", "nan", ...)
    missing_category  no category path

Flags (row is kept, the flag is counted):
    no_image          no usable image URL, so no image embedding
    price_unparsed    Selling Price present but has no amount
    no_price          Selling Price empty
    no_features       nothing left in About Product after removing boilerplate
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from mpr.text import clean, short_name

RAW_COLUMNS = [
    "Uniq Id", "Product Name", "Brand Name", "Asin", "Category", "Upc Ean Code", "List Price",
    "Selling Price", "Quantity", "Model Number", "About Product", "Product Specification",
    "Technical Details", "Shipping Weight", "Product Dimensions", "Image", "Variants", "Sku",
    "Product Url", "Stock", "Product Details", "Dimensions", "Color", "Ingredients",
    "Direction To Use", "Is Amazon Seller", "Size Quantity Variant", "Product Description",
]  # fmt: skip
REQUIRED_COLUMNS = ["Uniq Id", "Product Name", "Category", "Image", "Product Url"]

DROP_REASONS = ("missing_id", "duplicate_id", "invalid_name", "missing_category")
FLAGS = ("no_image", "price_unparsed", "no_price", "no_features")

INVALID_NAMES = {"", "-", "--", "none", "nan", "null", "n/a", "na", "unknown", "[]", "{}"}
GENERIC_FEATURE = re.compile(r"make sure this fits|entering your model number", re.IGNORECASE)
PLACEHOLDER_IMAGE = re.compile(r"transparent-pixel|placeholder|no[-_]image|sprite", re.IGNORECASE)
PRICE = re.compile(r"\$\s*(\d[\d,]*(?:\.\d+)?)")
ASIN_IN_URL = re.compile(r"/dp/([A-Z0-9]{10})")

MAX_FEATURES = 6
MAX_SPECS = 6


class LayoutError(ValueError):
    """The file is not in the expected catalog layout."""


class QualityGateError(ValueError):
    """Too many rows were rejected; the file is probably not what we think it is."""


@dataclass
class PreparedCatalog:
    products: pd.DataFrame
    quarantine: pd.DataFrame
    quality: dict


def read_raw(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    try:
        df = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    except UnicodeDecodeError:
        df = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="latin-1")
    df.columns = [c.strip() for c in df.columns]
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise LayoutError(
            f"{path.name}: missing required columns {missing}; found {list(df.columns)[:12]}"
        )
    for col in RAW_COLUMNS:  # optional columns may be absent in a trimmed export
        if col not in df.columns:
            df[col] = ""
    return df


def split_field(value: object, sep: str = "|") -> list[str]:
    return [p for p in (clean(x) for x in str(value or "").split(sep)) if p]


def parse_price(text: str) -> tuple[float | None, float | None]:
    amounts = [float(m.replace(",", "")) for m in PRICE.findall(text or "")]
    if not amounts:
        return None, None
    return min(amounts), max(amounts)


def usable_images(value: object) -> list[str]:
    urls = []
    for url in split_field(value):
        if PLACEHOLDER_IMAGE.search(url):
            continue
        if url not in urls:
            urls.append(url)
    return urls


def _features(value: object) -> list[str]:
    out = [f for f in split_field(value) if not GENERIC_FEATURE.search(f)]
    return out[:MAX_FEATURES]


def context_text(p: dict) -> str:
    """The block the language model sees for one product."""
    lines = [f"Name: {p['name']}", f"Category: {p['category_path']}"]
    lines.append(f"Price: {p['price_text'] or 'not listed'}")
    if p["model_number"]:
        lines.append(f"Model number: {p['model_number']}")
    if p["features"]:
        lines.append("Features:")
        lines += [f"- {f}" for f in p["features"]]
    if p["specs"]:
        lines.append("Specifications:")
        lines += [f"- {s}" for s in p["specs"]]
    lines.append(f"Product URL: {p['url']}")
    if p["primary_image"]:
        lines.append(f"Image URL: {p['primary_image']}")
    return "\n".join(lines)


def prepare(raw: pd.DataFrame) -> PreparedCatalog:
    products: list[dict] = []
    quarantined: list[dict] = []
    seen: set[str] = set()
    flag_counts: Counter = Counter()

    for line_no, row in enumerate(raw.to_dict(orient="records"), start=1):
        uid = clean(row["Uniq Id"])
        name = clean(row["Product Name"])
        categories = split_field(row["Category"])
        reasons = []
        if not uid:
            reasons.append("missing_id")
        elif uid in seen:
            reasons.append("duplicate_id")
        if name.lower() in INVALID_NAMES:
            reasons.append("invalid_name")
        if not categories:
            reasons.append("missing_category")
        if uid:
            seen.add(uid)
        if reasons:
            quarantined.append(
                {
                    "line": line_no,
                    "uniq_id": uid,
                    "product_name": name,
                    "reasons": ";".join(reasons),
                }
            )
            continue

        price_text = clean(row["Selling Price"])
        pmin, pmax = parse_price(price_text)
        images = usable_images(row["Image"])
        url = clean(row["Product Url"])
        asin_match = ASIN_IN_URL.search(url)
        p = {
            "id": uid,
            "name": name,
            "short_name": short_name(name),
            "category_path": " > ".join(categories),
            "top_category": categories[0],
            "leaf_category": categories[-1],
            "price_text": price_text if pmin is not None else "",
            "price_min": pmin,
            "price_max": pmax,
            "model_number": clean(row["Model Number"]),
            "features": _features(row["About Product"]),
            "specs": split_field(row["Product Specification"])[:MAX_SPECS],
            "image_urls": images,
            "primary_image": images[0] if images else None,
            "url": url,
            "asin": asin_match.group(1) if asin_match else clean(row["Asin"]),
        }
        flags = []
        if not images:
            flags.append("no_image")
        if not price_text:
            flags.append("no_price")
        elif pmin is None:
            flags.append("price_unparsed")
        if not p["features"]:
            flags.append("no_features")
        flag_counts.update(flags)
        p["flags"] = flags
        first_feature = p["features"][0][:200] if p["features"] else ""
        p["retrieval_text"] = ". ".join(
            x for x in (name, f"Category: {p['leaf_category']}", first_feature) if x
        )
        p["keyword_text"] = " ".join([name, p["category_path"], p["model_number"], *p["features"]])
        p["context_text"] = context_text(p)
        products.append(p)

    rows_in = len(raw)
    reason_counts = Counter(r for q in quarantined for r in q["reasons"].split(";"))
    empty_columns = [c for c in raw.columns if (raw[c].str.strip() == "").all()]
    quality = {
        "rows_in": rows_in,
        "kept": len(products),
        "quarantined": len(quarantined),
        "reject_rate": round(len(quarantined) / rows_in, 4) if rows_in else 0.0,
        "drop_reasons": {r: int(reason_counts.get(r, 0)) for r in DROP_REASONS},
        "flags": {f: int(flag_counts.get(f, 0)) for f in FLAGS},
        "empty_columns": empty_columns,
        "leaf_categories": len({p["leaf_category"] for p in products}),
        "top_categories": dict(Counter(p["top_category"] for p in products).most_common(10)),
    }
    assert quality["kept"] + quality["quarantined"] == rows_in
    return PreparedCatalog(
        pd.DataFrame(products),
        pd.DataFrame(quarantined, columns=["line", "uniq_id", "product_name", "reasons"]),
        quality,
    )


def check_gate(quality: dict, max_reject_rate: float) -> None:
    if quality["rows_in"] == 0:
        raise QualityGateError("catalog file has no rows")
    if quality["reject_rate"] > max_reject_rate:
        raise QualityGateError(
            f"{quality['quarantined']:,} of {quality['rows_in']:,} rows rejected "
            f"({quality['reject_rate']:.1%} > {max_reject_rate:.0%}): {quality['drop_reasons']}"
        )
