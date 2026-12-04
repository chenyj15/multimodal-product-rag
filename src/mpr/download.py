"""Download the PromptCloud Amazon Product Dataset 2020 from Kaggle.

Needs a Kaggle API token: ~/.kaggle/kaggle.json, or KAGGLE_USERNAME and KAGGLE_KEY.
Without one, download the zip from the dataset page by hand and put the CSV in data/raw/;
`find_catalog` picks up any CSV there that has the expected columns.
"""

from __future__ import annotations

import csv
import io
import json
import os
import zipfile
from pathlib import Path

import requests

from mpr.catalog import REQUIRED_COLUMNS

DATASET = "promptcloud/amazon-product-dataset-2020"
PAGE = f"https://www.kaggle.com/datasets/{DATASET}"
API = f"https://www.kaggle.com/api/v1/datasets/download/{DATASET}"


class DownloadError(RuntimeError):
    pass


def _has_layout(path: Path) -> bool:
    try:
        with path.open(newline="", encoding="utf-8-sig", errors="replace") as f:
            header = [c.strip() for c in next(csv.reader(f))]
    except (StopIteration, OSError):
        return False
    return all(c in header for c in REQUIRED_COLUMNS)


def find_catalog(raw_dir: Path) -> Path | None:
    for path in sorted(Path(raw_dir).glob("*.csv")):
        if _has_layout(path):
            return path
    return None


def _credentials() -> tuple[str, str] | None:
    user, key = os.getenv("KAGGLE_USERNAME"), os.getenv("KAGGLE_KEY")
    if user and key:
        return user, key
    token = Path(os.getenv("KAGGLE_CONFIG_DIR", Path.home() / ".kaggle")) / "kaggle.json"
    if token.exists():
        data = json.loads(token.read_text())
        return data["username"], data["key"]
    return None


def download(raw_dir: str | Path) -> Path:
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    existing = find_catalog(raw_dir)
    if existing:
        print(f"skipped download: {existing} already has the catalog layout")
        return existing
    creds = _credentials()
    if creds is None:
        raise DownloadError(
            "no Kaggle API token. Either put kaggle.json in ~/.kaggle/ (Kaggle -> Settings -> "
            f"API -> Create New Token), or download the zip from {PAGE} and put the CSV in "
            f"{raw_dir}/."
        )
    resp = requests.get(API, auth=creds, timeout=300)
    if resp.status_code != 200:
        raise DownloadError(f"Kaggle returned HTTP {resp.status_code} for {API}")
    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
        for name in zf.namelist():
            if name.lower().endswith(".csv"):
                target = raw_dir / Path(name).name
                target.write_bytes(zf.read(name))
                print(f"wrote {target} ({target.stat().st_size / 1e6:.1f} MB)")
    found = find_catalog(raw_dir)
    if not found:
        raise DownloadError(f"the download contained no CSV with columns {REQUIRED_COLUMNS}")
    return found
