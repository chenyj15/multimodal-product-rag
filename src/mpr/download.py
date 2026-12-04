"""Download the PromptCloud Amazon Product Dataset 2020 from Kaggle.

Credentials, first match wins:
    KAGGLE_API_TOKEN          a new-style API token (starts with KGAT_), or a path to a file
                              holding one; sent as a Bearer token
    ~/.kaggle/access_token    the same token in a file
    KAGGLE_USERNAME/KAGGLE_KEY or ~/.kaggle/kaggle.json   legacy username + key
Without any of them, download the zip from the dataset page by hand and put the CSV in
data/raw/; `find_catalog` picks up any CSV there that has the expected columns.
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


def _config_dir() -> Path:
    return Path(os.getenv("KAGGLE_CONFIG_DIR", Path.home() / ".kaggle"))


def _auth() -> tuple[dict, tuple[str, str] | None, str] | None:
    """(headers, basic auth, which credential) or None if there is no credential."""
    token = os.getenv("KAGGLE_API_TOKEN", "").strip()
    if token and Path(token).expanduser().is_file():
        token = Path(token).expanduser().read_text().strip()
    if not token and (_config_dir() / "access_token").is_file():
        token = (_config_dir() / "access_token").read_text().strip()
    if token:
        return {"Authorization": f"Bearer {token}"}, None, "API token"
    user, key = os.getenv("KAGGLE_USERNAME"), os.getenv("KAGGLE_KEY")
    if user and key:
        return {}, (user, key), "KAGGLE_USERNAME/KAGGLE_KEY"
    legacy = _config_dir() / "kaggle.json"
    if legacy.is_file():
        data = json.loads(legacy.read_text())
        return {}, (data["username"], data["key"]), "kaggle.json"
    return None


def download(raw_dir: str | Path) -> Path:
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    existing = find_catalog(raw_dir)
    if existing:
        print(f"skipped download: {existing} already has the catalog layout")
        return existing
    auth = _auth()
    if auth is None:
        raise DownloadError(
            "no Kaggle credentials. Set KAGGLE_API_TOKEN to your token (Kaggle -> Settings -> "
            "API), or save it in ~/.kaggle/access_token; or download the zip from "
            f"{PAGE} and put the CSV in {raw_dir}/."
        )
    headers, basic, which = auth
    resp = requests.get(API, headers=headers, auth=basic, timeout=300)
    if resp.status_code in (401, 403):
        raise DownloadError(f"Kaggle rejected the {which} (HTTP {resp.status_code})")
    if resp.status_code != 200:
        raise DownloadError(f"Kaggle returned HTTP {resp.status_code} for {API}")
    if not resp.content.startswith(b"PK"):
        raise DownloadError("Kaggle did not return a zip file (check the token)")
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
