"""Shared fixture: the synthetic sample, built once per test session with the hash encoder."""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from pathlib import Path

import pytest

from mpr import index, sample
from mpr.answer import Assistant
from mpr.images import open_rgb
from mpr.llm import RuleBasedClient


@dataclass
class Sample:
    root: Path
    data: Path
    catalog: Path
    artifacts: Path
    cache: Path
    planted: dict

    def index(self) -> index.Index:
        return index.Index(self.artifacts)

    def image(self, ref: str):
        return open_rgb(self.data / ref)

    def copy_artifacts(self, dest: Path) -> Path:
        shutil.copytree(self.artifacts, dest)
        return dest


@pytest.fixture(scope="session")
def built(tmp_path_factory) -> Sample:
    root = tmp_path_factory.mktemp("mpr")
    data = root / "sample"
    planted = sample.generate(data)
    assert json.loads((data / "_planted.json").read_text()) == planted
    artifacts, cache = root / "artifacts", root / "image_cache"
    result = index.build(data / "catalog.csv", artifacts, "hash", cache, holdout_pct=5)
    assert result.status == "built"
    return Sample(root, data, data / "catalog.csv", artifacts, cache, planted)


@pytest.fixture()
def assistant(built) -> Assistant:
    return Assistant(built.index(), RuleBasedClient())
