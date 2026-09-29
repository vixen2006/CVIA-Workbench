"""Shared pytest fixtures.

Every test runs with an isolated data directory (no signing keys or artifacts leak between tests or into the
repository). Small scenarios are generated on the fly from the same generators used for the bundled assets.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

ASSETS = ROOT / "assets"


@pytest.fixture(autouse=True)
def _isolated_settings(tmp_path, monkeypatch):
    """Point CVIA at a fresh temporary data dir for every test."""
    monkeypatch.setenv("CVIA_DATA_DIR", str(tmp_path / "cvia-data"))
    monkeypatch.setenv("CVIA_MODE", os.environ.get("CVIA_TEST_MODE", "local"))
    monkeypatch.delenv("CVIA_SIGNING_KEY", raising=False)
    from cvia.config import reset_settings_cache

    reset_settings_cache()
    from cvia.core import artifacts

    artifacts.set_artifact_store(artifacts.ArtifactStore(tmp_path / "cvia-data" / "artifacts"))
    yield
    reset_settings_cache()


@pytest.fixture(scope="session")
def assets_dir() -> Path:
    return ASSETS


@pytest.fixture(scope="session")
def small_scenarios(tmp_path_factory):
    """Small clean + attacked collections (24 images per contributor) with answer keys kept separately."""
    from cvia.scenarios.build import build_scenario

    base = tmp_path_factory.mktemp("scen")
    out = {}
    for variant in ("clean", "attack"):
        out[variant] = base / variant
        out[f"{variant}_key"] = build_scenario(1234, variant, base / variant, base / "keys" / f"{variant}.json",
                                               name=f"small-{variant}", n_per_contributor=24)
    return out


@pytest.fixture(scope="session")
def demo_clean_dir() -> Path:
    return ASSETS / "scenarios" / "demo-clean"


@pytest.fixture(scope="session")
def demo_attack_dir() -> Path:
    return ASSETS / "scenarios" / "demo-attack"
