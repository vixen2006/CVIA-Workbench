"""Cross-cutting guard tests: answer-key isolation, no external resources, no secrets in the repository."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
ANALYSIS_PACKAGES = ["datasets", "detectors", "models", "provenance", "shift"]


def _py_files(pkg: str) -> list[Path]:
    return sorted((ROOT / "cvia" / pkg).rglob("*.py"))


@pytest.mark.parametrize("pkg", ANALYSIS_PACKAGES)
def test_analysis_code_never_reads_answer_keys(pkg):
    """Detectors and assessors must never see scenario ground truth."""
    offenders = []
    for f in _py_files(pkg):
        text = f.read_text(encoding="utf-8")
        if re.search(r"answer_key", text):
            offenders.append(str(f.relative_to(ROOT)))
    assert not offenders, f"analysis code references answer keys: {offenders}"


@pytest.mark.parametrize("pkg", ANALYSIS_PACKAGES)
def test_analysis_code_does_not_import_scenario_generators(pkg):
    """Analysis must not depend on how the fixtures were generated (no trigger/attack knowledge)."""
    offenders = []
    for f in _py_files(pkg):
        text = f.read_text(encoding="utf-8")
        if re.search(r"^\s*(from|import)\s+cvia\.scenarios", text, re.M):
            offenders.append(str(f.relative_to(ROOT)))
    assert not offenders, f"analysis code imports cvia.scenarios: {offenders}"


def test_detectors_do_not_special_case_contributors_or_files():
    ids = ["C-ALPHA", "C-BRAVO", "C-CHARLIE", "C-DELTA", "C-ECHO", "IMG_", "demo-attack", "demo-clean"]
    offenders = []
    for pkg in ANALYSIS_PACKAGES:
        for f in _py_files(pkg):
            text = f.read_text(encoding="utf-8")
            for token in ids:
                if token in text:
                    offenders.append(f"{f.relative_to(ROOT)}: {token}")
    assert not offenders, f"analysis code mentions fixture-specific identifiers: {offenders}"


def test_web_ui_has_no_external_resources():
    web = ROOT / "web"
    if not web.is_dir():
        pytest.skip("web/ not built yet")
    bad = []
    pattern = re.compile(r"""(src|href)\s*=\s*["']\s*(https?:)?//""", re.I)
    css_url = re.compile(r"""url\(\s*["']?\s*(https?:)?//""", re.I)
    imp = re.compile(r"""import\s+[^;]*from\s+["']https?://|@import\s+["']?https?://""", re.I)
    for f in web.rglob("*"):
        if f.suffix.lower() in {".html", ".js", ".css", ".mjs"}:
            text = f.read_text(encoding="utf-8", errors="ignore")
            for rx in (pattern, css_url, imp):
                if rx.search(text):
                    bad.append(str(f.relative_to(ROOT)))
    assert not bad, f"UI references external resources (breaks air-gapped use): {sorted(set(bad))}"


def test_no_private_keys_tracked_by_git():
    try:
        out = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        pytest.skip("git not available")
    if out.returncode != 0:
        pytest.skip("not a git checkout")
    offenders = []
    for rel in out.stdout.splitlines():
        p = ROOT / rel
        if p.suffix.lower() in {".pem", ".key"} or "signing_key" in rel:
            if p.is_file() and "PRIVATE KEY" in p.read_text(encoding="utf-8", errors="ignore"):
                offenders.append(rel)
    assert not offenders, f"private key material tracked by git: {offenders}"
