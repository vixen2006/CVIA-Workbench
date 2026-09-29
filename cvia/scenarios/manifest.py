"""Bundled-asset manifest: SHA-256 of every file under assets/, verified at start-up (/api/health)."""

from __future__ import annotations

import json
from pathlib import Path

from cvia.core.canonical import digest_json
from cvia.core.hashing import sha256_file

EXCLUDE = {"MANIFEST.json"}


def compute_manifest(assets: Path) -> dict:
    assets = Path(assets)
    files = {}
    for p in sorted(assets.rglob("*")):
        if p.is_file() and p.name not in EXCLUDE and "__pycache__" not in p.parts:
            files[p.relative_to(assets).as_posix()] = sha256_file(p)
    return {"files": files, "digest": digest_json(files)}


def write_manifest(assets: Path) -> dict:
    m = compute_manifest(assets)
    (Path(assets) / "MANIFEST.json").write_text(json.dumps(m, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return m


def verify_manifest(assets: Path) -> dict:
    """Returns {"ok", "checked", "mismatched": [...], "missing": [...], "digest"}."""
    assets = Path(assets)
    mf = assets / "MANIFEST.json"
    if not mf.is_file():
        return {"ok": False, "checked": 0, "mismatched": [], "missing": [], "error": "MANIFEST.json not found"}
    expected = json.loads(mf.read_text(encoding="utf-8"))["files"]
    mismatched, missing = [], []
    for rel, digest in expected.items():
        p = assets / rel
        if not p.is_file():
            missing.append(rel)
        elif sha256_file(p) != digest:
            mismatched.append(rel)
    return {"ok": not mismatched and not missing, "checked": len(expected), "mismatched": mismatched,
            "missing": missing, "digest": digest_json(expected)}
