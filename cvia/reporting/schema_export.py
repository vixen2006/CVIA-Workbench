"""JSON Schema of the assurance report.

``python -m cvia.reporting.schema_export`` writes ``schemas/assurance-report.schema.json`` from
``AssuranceReport.model_json_schema()`` (pydantic, JSON Schema draft 2020-12). ``--check`` exits non-zero when
the committed file differs from the schema generated from the current code, so CI can catch contract drift.
The same schema is shipped in every export bundle.
"""

from __future__ import annotations

import argparse
import json
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any

from cvia.config import REPO_ROOT
from cvia.core.schemas import AssuranceReport

__all__ = ["DEFAULT_SCHEMA_PATH", "main", "report_json_schema", "schema_text"]

DEFAULT_SCHEMA_PATH = REPO_ROOT / "schemas" / "assurance-report.schema.json"
SCHEMA_DIALECT = "https://json-schema.org/draft/2020-12/schema"
SCHEMA_ID = "urn:cvia:schema:assurance-report:v1"


def _build_schema() -> dict[str, Any]:
    schema = AssuranceReport.model_json_schema()
    head = {
        "$schema": SCHEMA_DIALECT,
        "$id": SCHEMA_ID,
        "title": "CVIA assurance report",
        "description": (
            "Signed assurance report produced by the CVIA Workbench (schema_version cvia.assurance-report/v1). "
            "The signature covers canonical_json(normalize_floats(report without 'signature'))."
        ),
    }
    return {**head, **{k: v for k, v in schema.items() if k not in ("title", "description")}}


@lru_cache(maxsize=1)
def schema_text() -> str:
    """The schema as the exact text written to ``schemas/assurance-report.schema.json`` (generated once per
    process: pydantic schema generation is comparatively expensive and the schema is fixed by the code)."""
    return json.dumps(_build_schema(), indent=2, ensure_ascii=False) + "\n"


def report_json_schema() -> dict[str, Any]:
    """JSON Schema (draft 2020-12) for ``report.json`` as produced by the workbench (a fresh copy per call)."""
    return json.loads(schema_text())


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Write (or check) the assurance-report JSON Schema.")
    ap.add_argument("--out", default=str(DEFAULT_SCHEMA_PATH), help="output path")
    ap.add_argument("--check", action="store_true", help="only check that the file is up to date")
    args = ap.parse_args(argv)
    out = Path(args.out)
    text = schema_text()
    if args.check:
        current = out.read_text(encoding="utf-8") if out.is_file() else ""
        if current != text:
            print(f"{out} is out of date; run python -m cvia.reporting.schema_export", file=sys.stderr)
            return 1
        print(f"{out} is up to date")
        return 0
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8", newline="\n")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
