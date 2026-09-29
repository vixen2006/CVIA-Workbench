"""Assurance reporting: report builder, signature, self-contained HTML, export bundle and coverage matrix.

* :func:`build_report` — assemble one :class:`~cvia.core.schemas.AssuranceReport` from the run's component
  results (any may be missing -> ``not_assessed`` section with a reason) and optionally sign it.
* :func:`verify_report_signature` — Ed25519 verification over the canonical report body.
* :func:`render_html` — single-file, offline, print-friendly HTML rendering.
* :func:`export_report_bundle` — ZIP with the report, canonical bytes, signature, keys, records, schema and
  standalone verifiers.
* :data:`COVERAGE`, :data:`UNSUPPORTED_CONDITIONS`, :data:`LIMITATIONS` — what the method does and does not cover.

Attributes are resolved lazily so that ``python -m cvia.reporting.schema_export`` and light-weight consumers
(e.g. the coverage matrix in the API) do not import Jinja2 or the exporter.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

_EXPORTS = {
    "build_report": "cvia.reporting.builder",
    "provenance_findings": "cvia.reporting.builder",
    "tamper_selftest_findings": "cvia.reporting.builder",
    "reproduction_commands": "cvia.reporting.builder",
    "audit_log_verification": "cvia.reporting.builder",
    "DISPOSITION_POLICY": "cvia.reporting.builder",
    "verify_report_signature": "cvia.reporting.signing",
    "explain_report_signature": "cvia.reporting.signing",
    "load_report_json": "cvia.reporting.signing",
    "sign_report": "cvia.reporting.signing",
    "report_signing_bytes": "cvia.reporting.signing",
    "report_body_digest": "cvia.reporting.signing",
    "render_html": "cvia.reporting.html",
    "evidence_uris": "cvia.reporting.html",
    "export_report_bundle": "cvia.reporting.export",
    "report_json_schema": "cvia.reporting.schema_export",
    "COVERAGE": "cvia.reporting.coverage",
    "UNSUPPORTED_CONDITIONS": "cvia.reporting.coverage",
    "LIMITATIONS": "cvia.reporting.coverage",
    "coverage_counts": "cvia.reporting.coverage",
}

__all__ = [
    "COVERAGE",
    "DISPOSITION_POLICY",
    "LIMITATIONS",
    "UNSUPPORTED_CONDITIONS",
    "audit_log_verification",
    "build_report",
    "coverage_counts",
    "evidence_uris",
    "explain_report_signature",
    "export_report_bundle",
    "load_report_json",
    "provenance_findings",
    "render_html",
    "report_body_digest",
    "report_json_schema",
    "report_signing_bytes",
    "reproduction_commands",
    "sign_report",
    "tamper_selftest_findings",
    "verify_report_signature",
]


def __getattr__(name: str) -> Any:
    module = _EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module 'cvia.reporting' has no attribute {name!r}")
    value = getattr(import_module(module), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_EXPORTS))
