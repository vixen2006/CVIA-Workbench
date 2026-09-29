"""Helpers for building findings consistently across detectors."""

from __future__ import annotations

import hashlib
import uuid
from datetime import datetime, timezone

from cvia.core.schemas import DISPOSITION_ORDER, SEVERITY_ORDER, Disposition, Severity


def finding_id(detector: str, *subject: object) -> str:
    """Deterministic finding id from detector name + subject (so re-running an audit yields the same ids)."""
    h = hashlib.sha256(("|".join(str(s) for s in subject)).encode("utf-8")).hexdigest()[:12]
    return f"{detector}:{h}"


def default_disposition(severity: str | Severity, confidence: float) -> Disposition:
    """Documented disposition policy (docs/REPORT_SCHEMA.md#disposition-policy).

    * quarantine: severity >= high and confidence >= 0.7, or severity == critical
    * review:     severity >= medium, or severity == high with confidence < 0.7
    * accept:     info / low
    """
    s = SEVERITY_ORDER[str(getattr(severity, "value", severity))]
    if s >= SEVERITY_ORDER["critical"] or (s >= SEVERITY_ORDER["high"] and confidence >= 0.7):
        return Disposition.QUARANTINE
    if s >= SEVERITY_ORDER["medium"]:
        return Disposition.REVIEW
    return Disposition.ACCEPT


def worst_disposition(values: list[str | Disposition]) -> Disposition:
    if not values:
        return Disposition.ACCEPT
    best = max(values, key=lambda v: DISPOSITION_ORDER[str(getattr(v, "value", v))])
    return Disposition(str(getattr(best, "value", best)))


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def new_id(prefix: str) -> str:
    return f"{prefix}-{uuid.uuid4().hex[:12]}"
