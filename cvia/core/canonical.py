"""Canonical JSON serialisation.

Signed payloads use :func:`canonical_json` — a strict subset of RFC 8785 (JCS):

* object keys sorted by Unicode code point, no insignificant whitespace, UTF-8 output;
* only ``dict``/``list``/``str``/``int``/``bool``/``None`` are allowed — **floats are rejected** because
  float-to-text conversion differs between languages. Callers encode real numbers as fixed-point decimal
  strings with :func:`fixed`.

Because floats are excluded, this output is byte-identical to RFC 8785 for every accepted input, so any
JCS implementation (or ``json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)``)
reproduces the exact signed bytes.

Non-signed result digests use :func:`digest_json`, which first normalises floats to fixed decimals.
"""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any

_MAX_DEPTH = 64
_MAX_SAFE_INT = 2**53 - 1  # JCS / I-JSON interoperable integer range


class CanonicalizationError(ValueError):
    pass


def fixed(x: float, places: int = 6) -> str:
    """Encode a real number as a fixed-point decimal string (e.g. 0.912346 -> "0.912346")."""
    if x is None or not math.isfinite(float(x)):
        raise CanonicalizationError(f"non-finite number cannot be encoded: {x!r}")
    s = f"{float(x):.{places}f}"
    if s.startswith("-") and float(s) == 0.0:
        s = s[1:]
    return s


def _check(obj: Any, depth: int = 0) -> None:
    if depth > _MAX_DEPTH:
        raise CanonicalizationError("structure too deep")
    if obj is None or isinstance(obj, (bool, str)):
        return
    if isinstance(obj, int):
        if abs(obj) > _MAX_SAFE_INT:
            raise CanonicalizationError(f"integer outside interoperable range: {obj}")
        return
    if isinstance(obj, float):
        raise CanonicalizationError("floats are not allowed in canonical payloads; use fixed()")
    if isinstance(obj, (list, tuple)):
        for v in obj:
            _check(v, depth + 1)
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            if not isinstance(k, str):
                raise CanonicalizationError(f"object keys must be strings, got {type(k).__name__}")
            _check(v, depth + 1)
        return
    raise CanonicalizationError(f"unsupported type in canonical payload: {type(obj).__name__}")


def canonical_json(obj: Any) -> bytes:
    """Strict canonical bytes for signing (see module docstring)."""
    _check(obj)
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode(
        "utf-8"
    )


def normalize_floats(obj: Any, places: int = 6) -> Any:
    """Recursively replace floats with fixed-point strings (for reproducible result digests)."""
    if isinstance(obj, bool) or obj is None or isinstance(obj, (str, int)):
        return obj
    if isinstance(obj, float):
        if not math.isfinite(obj):
            return str(obj)
        return fixed(obj, places)
    if isinstance(obj, dict):
        return {str(k): normalize_floats(v, places) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [normalize_floats(v, places) for v in obj]
    # numpy scalars and similar
    if hasattr(obj, "item"):
        return normalize_floats(obj.item(), places)
    return str(obj)


def digest_json(obj: Any, places: int = 6) -> str:
    """SHA-256 (hex) of the canonical form of ``obj`` after float normalisation."""
    return hashlib.sha256(canonical_json(normalize_floats(obj, places))).hexdigest()
