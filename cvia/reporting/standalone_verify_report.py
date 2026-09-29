#!/usr/bin/env python3
"""Standalone verifier for a CVIA assurance report (exported in the bundle as ``verify_report.py``).

Needs only the Python standard library. If the ``cryptography`` package is installed it is used for the
Ed25519 check; otherwise a small pure-Python RFC 8032 verifier is used (slow but exact; verification only,
no secret material is handled).

What is checked
  0. ``report.json`` must be strict JSON: a repeated object key or a ``NaN``/``Infinity`` constant is
     rejected, because a file with a repeated key can verify here (last value wins) while another JSON reader
     shows the other value.
  1. ``report.json`` is re-canonicalised exactly as the workbench does: the top-level ``signature`` member is
     removed, every non-integer number becomes a 6-decimal fixed-point string, then JSON with sorted keys,
     ``(",", ":")`` separators, UTF-8. Its SHA-256 must equal ``signature.signed_digest``.
  2. If present, ``report.canonical.json`` must be byte-identical to those bytes and ``report.sig`` identical
     to the base64-decoded ``signature.value``.
  3. The Ed25519 signature must verify with the public key you trust (``--pubkey``). If the report embeds a
     different public key, or a ``key_id`` other than the trusted key's id (first 16 hex characters of SHA-256
     over the raw public key), verification fails. Obtain the trusted key out of band: a key shipped in the
     same bundle proves integrity, not origin.
  4. If ``SHA256SUMS`` is present, every listed file must match its digest.

Usage
  python verify_report.py [report.json] [--pubkey public_key.pem]
Exit status 0 when every performed check passes, 1 otherwise, 2 on usage errors.
"""

from __future__ import annotations

import argparse
import base64
import binascii
import hashlib
import json
import math
import sys
from pathlib import Path

FLOAT_PLACES = 6

# ------------------------------------------------------------------------------------------ canonical form


def _fixed(x: float) -> str:
    s = f"{x:.{FLOAT_PLACES}f}"
    if s.startswith("-") and float(s) == 0.0:
        s = s[1:]
    return s


def normalize_floats(obj):
    """Same rules as ``cvia.core.canonical.normalize_floats`` for JSON-loaded data."""
    if isinstance(obj, bool) or obj is None or isinstance(obj, (str, int)):
        return obj
    if isinstance(obj, float):
        return str(obj) if not math.isfinite(obj) else _fixed(obj)
    if isinstance(obj, dict):
        return {str(k): normalize_floats(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [normalize_floats(v) for v in obj]
    return str(obj)


def _no_duplicates(pairs):
    out = {}
    for k, v in pairs:
        if k in out:
            raise ValueError(f"duplicate key {k!r}")
        out[k] = v
    return out


def _reject_constant(name):
    raise ValueError(f"non-standard JSON constant {name}")


def load_strict_json(text: str):
    """``json.loads`` that rejects repeated object keys and NaN/Infinity constants."""
    return json.loads(text, object_pairs_hook=_no_duplicates, parse_constant=_reject_constant)


def canonical_bytes(report: dict) -> bytes:
    body = {k: v for k, v in report.items() if k != "signature"}
    return json.dumps(
        normalize_floats(body), sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode("utf-8")


# ------------------------------------------------------------------------------------------ Ed25519

_ED25519_SPKI_PREFIX = bytes.fromhex("302a300506032b6570032100")


def raw_public_key_from_pem(pem: str) -> bytes:
    """Extract the 32-byte Ed25519 key from a SubjectPublicKeyInfo PEM without third-party packages."""
    lines = [ln.strip() for ln in pem.strip().splitlines()]
    if not lines or lines[0] != "-----BEGIN PUBLIC KEY-----" or lines[-1] != "-----END PUBLIC KEY-----":
        raise ValueError("not a PEM public key (expected BEGIN/END PUBLIC KEY)")
    der = base64.b64decode("".join(lines[1:-1]), validate=True)
    if len(der) != 44 or not der.startswith(_ED25519_SPKI_PREFIX):
        raise ValueError("public key is not an Ed25519 SubjectPublicKeyInfo")
    return der[len(_ED25519_SPKI_PREFIX) :]


_P = 2**255 - 19
_L = 2**252 + 27742317777372353535851937790883648493
_D = (-121665 * pow(121666, _P - 2, _P)) % _P
_SQRT_M1 = pow(2, (_P - 1) // 4, _P)


def _recover_x(y: int, sign: int) -> int | None:
    if y >= _P:
        return None
    x2 = (y * y - 1) * pow(_D * y * y + 1, _P - 2, _P) % _P
    if x2 == 0:
        return None if sign else 0
    x = pow(x2, (_P + 3) // 8, _P)
    if (x * x - x2) % _P != 0:
        x = x * _SQRT_M1 % _P
    if (x * x - x2) % _P != 0:
        return None
    if (x & 1) != sign:
        x = _P - x
    return x


def _decode_point(s: bytes):
    if len(s) != 32:
        return None
    y = int.from_bytes(s, "little")
    sign = y >> 255
    y &= (1 << 255) - 1
    x = _recover_x(y, sign)
    if x is None:
        return None
    return (x, y, 1, x * y % _P)


def _add(p, q):
    x1, y1, z1, t1 = p
    x2, y2, z2, t2 = q
    a = (y1 - x1) * (y2 - x2) % _P
    b = (y1 + x1) * (y2 + x2) % _P
    c = t1 * 2 * _D * t2 % _P
    d = z1 * 2 * z2 % _P
    e, f, g, h = b - a, d - c, d + c, b + a
    return (e * f % _P, g * h % _P, f * g % _P, e * h % _P)


def _mul(s: int, p):
    q = (0, 1, 1, 0)
    while s > 0:
        if s & 1:
            q = _add(q, p)
        p = _add(p, p)
        s >>= 1
    return q


def _equal(p, q) -> bool:
    x1, y1, z1, _ = p
    x2, y2, z2, _ = q
    return (x1 * z2 - x2 * z1) % _P == 0 and (y1 * z2 - y2 * z1) % _P == 0


_GY = 4 * pow(5, _P - 2, _P) % _P
_GX = _recover_x(_GY, 0)
_G = (_GX, _GY, 1, _GX * _GY % _P)


def ed25519_verify_pure(public_key: bytes, signature: bytes, message: bytes) -> bool:
    """RFC 8032 Ed25519 verification in pure Python (cofactorless equation)."""
    if len(public_key) != 32 or len(signature) != 64:
        return False
    a = _decode_point(public_key)
    r = _decode_point(signature[:32])
    if a is None or r is None:
        return False
    s = int.from_bytes(signature[32:], "little")
    if s >= _L:
        return False
    h = int.from_bytes(hashlib.sha512(signature[:32] + public_key + message).digest(), "little") % _L
    return _equal(_mul(s, _G), _add(r, _mul(h, a)))


def ed25519_verify(
    public_key: bytes, signature: bytes, message: bytes, force_pure: bool = False
) -> tuple[bool, str]:
    if not force_pure:
        try:
            from cryptography.exceptions import InvalidSignature
            from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
        except ImportError:
            pass
        else:
            try:
                Ed25519PublicKey.from_public_bytes(public_key).verify(signature, message)
                return True, "cryptography"
            except (InvalidSignature, ValueError):
                return False, "cryptography"
    return ed25519_verify_pure(public_key, signature, message), "pure-python"


# ------------------------------------------------------------------------------------------ verification


def verify(report_path: Path, public_key_path: Path, force_pure: bool = False) -> tuple[bool, list[str]]:
    lines: list[str] = []
    ok = True

    def check(cond: bool, msg: str) -> None:
        nonlocal ok
        ok = ok and cond
        lines.append(("PASS  " if cond else "FAIL  ") + msg)

    try:
        report = load_strict_json(report_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        return False, [f"FAIL  cannot read {report_path} as strict JSON: {e}"]
    if not isinstance(report, dict):
        return False, ["FAIL  report.json is not a JSON object"]
    lines.append(f"INFO  report {report.get('report_id')} generated {report.get('generated_at')}")
    lines.append(f"INFO  overall disposition: {report.get('overall_disposition')} - {report.get('headline')}")
    sig = report.get("signature")
    if not isinstance(sig, dict):
        return False, lines + ["FAIL  report is not signed (no signature block)"]
    check(sig.get("alg") == "Ed25519", f"signature algorithm is Ed25519 (found {sig.get('alg')!r})")

    body = canonical_bytes(report)
    digest = hashlib.sha256(body).hexdigest()
    check(digest == sig.get("signed_digest"), f"canonical body SHA-256 {digest} matches signed_digest")

    canon = report_path.with_name("report.canonical.json")
    if canon.is_file():
        check(canon.read_bytes() == body, f"{canon.name} is byte-identical to the recomputed canonical body")
    try:
        raw_sig = base64.b64decode(str(sig.get("value", "")), validate=True)
    except (binascii.Error, ValueError):
        raw_sig = b""
    check(len(raw_sig) == 64, "signature value is a 64-byte base64 Ed25519 signature")
    sig_file = report_path.with_name("report.sig")
    if sig_file.is_file():
        check(sig_file.read_bytes() == raw_sig, f"{sig_file.name} equals the signature in report.json")

    try:
        trusted = raw_public_key_from_pem(public_key_path.read_text(encoding="ascii"))
    except (OSError, ValueError) as e:
        return False, lines + [f"FAIL  trusted public key {public_key_path}: {e}"]
    embedded = sig.get("public_key_pem")
    if embedded:
        try:
            same = raw_public_key_from_pem(embedded) == trusted
        except ValueError:
            same = False
        check(same, "public key embedded in the report is the trusted public key")
    kid = hashlib.sha256(trusted).hexdigest()[:16]
    check(sig.get("key_id") == kid, f"key_id {sig.get('key_id')!r} identifies the trusted public key ({kid})")
    valid, impl = (
        ed25519_verify(trusted, raw_sig, body, force_pure=force_pure) if len(raw_sig) == 64 else (False, "-")
    )
    check(valid, f"Ed25519 signature verifies with {public_key_path.name} ({impl})")

    sums = report_path.with_name("SHA256SUMS")
    if sums.is_file():
        bad = []
        n = 0
        for ln in sums.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            want, _, name = ln.partition("  ")
            name = name.strip()
            n += 1
            target = (report_path.parent / name).resolve()
            inside = report_path.parent.resolve() in target.parents
            if (
                not inside
                or not target.is_file()
                or hashlib.sha256(target.read_bytes()).hexdigest() != want.strip()
            ):
                bad.append(name)
        check(
            not bad,
            f"SHA256SUMS: {n - len(bad)}/{n} files match" + (f" (mismatch: {', '.join(bad)})" if bad else ""),
        )
    return ok, lines


def main(argv: list[str] | None = None) -> int:
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description="Verify the Ed25519 signature of a CVIA assurance report.")
    ap.add_argument("report", nargs="?", default=str(here / "report.json"), help="path to report.json")
    ap.add_argument(
        "--pubkey",
        "--public-key",
        dest="pubkey",
        default=None,
        help="trusted Ed25519 public key (PEM); default public_key.pem next to the report",
    )
    ap.add_argument("--pure-python", action="store_true", help="force the pure-Python Ed25519 verifier")
    args = ap.parse_args(argv)
    report_path = Path(args.report)
    pub = Path(args.pubkey) if args.pubkey else report_path.with_name("public_key.pem")
    if not report_path.is_file():
        print(f"report not found: {report_path}", file=sys.stderr)
        return 2
    ok, lines = verify(report_path, pub, force_pure=args.pure_python)
    for ln in lines:
        print(ln)
    print("RESULT: REPORT SIGNATURE VALID" if ok else "RESULT: VERIFICATION FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
