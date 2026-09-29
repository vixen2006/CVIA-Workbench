"""Report signing and verification.

Signed bytes
    ``canonical_json(normalize_floats(body))`` where ``body`` is the report exactly as it appears in
    ``report.json`` (the pydantic JSON serialisation) with the top-level ``"signature"`` member removed.
    ``normalize_floats`` turns every JSON number with a fractional representation into a 6-decimal fixed-point
    string, so the signed bytes do not depend on any language's float formatting; ``canonical_json`` sorts
    keys, uses ``(",", ":")`` separators and UTF-8. The body is derived from the JSON serialisation (not from
    the in-memory model) so that a verifier holding only ``report.json`` reproduces the same bytes — e.g.
    non-finite floats are serialised as ``null`` by pydantic and are signed as ``null``.

Signature block (``AssuranceReport.signature``, itself outside the signed bytes)
    ``alg`` (Ed25519), ``key_id`` (workbench convention: first 16 hex characters of SHA-256 over the raw 32-byte
    public key, as in :mod:`cvia.provenance.keys`; verification recomputes it from the trusted key, so the label
    cannot be altered unnoticed), ``public_key_pem`` (convenience copy; verification uses a key the verifier
    trusts, and fails if the embedded copy names a different key), ``signed_digest`` (SHA-256 of the signed
    bytes) and ``value``
    (base64 Ed25519 signature over the signed bytes, verifiable with
    ``openssl pkeyutl -verify -pubin -inkey public_key.pem -rawin -in report.canonical.json -sigfile report.sig``).

The signer is duck-typed: any object with ``key_id``, ``public_key_pem`` and ``sign(bytes) -> bytes``
(e.g. :class:`cvia.provenance.keys.SigningKey`).

Verification accepts the report as a model, a parsed mapping, or the raw ``report.json`` text/bytes. Raw text
is parsed strictly: duplicate object keys and the non-standard constants ``NaN``/``Infinity`` are rejected,
because a JSON file with a repeated key can verify under one parser (last value wins) while another parser
shows the reader the other value.

Limit: the signature covers numbers rounded to 6 decimal places, so a change smaller than 5e-7 to a
non-integer value in ``report.json`` does not change the signed bytes.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import json
from collections.abc import Mapping
from typing import Any, Protocol, runtime_checkable

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat, load_pem_public_key

from cvia.core.canonical import canonical_json, normalize_floats
from cvia.core.schemas import AssuranceReport, ReportSignature

__all__ = [
    "ReportSigner",
    "explain_report_signature",
    "key_id_for_raw",
    "load_report_json",
    "raw_public_key",
    "report_body",
    "report_body_digest",
    "report_signing_bytes",
    "report_to_dict",
    "sign_report",
    "verify_report_signature",
]

FLOAT_PLACES = 6

ReportInput = AssuranceReport | Mapping[str, Any] | str | bytes | bytearray


class ReportJSONError(ValueError):
    """``report.json`` text that is not strict JSON (duplicate keys, NaN/Infinity, not an object)."""


def _no_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise ReportJSONError(f"duplicate key {k!r} in report JSON")
        out[k] = v
    return out


def _reject_constant(name: str) -> Any:
    raise ReportJSONError(f"non-standard JSON constant {name} in report JSON")


def load_report_json(data: str | bytes | bytearray) -> dict[str, Any]:
    """Parse ``report.json`` strictly (duplicate keys and NaN/Infinity rejected); raises :class:`ReportJSONError`."""
    text = data.decode("utf-8") if isinstance(data, (bytes, bytearray)) else data
    try:
        obj = json.loads(text, object_pairs_hook=_no_duplicates, parse_constant=_reject_constant)
    except json.JSONDecodeError as e:
        raise ReportJSONError(f"report is not valid JSON: {e}") from e
    if not isinstance(obj, dict):
        raise ReportJSONError("report JSON is not an object")
    return obj


@runtime_checkable
class ReportSigner(Protocol):
    key_id: str
    public_key_pem: str

    def sign(self, data: bytes) -> bytes: ...


def _pem_text(pem: str | bytes) -> str:
    return pem.decode("ascii") if isinstance(pem, (bytes, bytearray)) else str(pem)


def report_to_dict(report: ReportInput) -> dict[str, Any]:
    """The report exactly as serialised to ``report.json`` (JSON types only)."""
    if isinstance(report, AssuranceReport):
        return json.loads(report.model_dump_json())
    if isinstance(report, (str, bytes, bytearray)):
        return load_report_json(report)
    return dict(report)


def report_body(report: ReportInput) -> dict[str, Any]:
    """The signed body: the JSON form of the report without the top-level ``signature`` member."""
    if isinstance(report, AssuranceReport):
        return json.loads(report.model_dump_json(exclude={"signature"}))
    if isinstance(report, (str, bytes, bytearray)):
        report = load_report_json(report)
    return {k: v for k, v in report.items() if k != "signature"}


def report_signing_bytes(report: ReportInput) -> bytes:
    """Exact bytes covered by the report signature (also exported as ``report.canonical.json``)."""
    return canonical_json(normalize_floats(report_body(report), FLOAT_PLACES))


def report_body_digest(report: ReportInput) -> str:
    return hashlib.sha256(report_signing_bytes(report)).hexdigest()


def key_id_for_raw(raw: bytes) -> str:
    """Workbench key id: first 16 hex characters of SHA-256 over the raw Ed25519 public key."""
    return hashlib.sha256(raw).hexdigest()[:16]


def raw_public_key(pem: str | bytes) -> bytes:
    key = load_pem_public_key(_pem_text(pem).encode("ascii"))
    if not isinstance(key, Ed25519PublicKey):
        raise TypeError("public key is not an Ed25519 key")
    return key.public_bytes(Encoding.Raw, PublicFormat.Raw)


def sign_report(report: AssuranceReport, signer: ReportSigner) -> AssuranceReport:
    """Return a copy of ``report`` carrying an Ed25519 signature over its canonical body.

    The fresh signature is checked against ``signer.public_key_pem`` (and ``signer.key_id`` against the key id
    of that public key) before returning, so a signer whose private key, advertised public key or key id
    disagree fails loudly instead of producing an unverifiable report. The signed bytes are computed from the
    JSON serialisation without the signature block, which is exactly what a verifier recomputes from
    ``report.json``, so the check does not need to canonicalise the report a second time.
    """
    unsigned = report.model_copy(update={"signature": None})
    body = report_signing_bytes(unsigned)
    raw_sig = bytes(signer.sign(body))
    pem = _pem_text(signer.public_key_pem)
    try:
        trusted_raw = raw_public_key(pem)
    except (ValueError, TypeError) as e:
        raise ValueError(f"report signature self-check failed: signer public key unusable: {e}") from e
    if str(signer.key_id) != key_id_for_raw(trusted_raw):
        raise ValueError(
            "report signature self-check failed: signer key_id is not the key id of its public key "
            "(first 16 hex characters of SHA-256 over the raw Ed25519 key)"
        )
    try:
        Ed25519PublicKey.from_public_bytes(trusted_raw).verify(raw_sig, body)
    except InvalidSignature as e:
        raise ValueError(
            "report signature self-check failed: the signature does not verify with the signer's public key"
        ) from e
    return unsigned.model_copy(
        update={
            "signature": ReportSignature(
                alg="Ed25519",
                key_id=str(signer.key_id),
                public_key_pem=pem,
                signed_digest=hashlib.sha256(body).hexdigest(),
                value=base64.b64encode(raw_sig).decode("ascii"),
            )
        }
    )


def explain_report_signature(report: ReportInput, public_key_pem: str | bytes) -> tuple[bool, str]:
    """Verify the report signature with a trusted public key; returns ``(valid, reason)``.

    ``report`` may be the model, a parsed mapping or the raw ``report.json`` text/bytes (parsed strictly, see
    the module docstring). Checks, in order: a signature block is present and uses Ed25519; ``signed_digest``
    equals the SHA-256 of the recomputed canonical body; the embedded public key (if any) is the trusted key;
    ``key_id`` is the key id of the trusted key; the Ed25519 signature verifies over the canonical body with the
    trusted key.
    """
    try:
        try:
            d = report_to_dict(report)
        except ReportJSONError as e:
            return False, str(e)
        sig = d.get("signature")
        if not isinstance(sig, Mapping):
            return False, "report is not signed (no signature block)"
        if sig.get("alg") != "Ed25519":
            return False, f"unsupported signature algorithm {sig.get('alg')!r}"
        body = report_signing_bytes(d)
        digest = hashlib.sha256(body).hexdigest()
        if sig.get("signed_digest") != digest:
            return False, "report body does not match signed_digest (report content was altered)"
        try:
            trusted_raw = raw_public_key(public_key_pem)
        except (ValueError, TypeError) as e:
            return False, f"trusted public key unusable: {e}"
        embedded = sig.get("public_key_pem")
        if embedded:
            try:
                if raw_public_key(embedded) != trusted_raw:
                    return False, "embedded public key differs from the trusted public key"
            except (ValueError, TypeError):
                return False, "embedded public key is malformed"
        if sig.get("key_id") != key_id_for_raw(trusted_raw):
            return False, "key_id does not identify the trusted public key"
        try:
            raw_sig = base64.b64decode(str(sig.get("value", "")), validate=True)
        except (binascii.Error, ValueError):
            return False, "signature value is not valid base64"
        if len(raw_sig) != 64:
            return False, "signature value has the wrong length for Ed25519"
        try:
            Ed25519PublicKey.from_public_bytes(trusted_raw).verify(raw_sig, body)
        except InvalidSignature:
            return False, "Ed25519 signature does not verify with the trusted public key"
        return True, "signature valid"
    except Exception as e:  # noqa: BLE001 - malformed input of any kind is a failed verification, never a crash
        return False, f"report could not be verified: {type(e).__name__}: {e}"


def verify_report_signature(report: ReportInput, public_key_pem: str | bytes) -> bool:
    """True iff the report carries a valid Ed25519 signature by ``public_key_pem`` over its canonical body."""
    return explain_report_signature(report, public_key_pem)[0]
