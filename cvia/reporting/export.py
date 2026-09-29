"""Export bundle: everything needed to read and independently verify an assurance report offline.

:func:`export_report_bundle` returns ZIP bytes containing

==============================  ===================================================================================
``report.json``                 the full report (pretty-printed; signature included)
``report.canonical.json``       the exact bytes covered by the signature (report without ``signature``, canonical)
``report.sig``                  the raw 64-byte Ed25519 signature (omitted for an unsigned report)
``report.html``                 the self-contained HTML rendering
``public_key.pem``              the signer's Ed25519 public key (compare with a key obtained out of band)
``audit_log.jsonl``             the workbench audit log embedded in the report, one entry per line
``inference_records.jsonl``     the signed inference envelopes, one per line
``records/NNNNNN.payload.json`` canonical payload of each record + ``.sig`` raw signature, for OpenSSL checks
``approved_models.json``        approved-model registry used for the ``model_approved`` check
``checkpoint.json``             signed log checkpoint (omitted when none was supplied)
``assurance-report.schema.json`` JSON Schema of the report
``verify_report.py``            stdlib(+cryptography) verifier for the report signature
``verify_records.py``           the provenance module's standalone record verifier, when available
``VERIFY.md``                   step-by-step verification instructions for this bundle
``SHA256SUMS``                  SHA-256 of every other file in the bundle
==============================  ===================================================================================

The archive is deterministic (sorted members, fixed timestamps), so the same report exports to the same bytes.
Per-record OpenSSL files are written for at most :data:`MAX_OPENSSL_RECORDS` records to bound the archive;
``inference_records.jsonl`` always carries every record. JSONL lines are split on ``\\n`` only by the bundled
verifiers; lines are written as canonical JSON (UTF-8) and fall back to ASCII escapes for text that cannot be
encoded as UTF-8 (e.g. an unpaired surrogate in a tampered copy), so every record survives the export.

For a signed report the exporter checks that ``public_key_pem`` verifies the report signature over the exact
bytes it writes to ``report.canonical.json`` and refuses to build a self-inconsistent bundle otherwise.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import importlib.util
import io
import json
import zipfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
from pydantic import BaseModel

from cvia.core.canonical import CanonicalizationError, canonical_json
from cvia.core.schemas import AssuranceReport
from cvia.reporting.schema_export import schema_text
from cvia.reporting.signing import key_id_for_raw, raw_public_key, report_signing_bytes

__all__ = ["BUNDLE_FILES", "MAX_OPENSSL_RECORDS", "export_report_bundle"]

MAX_OPENSSL_RECORDS = 1000
_FIXED_TIME = (1980, 1, 1, 0, 0, 0)
BUNDLE_FILES = (
    "report.json",
    "report.canonical.json",
    "report.sig",
    "report.html",
    "public_key.pem",
    "audit_log.jsonl",
    "inference_records.jsonl",
    "approved_models.json",
    "checkpoint.json",
    "assurance-report.schema.json",
    "verify_report.py",
    "verify_records.py",
    "VERIFY.md",
    "SHA256SUMS",
)


def _jsonable(obj: Any) -> Any:
    """``json.dumps`` default: pydantic models by their JSON form, anything else as text."""
    if isinstance(obj, BaseModel):
        return obj.model_dump(mode="json")
    return str(obj)


def _json_line(item: Mapping[str, Any] | BaseModel) -> bytes:
    obj = item.model_dump(mode="json") if isinstance(item, BaseModel) else dict(item)
    try:
        return json.dumps(
            obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=_jsonable
        ).encode("utf-8")
    except UnicodeEncodeError:
        return json.dumps(
            obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, default=_jsonable
        ).encode("ascii")


def _jsonl(items: Sequence[Mapping[str, Any] | BaseModel]) -> bytes:
    return b"".join(_json_line(i) + b"\n" for i in items)


def _pretty(obj: Any) -> bytes:
    try:
        text = json.dumps(obj, indent=2, ensure_ascii=False, sort_keys=False, default=_jsonable) + "\n"
        return text.encode("utf-8")
    except UnicodeEncodeError:
        return (json.dumps(obj, indent=2, ensure_ascii=True, default=_jsonable) + "\n").encode("ascii")


def _check_signature(report: AssuranceReport, canonical: bytes, pem: str) -> bytes:
    """Raw signature bytes, after checking that ``pem`` verifies the report over ``canonical``."""
    sig = report.signature
    if sig is None:
        raise ValueError("report is not signed")
    try:
        raw_sig = base64.b64decode(sig.value, validate=True)
    except (binascii.Error, ValueError) as e:
        raise ValueError(f"report signature value is not valid base64: {e}") from e
    if hashlib.sha256(canonical).hexdigest() != sig.signed_digest:
        raise ValueError("report body does not match its signed_digest; the report was changed after signing")
    raw_key = raw_public_key(pem)
    if key_id_for_raw(raw_key) != sig.key_id:
        raise ValueError(
            f"public_key_pem (key id {key_id_for_raw(raw_key)}) is not the key that signed the report "
            f"(key id {sig.key_id}); the bundle would not verify"
        )
    try:
        Ed25519PublicKey.from_public_bytes(raw_key).verify(raw_sig, canonical)
    except InvalidSignature as e:
        raise ValueError(
            "the report signature does not verify with public_key_pem; the bundle would not verify"
        ) from e
    return raw_sig


def _module_source(module: str) -> bytes | None:
    """Source bytes of an optional module, located without importing it."""
    try:
        spec = importlib.util.find_spec(module)
    except (ImportError, ValueError):
        return None
    if spec is None or not spec.origin or not spec.origin.endswith(".py"):
        return None
    p = Path(spec.origin)
    return p.read_bytes() if p.is_file() else None


def _record_files(envelopes: Sequence[Mapping[str, Any]]) -> tuple[dict[str, bytes], int]:
    files: dict[str, bytes] = {}
    written = 0
    for i, env in enumerate(envelopes[:MAX_OPENSSL_RECORDS]):
        if not isinstance(env, Mapping):
            continue
        payload = env.get("payload")
        sig = env.get("signature")
        if not isinstance(payload, Mapping) or not isinstance(sig, str):
            continue
        try:
            body = canonical_json(payload)
            raw = base64.b64decode(sig, validate=True)
        except (CanonicalizationError, ValueError):
            continue
        seq = payload.get("sequence")
        stem = f"{int(seq):06d}" if isinstance(seq, int) and seq >= 0 else f"index-{i:06d}"
        if f"records/{stem}.payload.json" in files:
            stem = f"{stem}-dup{i}"
        files[f"records/{stem}.payload.json"] = body
        files[f"records/{stem}.sig"] = raw
        written += 1
    return files, written


def _verify_md(
    report: AssuranceReport,
    has_sig: bool,
    has_ckpt: bool,
    has_records_verifier: bool,
    n_records: int,
    n_openssl: int,
    key_fingerprint: str,
) -> str:
    sig = report.signature
    out = [
        f"# Verifying CVIA assurance report `{report.report_id}`",
        "",
        (
            f"* Generated: {report.generated_at} by {report.tool.get('name', '')} {report.tool.get('version', '')} "
            f"({report.tool.get('mode', '')} mode)"
        ),
        f"* Overall disposition: **{report.overall_disposition}** - {report.headline}",
    ]
    if sig is not None:
        out += [
            f"* Signature: {sig.alg}, key id `{sig.key_id}`",
            f"* Signed digest (SHA-256 of `report.canonical.json`): `{sig.signed_digest}`",
        ]
    else:
        out += ["* **This report is unsigned.** Its integrity cannot be verified; request a signed report."]
    out += [
        "",
        "## 0. Establish trust in the public key",
        "",
        (
            "`public_key.pem` travels with this bundle, so on its own it proves only that the files are mutually "
            "consistent. Compare its fingerprint with the workbench key fingerprint obtained through a separate "
            "trusted channel before relying on any result."
        ),
        "",
        f"* Key fingerprint (SHA-256 of the raw 32-byte Ed25519 public key): `{key_fingerprint}`",
        f"* Key id (first 16 hex characters of the fingerprint): `{key_fingerprint[:16]}`",
        "",
        "Recompute it (the raw key is the last 32 bytes of the DER-encoded public key):",
        "",
        "```",
        "openssl pkey -pubin -in public_key.pem -outform DER | tail -c 32 | sha256sum",
        "```",
        "",
    ]
    if has_sig:
        out += [
            "## 1. Verify the report signature",
            "",
            (
                "Python (standard library; uses `cryptography` when installed, otherwise a built-in pure-Python "
                "Ed25519 verifier):"
            ),
            "",
            "```",
            "python verify_report.py report.json --pubkey public_key.pem",
            "```",
            "",
            "OpenSSL 3.x (the signature covers exactly the bytes of `report.canonical.json`):",
            "",
            "```",
            "openssl pkeyutl -verify -pubin -inkey public_key.pem -rawin -in report.canonical.json -sigfile report.sig",
            "sha256sum report.canonical.json   # must equal the signed digest above",
            "```",
            "",
            (
                "`report.canonical.json` is `report.json` without its `signature` member, with every non-integer "
                "number written as a 6-decimal fixed-point string, keys sorted, separators `,` `:` and UTF-8. "
                "`verify_report.py` recomputes it from `report.json` and checks it is byte-identical, so a change to "
                "`report.json` cannot hide behind an untouched canonical file. It also checks that the signature's "
                "`key_id` is the id of the trusted key (first 16 hex characters of SHA-256 over the raw public key)."
            ),
            "",
        ]
    out += ["## 2. Verify the signed inference records", ""]
    if n_records == 0:
        out += ["This bundle contains no inference records.", ""]
    else:
        if has_records_verifier:
            out += [
                "`verify_records.py` is the workbench's standalone record verifier (signature, record hash, output "
                "and config digests, hash chain, sequence, replay, model approval"
                + (", checkpoint" if has_ckpt else "")
                + "); it needs only the Python standard library:",
                "",
                "```",
                "python verify_records.py inference_records.jsonl --pubkey public_key.pem "
                "--approved approved_models.json" + (" --checkpoint checkpoint.json" if has_ckpt else ""),
                "```",
                "",
                "With the workbench installed the same check is `python -m cvia verify inference_records.jsonl "
                "--pubkey public_key.pem --approved approved_models.json"
                + (" --checkpoint checkpoint.json" if has_ckpt else "")
                + "`.",
                "",
            ]
        if n_openssl:
            out += [
                (
                    f"Each record's signature can also be checked with OpenSSL alone ({n_openssl} of {n_records} "
                    "records exported under `records/`): the `.payload.json` file is the canonical signed payload and "
                    "its SHA-256 must equal the record's `record_hash`."
                ),
                "",
                "```",
                "for p in records/*.payload.json; do",
                '  s="${p%.payload.json}.sig"',
                '  openssl pkeyutl -verify -pubin -inkey public_key.pem -rawin -in "$p" -sigfile "$s" || echo "FAIL $p"',
                "done",
                "```",
                "",
                (
                    "OpenSSL checks signatures only; chain links, sequence, replay and model approval need "
                    "`verify_records.py` or the workbench."
                ),
                "",
            ]
        if not has_ckpt:
            out += [
                (
                    "No signed checkpoint was supplied: removal of the newest records (tail truncation) cannot be "
                    "detected from this bundle."
                ),
                "",
            ]
    out += [
        "## 3. Check file integrity",
        "",
        "```",
        "sha256sum -c SHA256SUMS",
        "```",
        "",
        "## 4. Read the report",
        "",
        (
            "Open `report.html` in any browser (it is self-contained and makes no network requests). The HTML is a "
            "rendering of `report.json`; the signature covers the JSON. `assurance-report.schema.json` is the JSON "
            "Schema of `report.json`."
        ),
        "",
        (
            "Findings are evidence-based suspicion, not proof; see the report's coverage matrix, unsupported conditions "
            "and limitations before acting on a disposition."
        ),
        "",
    ]
    return "\n".join(out)


def export_report_bundle(
    report: AssuranceReport,
    html: str,
    inference_envelopes: Sequence[Mapping[str, Any]] | None,
    public_key_pem: str | bytes,
    approved_models: Mapping[str, Any] | Sequence[Any] | None,
    checkpoint: Mapping[str, Any] | None,
) -> bytes:
    """Build the verification bundle for ``report`` (see module docstring) and return the ZIP bytes.

    Raises ``ValueError`` when the report is signed but ``public_key_pem`` does not verify it (the bundle would
    contradict itself), or when ``public_key_pem`` is not an Ed25519 public key.
    """
    envelopes = list(inference_envelopes or [])
    pem = (
        public_key_pem.decode("ascii")
        if isinstance(public_key_pem, (bytes, bytearray))
        else str(public_key_pem)
    )
    key_fingerprint = hashlib.sha256(raw_public_key(pem)).hexdigest()
    files: dict[str, bytes] = {}
    files["report.json"] = (report.model_dump_json(indent=2) + "\n").encode("utf-8")
    files["report.canonical.json"] = report_signing_bytes(report)
    has_sig = report.signature is not None
    if has_sig:
        files["report.sig"] = _check_signature(report, files["report.canonical.json"], pem)
    files["report.html"] = html.encode("utf-8")
    files["public_key.pem"] = (pem.strip() + "\n").encode("ascii")
    files["audit_log.jsonl"] = _jsonl(report.audit_log)
    files["inference_records.jsonl"] = _jsonl(envelopes)
    files["approved_models.json"] = _pretty(approved_models if approved_models is not None else {})
    if checkpoint is not None:
        files["checkpoint.json"] = _pretty(dict(checkpoint))
    files["assurance-report.schema.json"] = schema_text().encode("utf-8")
    verifier = _module_source("cvia.reporting.standalone_verify_report")
    if verifier is None:
        raise RuntimeError(
            "cvia.reporting.standalone_verify_report source not found; cannot build the bundle"
        )
    files["verify_report.py"] = verifier
    records_verifier = _module_source("cvia.provenance.standalone_verify")
    if records_verifier is not None:
        files["verify_records.py"] = records_verifier
    rec_files, n_openssl = _record_files(envelopes)
    files.update(rec_files)
    files["VERIFY.md"] = _verify_md(
        report,
        has_sig,
        checkpoint is not None,
        records_verifier is not None,
        len(envelopes),
        n_openssl,
        key_fingerprint,
    ).encode("utf-8")
    sums = "".join(f"{hashlib.sha256(files[n]).hexdigest()}  {n}\n" for n in sorted(files))
    files["SHA256SUMS"] = sums.encode("utf-8")

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for name in sorted(files):
            info = zipfile.ZipInfo(name, date_time=_FIXED_TIME)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = (0o755 if name.endswith(".py") else 0o644) << 16
            zf.writestr(info, files[name])
    return buf.getvalue()
