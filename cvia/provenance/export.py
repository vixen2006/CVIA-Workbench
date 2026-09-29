"""Offline verification bundle for a signed inference-record log.

:func:`export_bundle` returns the bytes of a ZIP archive that a third party can verify on an air-gapped
machine without the workbench:

* ``records.jsonl``           — the signed envelopes, one per line (canonical JSON)
* ``public_key.pem``          — the Ed25519 verification key (public part only)
* ``approved_models.json``    — approved model digests used for the model-approval check
* ``checkpoint.json``         — signed log head (when supplied), detects deletion of the newest records
* ``verify.py``               — the standalone verifier (stdlib only; uses ``cryptography`` if installed,
                                otherwise an embedded pure-Python RFC 8032 Ed25519 verifier)
* ``VERIFY.md``               — exact commands, key fingerprint, what a valid result does and does not mean
* ``payloads/record-NNNNNN.json`` + ``sigs/record-NNNNNN.sig`` — exact signed bytes and raw 64-byte signature
  of every record, for an independent per-record check with ``openssl pkeyutl -verify -rawin``
* ``checkpoint/payload.json`` + ``checkpoint/checkpoint.sig`` — the same for the checkpoint
* ``SHA256SUMS``              — SHA-256 of every file above (``sha256sum -c SHA256SUMS``)

The archive is deterministic for identical inputs (sorted entries, fixed timestamps). It never contains
private key material: the public key is parsed and re-serialised, private-key PEMs are refused, and the
finished archive is scanned for private-key markers as a last line of defence.

The copies of the public key and approved-model list inside the bundle are conveniences: a verifier who
distrusts the bundle's origin must compare the key fingerprint and the approved list with authoritative
copies obtained separately.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import io
import json
import zipfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from cryptography.hazmat.primitives import serialization

from cvia.core.canonical import CanonicalizationError, canonical_json, normalize_floats
from cvia.provenance.keys import (
    key_id_for_raw_public_key,
    public_key_fingerprint,
    public_key_from_pem,
    raw_public_bytes,
)
from cvia.provenance.records import envelope_line
from cvia.provenance.verify import normalize_approved

STANDALONE_VERIFIER = Path(__file__).with_name("standalone_verify.py")
_ZIP_TIME = (1980, 1, 1, 0, 0, 0)
# PEM armour of any private key ("-----BEGIN PRIVATE KEY-----", "... ENCRYPTED PRIVATE KEY-----", "... OPENSSH
# PRIVATE KEY-----", ...). Matching the armour rather than the bare words keeps an innocent record field (e.g. an
# input source name) from blocking the export.
_FORBIDDEN_MARKERS = (b"PRIVATE KEY-----",)


def standalone_verifier_source() -> bytes:
    """Bytes of the standalone verifier script shipped as ``verify.py``."""
    return STANDALONE_VERIFIER.read_bytes()


def _record_name(payload: Any, index: int, used: set[str]) -> str:
    seq = payload.get("sequence") if isinstance(payload, Mapping) else None
    valid_seq = isinstance(seq, int) and not isinstance(seq, bool) and seq >= 0
    base = f"record-{seq:06d}" if valid_seq else f"line-{index + 1:06d}"
    name = base
    k = 1
    while name in used:
        name = f"{base}-dup{k}"
        k += 1
    used.add(name)
    return name


def _verify_md(n: int, seq_range: str, log_ids: list[str], key_id: str, fingerprint: str, head: str | None,
               has_checkpoint: bool, n_approved: int | None, first_name: str | None, skipped: list[str]) -> str:
    cp_arg = " --checkpoint checkpoint.json" if has_checkpoint else ""
    ap_arg = " --approved approved_models.json" if n_approved is not None else ""
    registry_note = (
        f"authoritative copy of the approved-model list if you doubt this bundle ({n_approved} approved digest(s)"
        if n_approved is not None else
        "authoritative approved-model list (none was supplied at export, so the command below does not check"
    )
    registry_tail = ("are included in `approved_models.json`)." if n_approved is not None else
                     "model approval; add `--approved <your list>` to do so).")
    ex = first_name or "record-000000"
    lines = [
        "# Verifying this CVIA inference-record bundle",
        "",
        "This bundle lets you verify, offline and without the CVIA Workbench, that the inference records in",
        "`records.jsonl` were sealed by the holder of the Ed25519 signing key below and have not been altered,",
        "reordered, duplicated within the log or deleted (deletion of the newest records: only against a signed",
        "checkpoint), and (optionally) that they reference approved model digests.",
        "",
        "## Trust anchors - check these first",
        "",
        f"* Signing key id: `{key_id}`",
        f"* Public key SHA-256 fingerprint (raw 32-byte key): `{fingerprint}`",
        "",
        "Compare the fingerprint with the value published by the signing authority through a separate channel.",
        "A key is not trustworthy merely because it is shipped next to the records. Likewise, use your own",
        registry_note,
        registry_tail,
        "",
        "## Contents",
        "",
        f"* records: {n} (sequence {seq_range}); log id(s): {', '.join(log_ids) or 'n/a'}",
        f"* chain head (SHA-256 of the newest payload): `{head or 'n/a'}`",
        "* signed checkpoint: " + ("included (`checkpoint.json`)" if has_checkpoint else
                                   "not included - deletion of the newest records cannot be detected"),
        "* `payloads/*.json`: exact signed bytes of each payload; `sigs/*.sig`: raw 64-byte Ed25519 signatures",
        "* `SHA256SUMS`: SHA-256 of every file (`sha256sum -c SHA256SUMS`)",
        "",
        "## 1. Full chain verification (Python 3.8+, standard library only)",
        "",
        "```",
        f"python verify.py records.jsonl --pubkey public_key.pem{ap_arg}{cp_arg}",
        "```",
        "",
        "Exit status 0 means every record verified. Add `--json` for machine-readable output and",
        "`--pure-python` to force the embedded RFC 8032 Ed25519 implementation even if the `cryptography`",
        "package is installed. The verifier checks, per record: structure, key id, Ed25519 signature over the",
        "canonical payload, `record_hash`, output digest, config digest, approved model digest, the hash-chain",
        "link to the preceding record, contiguous sequence numbers and replayed records (duplicate",
        "run_id / nonce); with a checkpoint it also detects tail truncation and rewriting.",
        "",
        "## 2. Independent per-record signature check with OpenSSL (3.0 or later)",
        "",
        "Canonical form: `json.dumps(payload, sort_keys=True, separators=(\",\", \":\"), ensure_ascii=False)`",
        "encoded as UTF-8 (payloads contain no floating-point numbers, so this equals RFC 8785 / JCS).",
        "",
        "```",
        f"openssl pkeyutl -verify -pubin -inkey public_key.pem -rawin -in payloads/{ex}.json -sigfile sigs/{ex}.sig",
        "```",
        "",
        "All records (bash):",
        "",
        "```",
        ("for f in payloads/*.json; do b=$(basename \"$f\" .json); printf '%s: ' \"$b\"; "
         "openssl pkeyutl -verify -pubin -inkey public_key.pem -rawin -in \"$f\" -sigfile \"sigs/$b.sig\"; done"),
        "```",
        "",
        "All records (PowerShell):",
        "",
        "```",
        ("Get-ChildItem payloads\\*.json | ForEach-Object { $b = $_.BaseName; Write-Host -NoNewline \"${b}: \"; "
         "openssl pkeyutl -verify -pubin -inkey public_key.pem -rawin -in $_.FullName -sigfile \"sigs\\$b.sig\" }"),
        "```",
        "",
    ]
    if has_checkpoint:
        lines += [
            "Checkpoint signature:",
            "",
            "```",
            ("openssl pkeyutl -verify -pubin -inkey public_key.pem -rawin -in checkpoint/payload.json "
             "-sigfile checkpoint/checkpoint.sig"),
            "```",
            "",
        ]
    lines += [
        "OpenSSL confirms only that each payload was signed by the key. The chain can be re-derived by hand:",
        "SHA-256 of `payloads/record-k.json` equals that record's `record_hash`, and equals the",
        "`prev_record_hash` inside `payloads/record-(k+1).json`; the first record's `prev_record_hash` is 64 zeros.",
        "",
        "## 3. What a valid result establishes - and what it does not",
        "",
        "* Establishes: the key holder sealed exactly these (input digest, model digest, configuration, output)",
        "  records, in this order, and nothing in them changed afterwards; model digests match the approved list.",
        "* Does not establish: that an approved model is free of hidden behaviour (a digest match is identity",
        "  with an approved artifact only); that the signing host was uncompromised when it signed; that no",
        "  records were withheld after the last checkpoint; that the input depicts what its source name suggests.",
        "* A checkpoint cannot be forged, but it can be removed together with the records it covers. It protects",
        "  against deletion of the newest records only if you obtained it independently of this bundle (for",
        "  example from the signed assurance report) and pass that copy to `--checkpoint`.",
        "",
    ]
    if skipped:
        lines += [
            "## Records without payload/signature files",
            "",
            "The following records are malformed and have no OpenSSL files (`verify.py` reports them):",
            "",
            *[f"* {s}" for s in skipped],
            "",
        ]
    return "\n".join(lines)


def export_bundle(
    envelopes: Sequence[Mapping[str, Any]],
    public_key_pem: str,
    approved_models: Any,
    checkpoint: Mapping[str, Any] | None,
) -> bytes:
    """Build the offline verification ZIP (see module docstring). Raises ``ValueError`` for a non-public key."""
    envelopes = list(envelopes)  # iterated several times below
    pk = public_key_from_pem(public_key_pem)  # refuses private keys and non-Ed25519 keys
    pub_pem = pk.public_bytes(serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo)
    kid = key_id_for_raw_public_key(raw_public_bytes(pk))
    fingerprint = public_key_fingerprint(pub_pem)
    approved_or_none = normalize_approved(approved_models)
    approved = approved_or_none or {}

    files: dict[str, bytes] = {}
    files["records.jsonl"] = b"".join(envelope_line(e) + b"\n" for e in envelopes)
    files["public_key.pem"] = pub_pem
    files["approved_models.json"] = (json.dumps({
        "schema": "cvia.approved-models/v1",
        "note": ("Approved model artifact digests (SHA-256) at export time. Verify against an authoritative copy."
                 if approved_or_none is not None else
                 "No approved-model registry was supplied at export; model approval was not part of this bundle."),
        "models": normalize_floats(approved),
    }, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8")
    files["verify.py"] = standalone_verifier_source()

    used: set[str] = set()
    skipped: list[str] = []
    seqs: list[int] = []
    log_ids: list[str] = []
    first_name: str | None = None
    head: str | None = None
    for i, env in enumerate(envelopes):
        payload = env.get("payload") if isinstance(env, Mapping) else None
        try:
            data = canonical_json(payload) if isinstance(payload, Mapping) else None
            sig = base64.b64decode(str(env.get("signature", "")), validate=True)
        except (CanonicalizationError, binascii.Error, ValueError):
            data, sig = None, b""
        if data is None or len(sig) != 64:
            skipped.append(f"line {i + 1}")
            continue
        name = _record_name(payload, i, used)
        first_name = first_name or name
        files[f"payloads/{name}.json"] = data
        files[f"sigs/{name}.sig"] = sig
        head = hashlib.sha256(data).hexdigest()
        if isinstance(payload.get("sequence"), int):
            seqs.append(payload["sequence"])
        lid = payload.get("log_id")
        if isinstance(lid, str) and lid not in log_ids:
            log_ids.append(lid)

    if checkpoint is not None:
        cp_text = json.dumps(checkpoint, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
        files["checkpoint.json"] = cp_text.encode("utf-8")
        cp_payload = checkpoint.get("payload") if isinstance(checkpoint, Mapping) else None
        cp_sig_text = checkpoint.get("signature") if isinstance(checkpoint, Mapping) else None
        if not isinstance(cp_payload, Mapping) or not isinstance(cp_sig_text, str):
            raise ValueError("checkpoint is malformed: expected {'payload': {...}, 'signature': '<base64>', 'alg'}")
        try:
            cp_data = canonical_json(dict(cp_payload))
            cp_sig = base64.b64decode(cp_sig_text, validate=True)
        except (CanonicalizationError, binascii.Error, ValueError) as e:
            raise ValueError(f"checkpoint is malformed: {e}") from e
        if len(cp_sig) != 64:
            raise ValueError(f"checkpoint is malformed: signature has {len(cp_sig)} bytes, Ed25519 needs 64")
        files["checkpoint/payload.json"] = cp_data
        files["checkpoint/checkpoint.sig"] = cp_sig

    seq_range = f"{min(seqs)}-{max(seqs)}" if seqs else "n/a"
    files["VERIFY.md"] = _verify_md(len(envelopes), seq_range, log_ids, kid, fingerprint, head,
                                    checkpoint is not None, len(approved) if approved_or_none is not None else None,
                                    first_name, skipped).encode("utf-8")
    files["SHA256SUMS"] = "".join(
        f"{hashlib.sha256(files[n]).hexdigest()}  {n}\n" for n in sorted(files)
    ).encode("ascii")

    for name, data in files.items():
        if name == "verify.py":
            continue  # the verifier source mentions PRIVATE KEY in its own rejection logic
        if any(m in data for m in _FORBIDDEN_MARKERS):
            raise ValueError(f"refusing to export: {name} contains private key material markers")

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for name in sorted(files):
            info = zipfile.ZipInfo(name, date_time=_ZIP_TIME)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = (0o644 << 16)
            zf.writestr(info, files[name])
    return buf.getvalue()
