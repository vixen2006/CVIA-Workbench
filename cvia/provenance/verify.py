"""Verification of signed inference-record chains.

:func:`verify_records` checks every envelope independently and then the chain as a whole, and reports each
failure with a specific, human-readable reason. Checks per record (``VerificationCheck.check``):

=================  ==================================================================================
``schema``         envelope/payload structure, types, hex formats, float-free canonical JSON
``key``            payload ``key_id`` equals the id of the supplied public key
``signature``      Ed25519 over ``canonical_json(payload)`` under the supplied public key
``record_hash``    envelope ``record_hash`` equals SHA-256 of the canonical payload
``output_digest``  SHA-256 of the canonical detections equals ``output.sha256``
``config_digest``  SHA-256 of the canonical parameters equals ``config.sha256``
``model_approved`` ``model.sha256`` is in the approved-model registry (optional; skipped without registry)
``input_digest``   the input, re-fetched through ``input_resolver``, hashes to the signed digest (optional)
``reexecution``    re-running the model (``reexecutor``) reproduces the signed output within tolerance (opt.)
``chain_link``     ``prev_record_hash`` equals the hash of the preceding record of the same log (genesis = 64
                   zeros) and the record belongs to the log being verified
``sequence``       sequences are contiguous from 0
``replay``         no duplicate ``run_id`` / ``nonce`` / record, within the chain or in an external seen-set
``checkpoint``     the record at a signed checkpoint's sequence hashes to the checkpoint head (optional)
=================  ==================================================================================

Attribution. One edit usually trips several checks (an edited detection also invalidates the signature and the
``record_hash``; a replayed record also breaks the chain and the sequence). ``RecordVerification.failures`` is
ordered by specificity (``FAILURE_PRIORITY``) so that the first reason names the kind of tampering:
replay > key > output digest > config digest > model approval > input > re-execution > signature >
record_hash > chain link > sequence > checkpoint. A record whose predecessor was altered is reported as
"chain link broken by alteration of record #k" rather than as a deletion.

The log being verified is the ``log_id`` of a valid checkpoint when one is supplied and matches some record,
otherwise the most frequent ``log_id`` in the file (ties: the earliest). Records of any other log are reported
once as spliced in and are skipped when following the chain, so one foreign record does not make every genuine
record look broken; the genuine record it displaced shows up as a gap in the chain.

Robustness. Every envelope is validated leaf by leaf before anything is hashed; hostile input (unpaired UTF-16
surrogates, deeply nested JSON, floats, duplicate keys, wrong types) becomes a ``schema`` failure of that record,
never an exception. Hex fields, timestamps and fixed-point numbers are matched as ASCII against the whole
string. The work per record is linear in its size (no scans over sequence gaps).

Honest limits. A valid chain shows that the key holder sealed exactly these records in this order; it does
not show that the model is free of hidden behaviour (an approved digest is identity with an approved
artifact, nothing more), that the signing host was uncompromised, or that no records were withheld from the
end of the log — tail truncation is only detectable against a signed checkpoint. The approved-model registry
and the public key are trust anchors the verifier must obtain from an authoritative source; the copies inside
an export bundle are for convenience only.
"""

from __future__ import annotations

import base64
import binascii
import bisect
import hashlib
import json
import math
import re
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from cvia.core.canonical import canonical_json
from cvia.core.findings import utc_now_iso
from cvia.core.hashing import sha256_bytes, sha256_pixels
from cvia.core.schemas import ChainVerificationResult, RecordVerification
from cvia.provenance.keys import (
    key_id_for_raw_public_key,
    public_key_from_pem,
    raw_public_bytes,
    verify_signature,
)
from cvia.provenance.records import (
    ALG,
    CHECKPOINT_SCHEMA,
    GENESIS_HASH,
    RECORD_SCHEMA,
    UnparseableLine,
    config_from_params,
    detections_payload,
)

FAILURE_PRIORITY: dict[str, int] = {
    "schema": 0,
    "replay": 1,
    "key": 2,
    "output_digest": 3,
    "config_digest": 4,
    "model_approved": 5,
    "input_digest": 6,
    "reexecution": 7,
    "signature": 8,
    "record_hash": 9,
    "chain_link": 10,
    "sequence": 11,
    "checkpoint": 12,
}
CHECK_ORDER: tuple[str, ...] = (
    "schema", "key", "signature", "record_hash", "output_digest", "config_digest", "model_approved",
    "input_digest", "reexecution", "chain_link", "sequence", "replay", "checkpoint",
)

NO_RECORDS = "no records supplied"

#: Default re-execution tolerances (absolute): scores are signed with 6 decimals, boxes with 2.
REEXEC_SCORE_TOL = 5e-4
REEXEC_BBOX_TOL = 0.05

InputResolver = Callable[[str], "np.ndarray | bytes | None"]
Reexecutor = Callable[[dict], "list[dict] | None"]

# Always used with .fullmatch(): "$" would also accept a trailing newline and "\d" any Unicode digit.
_HEX64 = re.compile(r"[0-9a-f]{64}")
_HEX32 = re.compile(r"[0-9a-f]{32}")
_HEX16 = re.compile(r"[0-9a-f]{16}")
_UUID4 = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}")
_TS = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}\.[0-9]{6}Z")
_DEC = re.compile(r"-?[0-9]+\.[0-9]+")

_ENVELOPE_KEYS = {"payload", "record_hash", "signature", "alg"}
_PAYLOAD_KEYS = {"schema", "log_id", "sequence", "run_id", "nonce", "timestamp", "input", "model", "config",
                 "output", "prev_record_hash", "key_id"}
_INPUT_REQUIRED = {"sha256", "width", "height", "source"}
_INPUT_OPTIONAL = {"digest_kind", "pixels_sha256"}
_MODEL_KEYS = {"model_id", "name", "sha256", "format"}


_MAX_INT = 2**53 - 1


def _dumps(obj: Any) -> bytes:
    """Canonical bytes of an object whose types were already validated (same output as ``canonical_json``)."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")


def _sha(obj: Any) -> str:
    return hashlib.sha256(_dumps(obj)).hexdigest()


def _s(h: Any, n: int = 12) -> str:
    return f"{str(h)[:n]}…" if isinstance(h, str) and len(h) > n else str(h)


def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool) and -_MAX_INT <= v <= _MAX_INT


# ------------------------------------------------------------------------------------------ helpers


def normalize_approved(obj: Any) -> dict[str, dict] | None:
    """Approved-model registry -> ``{sha256: {model_id, name, version, ...}}``.

    Accepts ``ModelRegistry.approved_digests()`` output, the exported ``approved_models.json`` (``{"models":
    {...}}``), a list of digests, or a list of ``{"sha256": ...}`` objects.
    """
    if obj is None:
        return None
    if isinstance(obj, Mapping) and "models" in obj and isinstance(obj["models"], (Mapping, list)):
        obj = obj["models"]
    out: dict[str, dict] = {}
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            info = dict(v) if isinstance(v, Mapping) else {}
            digest = str(k).lower()
            if not _HEX64.fullmatch(digest) and isinstance(info.get("sha256"), str):
                digest = info["sha256"].lower()
            if _HEX64.fullmatch(digest):
                out[digest] = info
    elif isinstance(obj, (list, tuple, set)):
        for v in obj:
            if isinstance(v, str) and _HEX64.fullmatch(v.lower()):
                out[v.lower()] = {}
            elif isinstance(v, Mapping) and isinstance(v.get("sha256"), str) and _HEX64.fullmatch(v["sha256"].lower()):
                out[v["sha256"].lower()] = dict(v)
    else:
        raise TypeError(f"unsupported approved-model registry type {type(obj).__name__}")
    return out


def nonce_index(envelopes: Iterable[Any]) -> dict[str, str]:
    """``{nonce or run_id: "<log_id>#<sequence>"}`` for well-formed envelopes — feed it to ``seen_nonces``
    when verifying another log to detect records replayed across logs."""
    out: dict[str, str] = {}
    for env in envelopes:
        p = env.get("payload") if isinstance(env, Mapping) else None
        if not isinstance(p, Mapping):
            continue
        where = f"log {p.get('log_id')}#{p.get('sequence')}"
        for k in ("nonce", "run_id"):
            v = p.get(k)
            if isinstance(v, str):
                out.setdefault(v, where)
    return out


def _schema_error(env: Any) -> str | None:
    """First structural problem of an envelope, or None.

    Every leaf of the payload is type-checked here (strings, bounded integers, exact key sets); the only
    free-form subtree, ``config.params``, goes through the strict ``canonical_json`` check in
    :func:`_parse_envelope`. A payload that passes both is float-free and canonically serialisable.
    """
    if isinstance(env, UnparseableLine):
        return f"line {env.line} is not valid JSON ({env.error})"
    if not isinstance(env, dict):
        return f"record is a JSON {type(env).__name__}, not an object"
    keys = set(env.keys())
    if keys != _ENVELOPE_KEYS:
        missing, extra = _ENVELOPE_KEYS - keys, keys - _ENVELOPE_KEYS
        parts = []
        if missing:
            parts.append(f"missing {', '.join(sorted(missing))}")
        if extra:
            parts.append(f"unexpected {', '.join(sorted(extra))}")
        return f"envelope fields wrong ({'; '.join(parts)})"
    if env["alg"] != ALG:
        return f"unsupported signature algorithm {env['alg']!r} (expected {ALG})"
    if not isinstance(env["record_hash"], str) or not _HEX64.fullmatch(env["record_hash"]):
        return "record_hash must be 64 lowercase hex characters"
    if not isinstance(env["signature"], str):
        return "signature must be a base64 string"
    p = env["payload"]
    if not isinstance(p, dict):
        return "payload must be an object"
    keys = set(p.keys())
    if keys != _PAYLOAD_KEYS:
        missing, extra = _PAYLOAD_KEYS - keys, keys - _PAYLOAD_KEYS
        parts = []
        if missing:
            parts.append(f"missing {', '.join(sorted(missing))}")
        if extra:
            parts.append(f"unexpected {', '.join(sorted(extra))}")
        return f"payload fields wrong ({'; '.join(parts)})"
    if p["schema"] != RECORD_SCHEMA:
        return f"payload schema {p['schema']!r} is not {RECORD_SCHEMA}"
    if not isinstance(p["log_id"], str) or not p["log_id"]:
        return "log_id must be a non-empty string"
    if not _is_int(p["sequence"]) or p["sequence"] < 0:
        return "sequence must be a non-negative integer"
    if not isinstance(p["run_id"], str) or not _UUID4.fullmatch(p["run_id"]):
        return "run_id must be a lowercase UUID4"
    if not isinstance(p["nonce"], str) or not _HEX32.fullmatch(p["nonce"]):
        return "nonce must be 32 lowercase hex characters"
    if not isinstance(p["timestamp"], str) or not _TS.fullmatch(p["timestamp"]):
        return "timestamp must be RFC 3339 UTC with microseconds (YYYY-MM-DDTHH:MM:SS.ffffffZ)"
    if not isinstance(p["prev_record_hash"], str) or not _HEX64.fullmatch(p["prev_record_hash"]):
        return "prev_record_hash must be 64 lowercase hex characters"
    if not isinstance(p["key_id"], str) or not _HEX16.fullmatch(p["key_id"]):
        return "key_id must be 16 lowercase hex characters"
    inp = p["input"]
    if not isinstance(inp, dict):
        return "input must be an object"
    ik = set(inp.keys())
    if not _INPUT_REQUIRED <= ik or not ik <= (_INPUT_REQUIRED | _INPUT_OPTIONAL):
        return f"input fields wrong (have {', '.join(sorted(ik))})"
    if not isinstance(inp["sha256"], str) or not _HEX64.fullmatch(inp["sha256"]):
        return "input.sha256 must be 64 lowercase hex characters"
    px = inp.get("pixels_sha256")
    if "pixels_sha256" in inp and (not isinstance(px, str) or not _HEX64.fullmatch(px)):
        return "input.pixels_sha256 must be 64 lowercase hex characters"
    if "digest_kind" in inp and inp["digest_kind"] not in ("file_bytes", "decoded_pixels"):
        return "input.digest_kind must be 'file_bytes' or 'decoded_pixels'"
    if not _is_int(inp["width"]) or not _is_int(inp["height"]) or inp["width"] <= 0 or inp["height"] <= 0:
        return "input.width/height must be positive integers"
    if not isinstance(inp["source"], str):
        return "input.source must be a string"
    m = p["model"]
    if not isinstance(m, dict) or set(m.keys()) != _MODEL_KEYS:
        return "model must be an object with model_id, name, sha256, format"
    if not all(isinstance(m[k], str) for k in _MODEL_KEYS) or not _HEX64.fullmatch(m["sha256"]):
        return "model fields must be strings and model.sha256 64 lowercase hex characters"
    c = p["config"]
    if not isinstance(c, dict) or set(c.keys()) != {"sha256", "params"} or not isinstance(c["params"], dict):
        return "config must be an object with sha256 and params"
    if not isinstance(c["sha256"], str) or not _HEX64.fullmatch(c["sha256"]):
        return "config.sha256 must be 64 lowercase hex characters"
    o = p["output"]
    if not isinstance(o, dict) or set(o.keys()) != {"sha256", "detections"} or not isinstance(o["detections"], list):
        return "output must be an object with sha256 and a detections list"
    if not isinstance(o["sha256"], str) or not _HEX64.fullmatch(o["sha256"]):
        return "output.sha256 must be 64 lowercase hex characters"
    for i, d in enumerate(o["detections"]):
        if not isinstance(d, dict) or set(d.keys()) != {"label", "score", "bbox"}:
            return f"output.detections[{i}] must have exactly label, score, bbox"
        if not isinstance(d["label"], str) or not isinstance(d["score"], str) or not _DEC.fullmatch(d["score"]):
            return f"output.detections[{i}] label must be a string and score a fixed-point decimal string"
        if not isinstance(d["bbox"], list) or len(d["bbox"]) != 4 or not all(
            isinstance(v, str) and _DEC.fullmatch(v) for v in d["bbox"]
        ):
            return f"output.detections[{i}].bbox must be 4 fixed-point decimal strings"
    return None


def _parse_envelope(env: Any) -> tuple[str | None, bytes | None, bytes | None]:
    """``(schema_error, canonical payload bytes, canonical config.params bytes)``; either the error or both
    byte strings are ``None``.

    Serialisation is the last structural check: a string holding an unpaired UTF-16 surrogate (legal in JSON
    text as ``"\\ud800"``, but not encodable as UTF-8) cannot have been signed and is reported, not raised.
    """
    err = _schema_error(env)
    if err is not None:
        return err, None, None
    try:
        params = canonical_json(env["payload"]["config"]["params"])
    except ValueError as e:  # CanonicalizationError, or UnicodeEncodeError for an unpaired surrogate
        return f"config.params is not float-free canonical JSON ({e})", None, None
    try:
        return None, _dumps(env["payload"]), params
    except UnicodeEncodeError:
        return "payload contains a string that is not valid Unicode (unpaired UTF-16 surrogate)", None, None


def _compare_outputs(signed: list[dict], rerun: list[dict], score_tol: float, bbox_tol: float) -> tuple[bool, str]:
    if len(signed) != len(rerun):
        return False, f"signed output has {len(signed)} detection(s), re-execution produced {len(rerun)}"
    max_ds = 0.0
    max_db = 0.0
    for i, (a, b) in enumerate(zip(signed, rerun, strict=True)):
        if a["label"] != b["label"]:
            return False, f"detection {i}: signed label {a['label']!r}, re-execution {b['label']!r}"
        ds = abs(float(a["score"]) - float(b["score"]))
        db = max(abs(float(x) - float(y)) for x, y in zip(a["bbox"], b["bbox"], strict=True))
        max_ds, max_db = max(max_ds, ds), max(max_db, db)
        if ds > score_tol:
            return False, f"detection {i}: score differs by {ds:.6f} (> {score_tol})"
        if db > bbox_tol:
            return False, f"detection {i}: box differs by {db:.2f} px (> {bbox_tol})"
    return True, f"{len(signed)} detection(s) reproduced (max score delta {max_ds:.6f}, max box delta {max_db:.2f} px)"


def make_reexecutor(
    adapter_for_model: Callable[[Mapping[str, Any]], Any],
    input_resolver: InputResolver,
) -> Reexecutor:
    """Build a re-executor: ``adapter_for_model(payload["model"])`` returns a duck-typed adapter with
    ``infer(img, cfg)`` (or ``None`` if the model is unavailable); the input is fetched by ``input_resolver``
    and the configuration is rebuilt from the signed parameters."""
    from cvia.core.imageio import load_rgb

    def _run(payload: dict) -> list[dict] | None:
        adapter = adapter_for_model(payload["model"])
        if adapter is None:
            return None
        obj = input_resolver(payload["input"]["source"])
        if obj is None:
            return None
        img = load_rgb(bytes(obj)) if isinstance(obj, (bytes, bytearray, memoryview)) else np.asarray(obj)
        return list(adapter.infer(img, config_from_params(payload["config"]["params"])))

    return _run


# ------------------------------------------------------------------------------------------ core


@dataclass
class _Rec:
    index: int
    env: Any
    payload: dict | None = None
    hash: str | None = None
    sig_ok: bool | None = None
    key_mismatch: bool = False
    checks: dict[str, tuple[str, str]] = field(default_factory=dict)
    fails: list[tuple[str, str]] = field(default_factory=list)

    @property
    def seq(self) -> int | None:
        return self.payload["sequence"] if self.payload is not None else None

    @property
    def label(self) -> str:
        return f"#{self.seq}" if self.seq is not None else f"at line {self.index + 1}"

    def put(self, check: str, status: str, detail: str, failure: str | None = None) -> None:
        self.checks[check] = (status, detail)
        if status == "fail":
            self.fails.append((check, failure or detail))


def _check_input(p: dict, resolver: InputResolver) -> tuple[str, str]:
    from cvia.core.imageio import ImageLoadError, load_rgb

    inp = p["input"]
    src = inp["source"]
    kind = inp.get("digest_kind", "file_bytes")
    try:
        obj = resolver(src)
    except Exception as e:  # noqa: BLE001 - a resolver failure is not evidence of tampering
        return "skipped", f"input source {src!r} could not be resolved: {type(e).__name__}: {e}"
    if obj is None:
        return "skipped", f"input source {src!r} is not available to the verifier"
    signed_px = inp.get("pixels_sha256") or (inp["sha256"] if kind == "decoded_pixels" else None)
    if isinstance(obj, (bytes, bytearray, memoryview)):
        data = bytes(obj)
        if kind == "file_bytes":
            now, signed, what = sha256_bytes(data), inp["sha256"], "file bytes"
        else:
            try:
                now = sha256_pixels(load_rgb(data))
            except ImageLoadError as e:
                return "fail", f"input differs from the signed input: source {src!r} no longer decodes ({e})"
            signed, what = signed_px, "decoded pixels"
    else:
        arr = np.asarray(obj)
        if signed_px is None:
            return "skipped", "the record binds only the exact file bytes; the resolver returned decoded pixels"
        now, signed, what = sha256_pixels(arr), signed_px, "decoded pixels"
        if arr.ndim == 3 and (arr.shape[1], arr.shape[0]) != (inp["width"], inp["height"]):
            return "fail", (
                f"input differs from the signed input: source {src!r} is {arr.shape[1]}x{arr.shape[0]}, "
                f"the record signed {inp['width']}x{inp['height']} (input substituted or modified)"
            )
    if now != signed:
        return "fail", (
            f"input differs from the signed input: source {src!r} now hashes to {_s(now)} ({what}), the record "
            f"signed {_s(signed)} — the input was substituted or modified after inference, or the source name "
            "now resolves to different data"
        )
    return "pass", f"input source {src!r} matches the signed {what} digest {_s(signed)}"


def _check_reexecution(p: dict, reexecutor: Reexecutor, score_tol: float, bbox_tol: float) -> tuple[str, str]:
    """Re-run the model on the signed input/config and compare with the signed output.

    A re-executor that raises, returns ``None`` or returns output that cannot be put in signed form (e.g. a
    non-finite score) yields ``skipped``: an execution problem on the verifier side is not evidence that the
    record was tampered with.
    """
    try:
        rerun = reexecutor(p)
    except Exception as e:  # noqa: BLE001 - any adapter failure means "could not re-execute"
        return "skipped", f"re-execution failed: {type(e).__name__}: {e}"
    if rerun is None:
        return "skipped", "model or input not available for re-execution"
    try:
        rerun_signed = detections_payload(rerun)
    except (ValueError, TypeError) as e:
        return "skipped", f"re-execution output could not be put in signed form: {e}"
    ok, detail = _compare_outputs(p["output"]["detections"], rerun_signed, score_tol, bbox_tol)
    if ok:
        return "pass", f"re-execution reproduced the signed output: {detail}"
    return "fail", f"re-execution does not reproduce the signed output: {detail}"


def _missing_between(present_sorted: list[int], lo: int, hi: int) -> int:
    """Number of integers in ``[lo, hi)`` absent from ``present_sorted`` (O(log n), whatever the gap size)."""
    if hi <= lo:
        return 0
    n_present = bisect.bisect_left(present_sorted, hi) - bisect.bisect_left(present_sorted, lo)
    return (hi - lo) - n_present


def reference_log_id(log_ids: Sequence[str], preferred: str | None = None) -> str | None:
    """The log a file of records is verified as: ``preferred`` (the log id of a valid checkpoint) when some
    record carries it, otherwise the most frequent log id, ties broken by first appearance."""
    if not log_ids:
        return None
    if isinstance(preferred, str) and preferred in log_ids:
        return preferred
    counts = Counter(log_ids)
    top = max(counts.values())
    return next(lid for lid in log_ids if counts[lid] == top)


def _verify_checkpoint_envelope(cp: Any, pk: Any, kid: str | None) -> tuple[dict | None, str | None]:
    """(payload, error). Signature and structure of a checkpoint envelope."""
    if not isinstance(cp, Mapping) or set(cp.keys()) != {"payload", "signature", "alg"}:
        return None, "checkpoint malformed: expected an object with payload, signature, alg"
    p = cp["payload"]
    need = {"schema", "log_id", "sequence", "head_hash", "n_records", "timestamp", "key_id"}
    if not isinstance(p, Mapping) or set(p.keys()) != need or p.get("schema") != CHECKPOINT_SCHEMA:
        return None, f"checkpoint malformed: payload must be {CHECKPOINT_SCHEMA} with fields {', '.join(sorted(need))}"
    if (not _is_int(p["sequence"]) or not _is_int(p["n_records"]) or p["n_records"] < 0
            or p["sequence"] != p["n_records"] - 1 or not isinstance(p["head_hash"], str)
            or not _HEX64.fullmatch(p["head_hash"])):
        return None, "checkpoint malformed: inconsistent sequence / n_records / head_hash"
    if not all(isinstance(p[k], str) for k in ("log_id", "timestamp", "key_id")):
        return None, "checkpoint malformed: log_id, timestamp and key_id must be strings"
    if cp["alg"] != ALG:
        return None, f"checkpoint uses unsupported algorithm {cp['alg']!r}"
    if not isinstance(cp["signature"], str):
        return None, "checkpoint malformed: signature must be a base64 string"
    if pk is None:
        return None, "checkpoint signature cannot be verified: no usable public key supplied"
    try:
        sig = base64.b64decode(cp["signature"], validate=True)
        data = canonical_json(dict(p))
    except (binascii.Error, ValueError) as e:  # includes UnicodeEncodeError (unpaired surrogate)
        return None, f"checkpoint malformed: {e}"
    if p["key_id"] != kid or not verify_signature(pk, sig, data):
        return None, (
            "checkpoint signature invalid: the checkpoint was altered or was not signed by the supplied key"
        )
    return dict(p), None


def _verify(
    envelopes: Sequence[Any],
    public_key_pem: str | bytes | None,
    approved_models: Any = None,
    checkpoint: Mapping[str, Any] | None = None,
    input_resolver: InputResolver | None = None,
    reexecutor: Reexecutor | None = None,
    seen_nonces: Mapping[str, str] | Iterable[str] | None = None,
    reexec_score_tol: float = REEXEC_SCORE_TOL,
    reexec_bbox_tol: float = REEXEC_BBOX_TOL,
) -> ChainVerificationResult:
    errors: list[str] = []
    pk = None
    kid: str | None = None
    if public_key_pem:
        try:
            pk = public_key_from_pem(public_key_pem)
            kid = key_id_for_raw_public_key(raw_public_bytes(pk))
        except ValueError as e:
            errors.append(f"public key unusable: {e}")
    else:
        errors.append("no public key supplied: signatures cannot be verified")
    approved = normalize_approved(approved_models)
    if seen_nonces is None:
        external: dict[str, str] = {}
    elif isinstance(seen_nonces, Mapping):
        external = {str(k): str(v) for k, v in seen_nonces.items()}
    else:
        external = {str(k): "a previously verified log" for k in seen_nonces}

    recs = [_Rec(i, env) for i, env in enumerate(envelopes)]

    # ---- pass 1: per-record content checks
    for r in recs:
        err, data, params_bytes = _parse_envelope(r.env)
        if err is not None or data is None or params_bytes is None:
            err = err or "payload could not be serialised"
            r.put("schema", "fail", err, f"malformed record: {err}")
            continue
        p = r.env["payload"]
        r.payload = p
        r.hash = hashlib.sha256(data).hexdigest()
        r.put("schema", "pass", f"{RECORD_SCHEMA} envelope well-formed")

        r.key_mismatch = key_mismatch = kid is not None and p["key_id"] != kid
        if kid is None:
            r.put("key", "skipped", "no usable public key supplied")
        elif key_mismatch:
            r.put("key", "fail", f"signed by a different key: record key_id {p['key_id']} is not the "
                                  f"verification key {kid}")
        else:
            r.put("key", "pass", f"record key_id matches the verification key {kid}")

        try:
            sig = base64.b64decode(r.env["signature"], validate=True)
        except (binascii.Error, ValueError):
            sig = b""
        if len(sig) != 64:
            r.sig_ok = False
            r.put("signature", "fail", f"signature malformed: {len(sig)} decoded bytes (Ed25519 needs 64 bytes "
                                       "of base64)")
        elif pk is None:
            r.sig_ok = None
            r.put("signature", "fail", "signature not verified: no usable public key supplied")
        elif verify_signature(pk, sig, data):
            r.sig_ok = True
            r.put("signature", "pass", f"Ed25519 signature valid under key {kid}")
        else:
            r.sig_ok = False
            if key_mismatch:
                r.put("signature", "fail", f"signature invalid: does not verify under the supplied public key {kid}")
            else:
                r.put("signature", "fail", f"signature invalid: record content changed after signing "
                                           f"(Ed25519 signature does not verify under key {kid})")

        if r.env["record_hash"] == r.hash:
            r.put("record_hash", "pass", f"record_hash {_s(r.hash)} matches the payload")
        else:
            r.put("record_hash", "fail", f"record_hash field does not match the payload: envelope says "
                                         f"{_s(r.env['record_hash'])}, payload hashes to {_s(r.hash)}")

        now = _sha(p["output"]["detections"])
        declared = p["output"]["sha256"]
        n_det = len(p["output"]["detections"])
        if now == declared:
            r.put("output_digest", "pass", f"{n_det} detection(s) hash to the declared output digest {_s(declared)}")
        elif r.sig_ok:
            r.put("output_digest", "fail", f"output digest inconsistent inside a validly signed record: detections "
                                           f"hash to {_s(now)}, the record declares {_s(declared)} (the signer "
                                           f"sealed an inconsistent record)")
        else:
            r.put("output_digest", "fail", f"output altered after signing: output digest {_s(now)} of the "
                                           f"detections does not match the signed digest {_s(declared)}")

        now = hashlib.sha256(params_bytes).hexdigest()
        declared = p["config"]["sha256"]
        if now == declared:
            r.put("config_digest", "pass", f"inference parameters hash to the declared config digest {_s(declared)}")
        elif r.sig_ok:
            r.put("config_digest", "fail", f"config digest inconsistent inside a validly signed record: parameters "
                                           f"hash to {_s(now)}, the record declares {_s(declared)}")
        else:
            r.put("config_digest", "fail", f"config altered after signing: config digest mismatch — parameters hash "
                                           f"to {_s(now)}, the signed digest is {_s(declared)}")

        md = p["model"]["sha256"]
        if approved is None:
            r.put("model_approved", "skipped", "no approved-model registry supplied")
        elif md in approved:
            info = approved[md]
            parts = (info.get("name") or info.get("model_id") or "", info.get("version") or "")
            name = " ".join(str(x) for x in parts if x)
            r.put("model_approved", "pass", f"model digest {_s(md)} is approved{f' ({name})' if name else ''}; "
                                            "identity with an approved artifact does not establish absence of "
                                            "hidden behaviour")
        else:
            extra = (" — the record itself is authentically signed, so the signer declared an unapproved model"
                     if r.sig_ok else "")
            r.put("model_approved", "fail", f"model digest not approved: {_s(md)} is not in the approved-model "
                                            f"registry (possible model substitution){extra}")

        if input_resolver is None:
            r.put("input_digest", "skipped", "no input resolver supplied")
        else:
            st, detail = _check_input(p, input_resolver)
            r.put("input_digest", st, detail)

        if reexecutor is None:
            r.put("reexecution", "skipped", "no re-executor supplied")
        else:
            st, detail = _check_reexecution(p, reexecutor, reexec_score_tol, reexec_bbox_tol)
            r.put("reexecution", st, detail)

    # ---- checkpoint signature (a valid checkpoint's log id names the log being verified)
    parsed = [r for r in recs if r.payload is not None]
    cp_payload: dict | None = None
    cp_err: str | None = None
    if checkpoint is not None:
        cp_payload, cp_err = _verify_checkpoint_envelope(checkpoint, pk, kid)
    ref_log = reference_log_id([r.payload["log_id"] for r in parsed],
                               cp_payload["log_id"] if cp_payload is not None else None)

    # ---- pass 2: chain, sequence, replay (the chain is followed through records of ref_log only)
    by_hash: dict[str, list[int]] = {}
    for r in parsed:
        by_hash.setdefault(r.hash, []).append(r.index)
    first_hash: dict[str, _Rec] = {}
    first_run: dict[str, _Rec] = {}
    first_nonce: dict[str, _Rec] = {}
    first_seq: dict[int, _Rec] = {}
    present_seqs = sorted({r.payload["sequence"] for r in parsed if r.payload["log_id"] == ref_log})
    prev: _Rec | None = None
    running_seq = -1
    for r in recs:
        if r.payload is None:
            prev = r
            running_seq += 1
            continue
        p = r.payload
        seq = p["sequence"]
        actual = p["prev_record_hash"]
        foreign = p["log_id"] != ref_log
        if foreign:
            r.put("chain_link", "fail", f"record belongs to log {p['log_id']!r}, but the chain being verified is "
                                        f"{ref_log!r} (record spliced in from another log)")
            r.put("sequence", "skipped", f"sequence {seq} is numbered in log {p['log_id']!r}, not in the chain "
                                         "being verified")
        else:
            # chain link
            if prev is None:
                if actual == GENESIS_HASH:
                    r.put("chain_link", "pass", "genesis record (prev_record_hash = 64 zeros)")
                else:
                    r.put("chain_link", "fail", f"broken chain: the first record does not start from genesis "
                                                f"(prev_record_hash {_s(actual)}) — earlier records are missing "
                                                "(head truncated) or the chain was spliced")
            elif prev.payload is None:
                r.put("chain_link", "fail", f"chain link cannot be confirmed: the preceding record at line "
                                            f"{prev.index + 1} is malformed")
            elif actual == prev.hash:
                r.put("chain_link", "pass", f"links to record {prev.label} (hash {_s(prev.hash)})")
            elif prev.sig_ok is False and not prev.key_mismatch:
                r.put("chain_link", "fail", f"chain link broken by alteration of record {prev.label}: this record "
                                            f"commits to {_s(actual)}, but record {prev.label} now hashes to "
                                            f"{_s(prev.hash)} (record {prev.label} was modified after sealing)")
            else:
                targets = [j for j in by_hash.get(actual, []) if j != r.index]
                if targets:
                    t = recs[targets[0]]
                    r.put("chain_link", "fail", f"broken chain: prev_record_hash points to record {t.label} (line "
                                                f"{t.index + 1}), not to the preceding record {prev.label} — records "
                                                "reordered, inserted or replayed")
                elif seq > prev.payload["sequence"] + 1:
                    gap = seq - prev.payload["sequence"] - 1
                    r.put("chain_link", "fail", f"broken chain: prev_record_hash does not match the hash of record "
                                                f"{prev.label} — {gap} record(s) between sequence "
                                                f"{prev.payload['sequence']} and {seq} are missing (record deleted)")
                else:
                    r.put("chain_link", "fail", f"broken chain: prev_record_hash does not match the hash of record "
                                                f"{prev.label} (record deleted, inserted or reordered)")
            # sequence
            expected = 0 if prev is None else ((prev.seq + 1) if prev.seq is not None else running_seq + 1)
            if seq == expected:
                r.put("sequence", "pass", f"sequence {seq} follows {expected - 1 if expected else 'genesis'}")
            elif seq > expected:
                if prev is None:
                    r.put("sequence", "fail", f"sequence gap: the chain starts at {seq}, not 0 ({seq} earlier "
                                              "record(s) missing)")
                else:
                    missing = _missing_between(present_seqs, expected, seq)
                    if missing:
                        r.put("sequence", "fail", f"sequence gap / out of order: expected {expected}, found {seq} "
                                                  f"({missing} record(s) missing — deleted or withheld)")
                    else:
                        r.put("sequence", "fail", f"sequence gap / out of order: expected {expected}, found {seq}; "
                                                  "the skipped sequence number(s) appear elsewhere in the chain "
                                                  "(records reordered)")
            elif seq in first_seq:
                r.put("sequence", "fail", f"sequence gap / out of order: duplicate sequence {seq} (already used at "
                                          f"line {first_seq[seq].index + 1}) — replayed, forked or spliced chain")
            else:
                r.put("sequence", "fail", f"sequence gap / out of order: sequence {seq} appears after "
                                          f"{expected - 1} (records reordered)")
        # replay (every record, whichever log it claims)
        if r.hash in first_hash:
            f0 = first_hash[r.hash]
            r.put("replay", "fail", f"replayed record: run_id/nonce already seen at sequence {f0.seq} "
                                    f"(line {f0.index + 1}; byte-identical copy of that record)")
        elif p["run_id"] in first_run:
            f0 = first_run[p["run_id"]]
            r.put("replay", "fail", f"replayed record: run_id {p['run_id']} already seen at sequence {f0.seq} "
                                    f"(line {f0.index + 1})")
        elif p["nonce"] in first_nonce:
            f0 = first_nonce[p["nonce"]]
            r.put("replay", "fail", f"replayed record: nonce {_s(p['nonce'])} already seen at sequence {f0.seq} "
                                    f"(line {f0.index + 1})")
        elif p["nonce"] in external or p["run_id"] in external:
            where = external.get(p["nonce"]) or external.get(p["run_id"])
            r.put("replay", "fail", f"replayed record: run_id/nonce already seen in {where} (record replayed "
                                    "across logs)")
        else:
            scope = " and the supplied seen-set" if external else ""
            r.put("replay", "pass", f"run_id and nonce are unique within this chain{scope}")
        first_hash.setdefault(r.hash, r)
        first_run.setdefault(p["run_id"], r)
        first_nonce.setdefault(p["nonce"], r)
        if not foreign:
            first_seq.setdefault(seq, r)
            prev = r
            running_seq = seq

    # ---- checkpoint coverage
    cp_info: dict[str, Any] | None = None
    if checkpoint is not None:
        cp_info = {"provided": True, "signature_valid": cp_payload is not None}
        if cp_payload is None:
            cp_info.update({"status": "fail", "detail": cp_err})
            errors.append(str(cp_err))
        else:
            cp_info.update({k: cp_payload[k] for k in ("log_id", "sequence", "n_records", "head_hash", "timestamp",
                                                       "key_id")})
            cseq, chead, cn = cp_payload["sequence"], cp_payload["head_hash"], cp_payload["n_records"]
            own = [r for r in parsed if r.payload["log_id"] == ref_log]
            max_seq = max((r.payload["sequence"] for r in own), default=-1)
            at = [r for r in own if r.payload["sequence"] == cseq]
            if ref_log is not None and cp_payload["log_id"] != ref_log:
                detail = (f"checkpoint is for log {cp_payload['log_id']!r}, but the chain is {ref_log!r}")
                cp_info.update({"status": "fail", "detail": detail})
                errors.append(detail)
            elif cn == 0:
                cp_info.update({"status": "pass", "detail": "checkpoint of an empty log"})
            elif not at and max_seq < cseq:
                detail = (f"tail truncation: the signed checkpoint covers {cn} record(s) up to sequence {cseq} "
                          f"(head {_s(chead)}), but the supplied chain ends at sequence {max_seq} — "
                          f"{cseq - max_seq} newest record(s) missing")
                cp_info.update({"status": "fail", "detail": detail})
                errors.append(detail)
            elif not any(r.hash == chead for r in at):
                target = at[0] if at else None
                detail = (f"checkpoint head mismatch: record #{cseq} "
                          f"{'hashes to ' + _s(target.hash) if target else 'is absent'}, but the signed "
                          f"checkpoint head is {_s(chead)} (log rewritten after the checkpoint)")
                if target is not None:
                    target.put("checkpoint", "fail", detail)
                cp_info.update({"status": "fail", "detail": detail})
                errors.append(detail)
            else:
                target = next(r for r in at if r.hash == chead)
                after = sum(1 for r in own if r.payload["sequence"] > cseq)
                note = f"; {after} record(s) appended after the checkpoint are not covered by it" if after else ""
                target.put("checkpoint", "pass", f"matches the signed checkpoint head {_s(chead)} "
                                                 f"(checkpoint of {cn} record(s), {cp_payload['timestamp']}){note}")
                cp_info.update({"status": "pass", "detail": f"checkpoint at sequence {cseq} matches{note}"})

    # ---- assemble (plain dicts validated in one pass by pydantic-core: faster than constructing ~13 models
    # per record in Python, and every check name / status is still validated against the schema)
    rv_list: list[dict[str, Any]] = []
    for r in recs:
        fails = sorted(r.fails, key=lambda cf: FAILURE_PRIORITY[cf[0]])
        p = r.payload
        rv_list.append({
            "index": r.index,
            "sequence": p["sequence"] if p else None,
            "run_id": p["run_id"] if p else None,
            "record_hash": r.hash,
            "valid": not fails and r.sig_ok is True,
            "checks": [{"check": c, "status": r.checks[c][0], "detail": r.checks[c][1]}
                       for c in CHECK_ORDER if c in r.checks],
            "failures": [m for _, m in fails],
        })
    n_valid = sum(1 for v in rv_list if v["valid"])
    if not recs:
        errors.append(NO_RECORDS)
    head = recs[-1].hash if recs else None
    valid = bool(recs) and n_valid == len(recs) and not errors
    summary = _summary(rv_list, errors, valid, kid, head, approved is not None, checkpoint is not None,
                       input_resolver is not None, reexecutor is not None, bool(external))
    return ChainVerificationResult.model_validate({
        "verified_at": utc_now_iso(),
        "valid": valid,
        "n_records": len(recs),
        "n_valid": n_valid,
        "key_id": kid,
        "head_hash": head,
        "records": rv_list,
        "errors": errors,
        "summary": summary,
        "checkpoint": cp_info,
    })


def _count(rvs: list[dict[str, Any]], check: str, status: str) -> int:
    return sum(1 for v in rvs for c in v["checks"] if c["check"] == check and c["status"] == status)


def _summary(rvs: list[dict[str, Any]], errors: list[str], valid: bool, kid: str | None, head: str | None,
             registry: bool, checkpoint: bool, inputs: bool, reexec: bool, seen_set: bool) -> str:
    n = len(rvs)
    if valid:
        seqs = [v["sequence"] for v in rvs]
        parts = [
            f"All {n} record(s) verified against key {kid}: Ed25519 signatures valid, record hashes and "
            f"output/config digests consistent, hash chain intact from genesis to head {_s(head)}, sequence "
            f"{seqs[0]}–{seqs[-1]} contiguous, no run_id/nonce repeated within the chain"
            + (" or found in the supplied seen-set" if seen_set else "")
        ]
        parts.append("all model digests approved" if registry else "model approval not assessed (no registry)")
        if inputs:
            parts.append(f"input digests recomputed for {_count(rvs, 'input_digest', 'pass')} of {n} record(s)"
                         " (the rest: input not available)")
        if reexec:
            parts.append(f"outputs reproduced by re-execution for {_count(rvs, 'reexecution', 'pass')} of {n} "
                         "record(s) (the rest: model or input not available)")
        text = "; ".join(parts) + "."
        if not checkpoint:
            text += " Deletion of the newest records is only detectable against a signed checkpoint (none supplied)."
        return text
    bad = [v for v in rvs if not v["valid"]]
    out = [f"{len(bad)} of {n} record(s) failed verification."] if n else ["No records verified."]
    if bad:
        v = bad[0]
        where = f"#{v['sequence']}" if v["sequence"] is not None else f"at line {v['index'] + 1}"
        out.append(f"First failure at record {where}: {v['failures'][0] if v['failures'] else 'not verified'}.")
    out.extend(f"{e}." if not e.endswith(".") else e for e in errors)
    return " ".join(out)


def verify_records(
    envelopes: Sequence[Any],
    public_key_pem: str | bytes | None,
    approved_models: Any = None,
    checkpoint: Mapping[str, Any] | None = None,
    input_resolver: InputResolver | None = None,
    reexecutor: Reexecutor | None = None,
    seen_nonces: Mapping[str, str] | Iterable[str] | None = None,
    *,
    reexec_score_tol: float = REEXEC_SCORE_TOL,
    reexec_bbox_tol: float = REEXEC_BBOX_TOL,
) -> ChainVerificationResult:
    """Verify a chain of envelopes (see module docstring for checks, attribution and limits).

    Args:
        envelopes: envelopes oldest first (items from :func:`~cvia.provenance.records.parse_jsonl` allowed).
        public_key_pem: the verification key (``PUBLIC KEY`` PEM) obtained from a trusted source.
        approved_models: approved-model registry (``{sha256: info}`` or the exported JSON); ``None`` skips.
        checkpoint: a signed ``cvia.checkpoint/v1`` envelope to detect tail truncation / rewriting.
        input_resolver: ``source -> ndarray | bytes | None`` to recompute input digests.
        reexecutor: ``payload -> detections | None`` to re-run inference (see :func:`make_reexecutor`).
        seen_nonces: nonces/run_ids of previously verified logs (see :func:`nonce_index`) for cross-log replay.
    """
    if not math.isfinite(reexec_score_tol) or not math.isfinite(reexec_bbox_tol):
        raise ValueError("re-execution tolerances must be finite")
    return _verify(list(envelopes), public_key_pem, approved_models, checkpoint, input_resolver, reexecutor,
                   seen_nonces, reexec_score_tol, reexec_bbox_tol)


def failing_checks(rv: RecordVerification) -> list[str]:
    """Failed check names of one record, most specific first."""
    return sorted((c.check for c in rv.checks if c.status == "fail"), key=lambda c: FAILURE_PRIORITY[c])


def primary_failure(result: ChainVerificationResult) -> tuple[int | None, str, str] | None:
    """(record index, check, reason) of the first failure in chain order, or ``None`` if the chain is valid.

    Chain-level errors without a failing record are reported with index ``None`` and check ``"key"`` (no usable
    public key), ``"schema"`` (no records at all) or ``"checkpoint"`` (tail truncation, head mismatch, invalid
    or foreign checkpoint)."""
    for rv in result.records:
        if not rv.valid:
            fc = failing_checks(rv)
            return rv.index, (fc[0] if fc else "signature"), (rv.failures[0] if rv.failures else "not verified")
    if result.errors:
        e = result.errors[0]
        if "public key" in e:
            return None, "key", e
        if e == NO_RECORDS:
            return None, "schema", e
        return None, "checkpoint", e
    return None
