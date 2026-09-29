"""Signed, hash-chained inference records.

Every inference the workbench runs is sealed into an *envelope*::

    {"payload": {...}, "record_hash": sha256(canonical_json(payload)),
     "signature": base64(Ed25519(canonical_json(payload))), "alg": "Ed25519"}

The payload (schema ``cvia.inference-record/v1``) binds together:

* ``input``  — ``sha256`` of the exact input bytes when the caller has them (``digest_kind = "file_bytes"``),
  otherwise of the decoded pixels (``digest_kind = "decoded_pixels"``); ``pixels_sha256`` (always present) is
  :func:`cvia.core.hashing.sha256_pixels` of the ``HxWx3 uint8`` array handed to the model, so a verifier with
  only decoded pixels can still check the input; ``width``/``height``; ``source`` (e.g. ``battery:ref-03``);
* ``model``  — id, name, format and SHA-256 of the model artifact that was executed;
* ``config`` — the float-free preprocessing/decoding parameters (``InferenceConfig.to_canonical()``) and the
  SHA-256 of their canonical JSON;
* ``output`` — detections with scores as ``fixed(score, 6)`` and boxes as ``fixed(v, 2)`` strings (label,
  score, bbox only — auxiliary fields such as class probabilities are not signed) and the SHA-256 of their
  canonical JSON;
* ``log_id``, contiguous ``sequence`` from 0, ``prev_record_hash`` (64 zeros for the genesis record) — the
  hash chain that exposes deleted, inserted and reordered records;
* ``run_id`` (UUID4) and ``nonce`` (16 random bytes) — uniqueness tokens that expose replayed records;
* ``timestamp`` — RFC 3339 UTC with microseconds (informational; wall-clock time is not trusted for ordering);
* ``key_id`` — which key sealed the record.

Because the payload is float-free, ``canonical_json`` output is byte-identical to RFC 8785 (JCS) and to
``json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)``; the signature can be
checked with OpenSSL (``pkeyutl -verify -rawin``) on the exported payload bytes.

What a valid record establishes: the holder of the signing key sealed exactly this (input digest, model digest,
configuration, output) tuple at this position in this log. It does not establish that the model is free of
hidden behaviour, that the input depicts what its source name suggests, or that the signing host was not
itself compromised at the time of signing.

Limits: the log is append-only in the API sense; its tamper evidence comes from signatures and the chain, not
from the storage. Truncation of the newest records is only detectable against a signed checkpoint
(:meth:`InferenceLog.checkpoint`) held by the verifier.
"""

from __future__ import annotations

import base64
import copy
import hashlib
import json
import math
import os
import re
import secrets
import threading
import uuid
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from cvia.core.canonical import canonical_json, fixed
from cvia.core.findings import utc_now_iso
from cvia.core.hashing import sha256_bytes, sha256_pixels
from cvia.provenance.keys import SigningKey

RECORD_SCHEMA = "cvia.inference-record/v1"
CHECKPOINT_SCHEMA = "cvia.checkpoint/v1"
ALG = "Ed25519"
GENESIS_HASH = "0" * 64
SCORE_PLACES = 6
BBOX_PLACES = 2
MAX_SOURCE_LEN = 512
MAX_DETECTIONS_PER_RECORD = 1000

_LOG_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


class InferenceAdapter(Protocol):
    """Duck-typed model adapter (``cvia.models.adapters.ModelAdapter`` satisfies it)."""

    def infer(self, img: np.ndarray, cfg: Any) -> list[dict]: ...


class CanonicalConfig(Protocol):
    def to_canonical(self) -> dict: ...


# ------------------------------------------------------------------------------------------ payload parts


def _check_detection(d: Mapping[str, Any], i: int) -> tuple[str, float, list[float]]:
    try:
        label = d["label"]
        score = float(d["score"])
        bbox = [float(v) for v in d["bbox"]]
    except (KeyError, TypeError, ValueError) as e:
        raise ValueError(f"detection {i} must have label, numeric score and bbox: {e}") from e
    if not isinstance(label, str) or not label:
        raise ValueError(f"detection {i}: label must be a non-empty string")
    if len(bbox) != 4:
        raise ValueError(f"detection {i}: bbox must be [x, y, w, h], got {len(bbox)} values")
    if not math.isfinite(score) or not all(math.isfinite(v) for v in bbox):
        raise ValueError(f"detection {i}: non-finite score or bbox")
    return label, score, bbox


def detections_payload(dets: Iterable[Mapping[str, Any]]) -> list[dict]:
    """Float-free signed form of detections: ``{"label", "score": fixed(.,6), "bbox": [fixed(.,2) x4]}``.

    The adapter's order is preserved (it is part of the output). Extra keys (e.g. ``class_probs``) are dropped.
    """
    out: list[dict] = []
    for i, d in enumerate(dets):
        if i >= MAX_DETECTIONS_PER_RECORD:
            raise ValueError(f"too many detections for one record (more than {MAX_DETECTIONS_PER_RECORD})")
        label, score, bbox = _check_detection(d, i)
        out.append({
            "label": label,
            "score": fixed(score, SCORE_PLACES),
            "bbox": [fixed(v, BBOX_PLACES) for v in bbox],
        })
    return out


def output_digest(detections: list[dict]) -> str:
    return sha256_bytes(canonical_json(detections))


def config_digest(params: dict) -> str:
    return sha256_bytes(canonical_json(params))


def output_payload(dets: Iterable[Mapping[str, Any]]) -> dict:
    det = detections_payload(dets)
    return {"sha256": output_digest(det), "detections": det}


def config_payload(cfg: CanonicalConfig) -> dict:
    """``{"sha256": sha256(canonical_json(params)), "params": cfg.to_canonical()}``."""
    params = cfg.to_canonical()
    return {"sha256": config_digest(params), "params": params}


def config_from_params(params: Mapping[str, Any]):
    """Rebuild an :class:`~cvia.models.postprocess.InferenceConfig` from signed canonical params."""
    from cvia.models.postprocess import InferenceConfig

    return InferenceConfig(
        input_size=(int(params["input_size"][0]), int(params["input_size"][1])),
        resize=str(params["resize"]),
        scale=str(params["scale"]),
        layout=str(params["layout"]),
        channels=str(params["channels"]),
        decoder=str(params["decoder"]),
        conf_threshold=float(params["conf_threshold"]),
        nms_iou=float(params["nms_iou"]),
        max_detections=int(params["max_detections"]),
        class_agnostic_nms=bool(params["class_agnostic_nms"]),
        classes=tuple(str(c) for c in params["classes"]),
        stride=int(params["stride"]),
        anchor=float(params["anchor"]),
    )


def _validate_image(image: np.ndarray) -> np.ndarray:
    if not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        shape = getattr(image, "shape", None)
        dtype = getattr(image, "dtype", None)
        raise ValueError(f"image must be an HxWx3 uint8 array, got shape={shape} dtype={dtype}")
    return image


def input_payload(image: np.ndarray, source: str, input_bytes: bytes | None = None) -> dict:
    """Input binding. ``sha256`` covers the exact bytes when given, otherwise the decoded pixels.

    The caller is responsible for ``image`` being the decoding of ``input_bytes``; ``pixels_sha256`` always
    covers exactly the array the model was given.
    """
    img = _validate_image(image)
    if not isinstance(source, str) or not source or len(source) > MAX_SOURCE_LEN:
        raise ValueError(f"source must be a non-empty string of at most {MAX_SOURCE_LEN} characters")
    px = sha256_pixels(img)
    if input_bytes is not None:
        digest, kind = sha256_bytes(bytes(input_bytes)), "file_bytes"
    else:
        digest, kind = px, "decoded_pixels"
    return {
        "sha256": digest,
        "digest_kind": kind,
        "pixels_sha256": px,
        "width": int(img.shape[1]),
        "height": int(img.shape[0]),
        "source": source,
    }


def _field(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(name, default)
    return getattr(obj, name, default)


def model_payload(model_info: Any) -> dict:
    """``{"model_id", "name", "sha256", "format"}`` from a ``ModelInfo`` (or any object/mapping with them)."""
    out = {k: _field(model_info, k) for k in ("model_id", "name", "sha256", "format")}
    for k, v in out.items():
        if not isinstance(v, str) or not v:
            raise ValueError(f"model_info.{k} must be a non-empty string")
    if not re.fullmatch(r"[0-9a-f]{64}", out["sha256"]):
        raise ValueError("model_info.sha256 must be 64 lowercase hex characters")
    return out


def record_hash(payload: dict) -> str:
    """SHA-256 (hex) of ``canonical_json(payload)``."""
    return hashlib.sha256(canonical_json(payload)).hexdigest()


def build_payload(
    *,
    log_id: str,
    sequence: int,
    prev_record_hash: str,
    key_id: str,
    input: dict,
    model: dict,
    config: dict,
    output: dict,
    run_id: str | None = None,
    nonce: str | None = None,
    timestamp: str | None = None,
) -> dict:
    """Assemble a ``cvia.inference-record/v1`` payload (fresh run_id / nonce / timestamp unless given)."""
    payload = {
        "schema": RECORD_SCHEMA,
        "log_id": log_id,
        "sequence": int(sequence),
        "run_id": run_id or str(uuid.uuid4()),
        "nonce": nonce or secrets.token_hex(16),
        "timestamp": timestamp or utc_now_iso(),
        "input": dict(input),
        "model": dict(model),
        "config": dict(config),
        "output": dict(output),
        "prev_record_hash": prev_record_hash,
        "key_id": key_id,
    }
    return payload


def _seal_line(payload: dict, key: SigningKey) -> tuple[dict, bytes]:
    """(envelope, canonical JSON line of the envelope). The payload is canonicalised exactly once."""
    if payload.get("key_id") != key.key_id:
        raise ValueError(f"payload key_id {payload.get('key_id')!r} does not match signing key {key.key_id}")
    data = canonical_json(payload)
    rh = hashlib.sha256(data).hexdigest()
    sig = base64.b64encode(key.sign(data)).decode("ascii")
    env = {"payload": payload, "record_hash": rh, "signature": sig, "alg": ALG}
    # Keys in code-point order (alg < payload < record_hash < signature): identical to canonical_json(env).
    line = b'{"alg":"' + ALG.encode() + b'","payload":' + data + b',"record_hash":"' + rh.encode() + \
        b'","signature":"' + sig.encode() + b'"}'
    return env, line


def seal(payload: dict, key: SigningKey) -> dict:
    """Sign ``canonical_json(payload)`` and return the envelope."""
    return _seal_line(payload, key)[0]


def payload_bytes(envelope: Mapping[str, Any]) -> bytes:
    """Exact signed bytes of an envelope's payload."""
    return canonical_json(envelope["payload"])


def signature_bytes(envelope: Mapping[str, Any]) -> bytes:
    return base64.b64decode(str(envelope["signature"]), validate=True)


# ------------------------------------------------------------------------------------------ JSONL I/O


@dataclass(frozen=True)
class UnparseableLine:
    """Placeholder for a JSONL line that is not valid JSON (the verifier reports it as a schema failure)."""

    line: int
    error: str


def _no_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict:
    out: dict = {}
    for k, v in pairs:
        if k in out:
            raise ValueError(f"duplicate key {k!r}")
        out[k] = v
    return out


def _reject_constant(name: str) -> Any:
    raise ValueError(f"non-standard JSON constant {name}")


def parse_jsonl(data: bytes | str, max_records: int | None = None) -> list[Any]:
    """Parse JSONL envelopes. Blank lines are skipped; malformed lines become :class:`UnparseableLine`.

    Lines are split on ``\\n`` only (``str.splitlines`` would also split on U+2028 and similar characters,
    which canonical JSON may legitimately contain inside strings).

    Objects with duplicate keys are rejected (different JSON parsers resolve duplicates differently, which
    would let one file mean two things to two verifiers), as are ``NaN``/``Infinity`` and nesting deep enough
    to exhaust the parser's recursion limit. Raises ``ValueError`` if ``data`` is not UTF-8 or holds more than
    ``max_records`` records (callers pass ``Limits.max_records_per_verify``).
    """
    text = data.decode("utf-8") if isinstance(data, (bytes, bytearray)) else data
    text = text.removeprefix("\ufeff")
    out: list[Any] = []
    for n, line in enumerate(text.split("\n"), start=1):
        if not line.strip():
            continue
        if max_records is not None and len(out) >= max_records:
            raise ValueError(f"too many records (limit {max_records})")
        try:
            out.append(json.loads(line, object_pairs_hook=_no_duplicate_keys, parse_constant=_reject_constant))
        except ValueError as e:
            out.append(UnparseableLine(n, str(e)))
        except RecursionError:
            out.append(UnparseableLine(n, "JSON nesting too deep"))
    return out


def envelope_line(envelope: Mapping[str, Any]) -> bytes:
    """One JSONL line (canonical JSON when possible) without trailing newline.

    A malformed envelope (e.g. a tampered copy containing floats, or text with an unpaired surrogate) is still
    written faithfully so that a verifier can report it: plain sorted JSON, with ASCII escapes when the text
    cannot be encoded as UTF-8.
    """
    try:
        return canonical_json(dict(envelope))
    except ValueError:
        pass
    try:
        return json.dumps(envelope, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    except UnicodeEncodeError:
        return json.dumps(envelope, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii")


def to_jsonl(envelopes: Iterable[Mapping[str, Any]]) -> bytes:
    return b"".join(envelope_line(e) + b"\n" for e in envelopes)


# ------------------------------------------------------------------------------------------ the log


def append_durably(path: Path, data: bytes) -> None:
    """Append ``data`` to ``path`` (created 0644) with ``O_APPEND``, retrying short writes, then fsync."""
    flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND | getattr(os, "O_BINARY", 0)
    fd = os.open(str(path), flags, 0o644)
    try:
        view = memoryview(data)
        while view:
            written = os.write(fd, view)
            if written <= 0:
                raise OSError(f"could not append to {path}")
            view = view[written:]
        os.fsync(fd)
    finally:
        os.close(fd)


class InferenceLog:
    """Thread-safe, append-only, hash-chained log of sealed inference records.

    Records are held in memory and, when ``directory`` is given, appended (flushed and fsynced) to
    ``<directory>/<log_id>.jsonl``. All records of one log are sealed with the same key.
    """

    def __init__(self, log_id: str | None = None, directory: str | Path | None = None):
        self.log_id = log_id or f"log-{uuid.uuid4().hex[:12]}"
        if not _LOG_ID.match(self.log_id):
            raise ValueError(f"unsafe log id {self.log_id!r}")
        self.path: Path | None = Path(directory) / f"{self.log_id}.jsonl" if directory is not None else None
        self._lock = threading.Lock()
        self._lines: list[bytes] = []  # canonical JSON of each sealed envelope (immutable storage)
        self._head = GENESIS_HASH
        self._key_id: str | None = None
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            if self.path.is_file():
                self._resume()

    def _resume(self) -> None:
        """Continue an existing JSONL log (its integrity is established by :func:`verify_records`, not here)."""
        assert self.path is not None
        items = parse_jsonl(self.path.read_bytes())
        last: dict | None = None
        for i, env in enumerate(items):
            if not isinstance(env, dict) or not isinstance(env.get("payload"), dict):
                raise ValueError(f"cannot resume log {self.path}: record {i} is malformed")  # noqa: TRY004
            p = env["payload"]
            if p.get("log_id") != self.log_id or p.get("sequence") != i:
                raise ValueError(f"cannot resume log {self.path}: record {i} has unexpected log id / sequence")
            self._lines.append(envelope_line(env))
            last = p
        if last is not None:
            self._head = record_hash(last)
            self._key_id = last.get("key_id")

    def __len__(self) -> int:
        with self._lock:
            return len(self._lines)

    @property
    def key_id(self) -> str | None:
        return self._key_id

    def head_hash(self) -> str:
        """Hash of the newest record's payload (64 zeros when empty)."""
        with self._lock:
            return self._head

    def envelopes(self) -> list[dict]:
        """Fresh copies of all envelopes, oldest first (callers cannot mutate the stored log)."""
        with self._lock:
            lines = list(self._lines)
        return [json.loads(line) for line in lines]

    def append(
        self,
        key: SigningKey,
        *,
        input: dict,
        model: dict,
        config: dict,
        output: dict,
        run_id: str | None = None,
        nonce: str | None = None,
        timestamp: str | None = None,
    ) -> dict:
        """Chain, seal and store one record. Returns a copy of the envelope."""
        with self._lock:
            if self._key_id is not None and key.key_id != self._key_id:
                raise ValueError(
                    f"log {self.log_id} is sealed with key {self._key_id}; refusing to append with {key.key_id}"
                )
            payload = build_payload(
                log_id=self.log_id,
                sequence=len(self._lines),
                prev_record_hash=self._head,
                key_id=key.key_id,
                input=input,
                model=model,
                config=config,
                output=output,
                run_id=run_id,
                nonce=nonce,
                timestamp=timestamp,
            )
            env, line = _seal_line(payload, key)
            if self.path is not None:
                self._write_line(line + b"\n")
            self._lines.append(line)
            self._head = env["record_hash"]
            self._key_id = key.key_id
        return json.loads(line)

    def _write_line(self, line: bytes) -> None:
        assert self.path is not None
        append_durably(self.path, line)

    def checkpoint(self, key: SigningKey) -> dict:
        """Signed statement of the current head: detects later truncation or rewriting of the log.

        Must be signed with the log's own key: a checkpoint under another key would not verify against the
        log's public key and would only mislead.
        """
        with self._lock:
            if self._key_id is not None and key.key_id != self._key_id:
                raise ValueError(
                    f"log {self.log_id} is sealed with key {self._key_id}; refusing to checkpoint with {key.key_id}"
                )
            n = len(self._lines)
            head = self._head
        payload = {
            "schema": CHECKPOINT_SCHEMA,
            "log_id": self.log_id,
            "sequence": n - 1,
            "head_hash": head,
            "n_records": n,
            "timestamp": utc_now_iso(),
            "key_id": key.key_id,
        }
        return {
            "payload": payload,
            "signature": base64.b64encode(key.sign(canonical_json(payload))).decode("ascii"),
            "alg": ALG,
        }

    def to_jsonl(self) -> bytes:
        with self._lock:
            return b"".join(line + b"\n" for line in self._lines)


# ------------------------------------------------------------------------------------------ service


class ProvenanceService:
    """Runs inference through a model adapter and appends a sealed record for every call."""

    def __init__(
        self,
        key: SigningKey | None = None,
        log: InferenceLog | None = None,
        *,
        persist: bool = True,
        settings: Any = None,
    ):
        from cvia.config import get_settings
        from cvia.provenance.keys import load_or_create_signing_key

        needs_settings = key is None or (log is None and persist)
        s = (settings or get_settings()) if needs_settings else settings
        self.key = key if key is not None else load_or_create_signing_key(s)
        if log is None:
            log = InferenceLog(directory=(Path(s.data_dir) / "provenance") if persist else None)
        self.log = log

    @property
    def public_key_pem(self) -> str:
        return self.key.public_key_pem

    def record_output(
        self,
        model_info: Any,
        image: np.ndarray,
        source: str,
        cfg: CanonicalConfig,
        detections: Iterable[Mapping[str, Any]],
        input_bytes: bytes | None = None,
    ) -> dict:
        """Seal detections that were already computed by the caller for (model, image, cfg)."""
        return self.log.append(
            self.key,
            input=input_payload(image, source, input_bytes),
            model=model_payload(model_info),
            config=config_payload(cfg),
            output=output_payload(detections),
        )

    def record_inference(
        self,
        adapter: InferenceAdapter,
        model_info: Any,
        image: np.ndarray,
        source: str,
        cfg: CanonicalConfig,
        input_bytes: bytes | None = None,
    ) -> tuple[dict, list[dict]]:
        """Run ``adapter.infer(image, cfg)`` and seal the result. Returns (envelope, adapter detections)."""
        img = _validate_image(image)
        inp = input_payload(img, source, input_bytes)  # validate before spending compute
        dets = list(adapter.infer(img, cfg))
        env = self.log.append(
            self.key,
            input=inp,
            model=model_payload(model_info),
            config=config_payload(cfg),
            output=output_payload(dets),
        )
        return env, dets

    def envelopes(self) -> list[dict]:
        return self.log.envelopes()

    def checkpoint(self) -> dict:
        return self.log.checkpoint(self.key)


def detections_from_payload(detections: list[Mapping[str, Any]]) -> list[dict]:
    """Signed fixed-point detections -> ``{"label", "score": float, "bbox": [float x4]}``."""
    return [
        {"label": str(d["label"]), "score": float(d["score"]), "bbox": [float(v) for v in d["bbox"]]}
        for d in detections
    ]


def to_record_view(envelope: Mapping[str, Any]):
    """``InferenceRecordView`` for the API/UI from a well-formed envelope."""
    from cvia.core.schemas import Detection, InferenceRecordView

    p = envelope["payload"]
    return InferenceRecordView(
        sequence=int(p["sequence"]),
        run_id=str(p["run_id"]),
        record_hash=str(envelope.get("record_hash", "")),
        timestamp=str(p["timestamp"]),
        model_id=str(p["model"]["model_id"]),
        model_sha256=str(p["model"]["sha256"]),
        input_sha256=str(p["input"]["sha256"]),
        input_source=p["input"].get("source"),
        config_sha256=str(p["config"]["sha256"]),
        output_sha256=str(p["output"]["sha256"]),
        detections=[Detection(**d) for d in detections_from_payload(p["output"]["detections"])],
        prev_record_hash=str(p["prev_record_hash"]),
        key_id=str(p["key_id"]),
        signature=str(envelope.get("signature", "")),
        envelope=copy.deepcopy(dict(envelope)),
    )

