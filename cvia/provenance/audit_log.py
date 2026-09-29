"""Hash-chained, Ed25519-signed log of workbench events (who analysed what, with which result digest).

Each entry is an :class:`~cvia.core.schemas.AuditLogEntry`. Its signed body is exactly::

    {"sequence", "timestamp", "event", "subject", "details", "prev_hash", "key_id"}

serialised with ``canonical_json``; ``entry_hash`` = SHA-256 of those bytes and ``signature`` = base64
Ed25519 over the same bytes, so any holder of an entry and the public key can recompute and check it.
``details`` are float-normalised (reals become fixed 6-decimal strings) before signing so the signed bytes are
reproducible in any language. ``prev_hash`` of the first entry is 64 zeros.

:meth:`AuditLog.verify` (and :func:`verify_audit_entries` for exported entries) detects edited entries
(hash/signature), deleted, inserted or reordered entries (chain link and sequence) and entries signed by
another key. As with inference records, deletion of the newest entries is detectable only against an
independently held head hash (the assurance report carries ``audit_log_head``).
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import json
import threading
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from cvia.core.canonical import canonical_json, normalize_floats
from cvia.core.findings import utc_now_iso
from cvia.core.schemas import AuditLogEntry
from cvia.provenance.keys import SigningKey, key_id_for_public_pem, public_key_from_pem, verify_signature
from cvia.provenance.records import append_durably

GENESIS_HASH = "0" * 64
MAX_EVENT_LEN = 128
MAX_SUBJECT_LEN = 512
_BODY_FIELDS = ("sequence", "timestamp", "event", "subject", "details", "prev_hash", "key_id")


def entry_body(entry: AuditLogEntry | Mapping[str, Any]) -> dict:
    """The signed body of an entry (every field except ``entry_hash`` and ``signature``)."""
    d = entry.model_dump() if isinstance(entry, AuditLogEntry) else dict(entry)
    return {k: d[k] for k in _BODY_FIELDS}


class AuditLog:
    """Thread-safe append-only audit log; optionally mirrored to a JSONL file."""

    def __init__(self, key: SigningKey | None = None, path: str | Path | None = None, settings: Any = None):
        if key is None:
            from cvia.provenance.keys import load_or_create_signing_key

            key = load_or_create_signing_key(settings)
        self.key = key
        self.path = Path(path) if path is not None else None
        self._lock = threading.Lock()
        self._entries: list[AuditLogEntry] = []
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            if self.path.is_file():
                for n, line in enumerate(self.path.read_bytes().decode("utf-8").split("\n"), start=1):
                    if line.strip():
                        try:
                            self._entries.append(AuditLogEntry.model_validate(json.loads(line)))
                        except (ValueError, RecursionError) as e:
                            raise ValueError(f"audit log {self.path} line {n} is malformed: {e}") from e

    @property
    def public_key_pem(self) -> str:
        return self.key.public_key_pem

    def append(self, event: str, subject: str, details: Mapping[str, Any] | None = None) -> AuditLogEntry:
        """Seal and append one event; returns the entry."""
        if not isinstance(event, str) or not event or len(event) > MAX_EVENT_LEN:
            raise ValueError(f"event must be a non-empty string of at most {MAX_EVENT_LEN} characters")
        if not isinstance(subject, str) or len(subject) > MAX_SUBJECT_LEN:
            raise ValueError(f"subject must be a string of at most {MAX_SUBJECT_LEN} characters")
        norm = normalize_floats(dict(details or {}))
        with self._lock:
            body = {
                "sequence": len(self._entries),
                "timestamp": utc_now_iso(),
                "event": event,
                "subject": subject,
                "details": norm,
                "prev_hash": self._entries[-1].entry_hash if self._entries else GENESIS_HASH,
                "key_id": self.key.key_id,
            }
            data = canonical_json(body)
            entry = AuditLogEntry(
                **body,
                entry_hash=hashlib.sha256(data).hexdigest(),
                signature=base64.b64encode(self.key.sign(data)).decode("ascii"),
            )
            if self.path is not None:
                append_durably(self.path, canonical_json(entry.model_dump()) + b"\n")
            self._entries.append(entry)
            return entry.model_copy(deep=True)

    def entries(self) -> list[AuditLogEntry]:
        with self._lock:
            return [e.model_copy(deep=True) for e in self._entries]

    def head(self) -> str:
        """``entry_hash`` of the newest entry (64 zeros when empty)."""
        with self._lock:
            return self._entries[-1].entry_hash if self._entries else GENESIS_HASH

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)

    def verify(self) -> tuple[bool, str]:
        return verify_audit_entries(self.entries(), self.key.public_key_pem)

    def to_jsonl(self) -> str:
        with self._lock:
            return "".join(canonical_json(e.model_dump()).decode("utf-8") + "\n" for e in self._entries)


def verify_audit_entries(
    entries: Iterable[AuditLogEntry | Mapping[str, Any]],
    public_key_pem: str,
    expected_head: str | None = None,
) -> tuple[bool, str]:
    """Verify an audit chain. Returns ``(ok, detail)``; ``detail`` names the first problem found.

    ``expected_head`` (e.g. the ``audit_log_head`` stated in a signed report) additionally detects deletion
    of the newest entries.
    """
    try:
        pk = public_key_from_pem(public_key_pem)
        kid = key_id_for_public_pem(public_key_pem)
    except ValueError as e:
        return False, f"public key unusable: {e}"
    prev = GENESIS_HASH
    n = 0
    for i, raw in enumerate(entries):
        try:
            e = raw if isinstance(raw, AuditLogEntry) else AuditLogEntry.model_validate(raw)
        except ValueError as ex:
            return False, f"entry {i} is malformed: {ex}"
        try:
            data = canonical_json(entry_body(e))
        except ValueError as ex:  # CanonicalizationError, or UnicodeEncodeError for an unpaired surrogate
            return False, f"entry {i} is not canonical ({ex})"
        h = hashlib.sha256(data).hexdigest()
        if h != e.entry_hash:
            return False, (f"entry {i} (sequence {e.sequence}, event {e.event!r}) was edited after signing: its "
                           f"content hashes to {h[:12]}…, entry_hash says {e.entry_hash[:12]}…")
        if e.key_id != kid:
            return False, f"entry {i} (sequence {e.sequence}) was signed by key {e.key_id}, not {kid}"
        try:
            sig = base64.b64decode(e.signature, validate=True)
        except (binascii.Error, ValueError):
            sig = b""
        if not verify_signature(pk, sig, data):
            return False, f"entry {i} (sequence {e.sequence}, event {e.event!r}): signature invalid"
        if e.sequence != i:
            return False, f"entry {i} has sequence {e.sequence}: entries deleted, inserted or reordered"
        if e.prev_hash != prev:
            return False, (f"entry {i} (sequence {e.sequence}) does not link to the preceding entry: broken chain "
                           "(entry deleted, inserted or reordered)")
        prev = h
        n += 1
    if expected_head is not None and prev != expected_head:
        return False, (f"chain head {prev[:12]}… does not match the expected head {expected_head[:12]}… "
                       "(newest entries deleted or log replaced)")
    return True, f"{n} audit entr{'y' if n == 1 else 'ies'} verified; head {prev[:12]}…"
