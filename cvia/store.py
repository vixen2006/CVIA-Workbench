"""Bounded in-memory result store (per-kind LRU), mirrored to disk in local mode.

Kinds and capacities (docs/dev/API_CONTRACT.md): runs <= 10, audits <= 6 (with the ``image_paths`` needed to serve
the audited images), comparisons <= 10, shifts <= 20, reports <= 10, verifications <= 20; plus ``shift_sets``
(uploaded image batches, <= 20) used to serve batch images.

* Local mode: every stored result is also written to ``<data_dir>/results/<kind>/<id>.json`` (evidence the
  operator can keep). Memory eviction never deletes those files.
* Public mode: nothing is written except the report downloads (``report.json``/``report.html``/``bundle.zip``,
  kept on disk instead of in memory to save RAM) and those are deleted when the report is evicted.

Nothing here assumes persistence across restarts: after a restart the store starts empty (Render's file system is
ephemeral; locally the JSON mirror remains for the operator but is not reloaded).

``on_evict(kind, key, entry)`` lets the application context remove files that only an evicted entry used
(extracted uploads, artifact namespaces of public-mode audits).
"""

from __future__ import annotations

import json
import logging
import re
import shutil
import threading
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pydantic import BaseModel

log = logging.getLogger("cvia.store")

DEFAULT_CAPACITY: dict[str, int] = {
    "runs": 10,
    "audits": 6,
    "comparisons": 10,
    "shifts": 20,
    "reports": 10,
    "verifications": 20,
    "shift_sets": 20,
}

SAFE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


def safe_id(value: str) -> bool:
    return isinstance(value, str) and bool(SAFE_ID.match(value)) and ".." not in value


@dataclass
class StoreEntry:
    value: Any
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class ReportFiles:
    """Paths of the rendered report downloads for one run (written once, served as-is)."""

    directory: Path
    report_json: Path
    report_html: Path
    bundle_zip: Path

    @classmethod
    def under(cls, directory: Path) -> ReportFiles:
        return cls(directory, directory / "report.json", directory / "report.html", directory / "bundle.zip")


class ResultStore:
    def __init__(
        self,
        results_dir: Path,
        *,
        persist: bool,
        capacity: dict[str, int] | None = None,
        on_evict: Callable[[str, str, StoreEntry], None] | None = None,
    ):
        self.results_dir = Path(results_dir)
        self.persist = persist
        self.capacity = dict(DEFAULT_CAPACITY)
        if capacity:
            self.capacity.update(capacity)
        self.on_evict = on_evict
        self._lock = threading.RLock()
        self._data: dict[str, OrderedDict[str, StoreEntry]] = {k: OrderedDict() for k in self.capacity}

    # ------------------------------------------------------------------------------------------ basic ops

    def _bucket(self, kind: str) -> OrderedDict[str, StoreEntry]:
        if kind not in self._data:
            raise KeyError(f"unknown result kind {kind!r}")
        return self._data[kind]

    def put(self, kind: str, key: str, value: Any, *, extra: dict[str, Any] | None = None,
            write: bool = True) -> None:
        """Insert or replace ``key`` (it becomes the most recent entry of its kind)."""
        if not safe_id(key):
            raise ValueError(f"unsafe result id {key!r}")
        evicted: list[tuple[str, StoreEntry]] = []
        with self._lock:
            bucket = self._bucket(kind)
            old = bucket.pop(key, None)
            merged = dict(old.extra) if old is not None else {}
            merged.update(extra or {})
            bucket[key] = StoreEntry(value=value, extra=merged)
            while len(bucket) > self.capacity[kind]:
                evicted.append(bucket.popitem(last=False))
        if write and self.persist and isinstance(value, BaseModel):
            self._write_json(kind, key, value)
        for k, entry in evicted:
            log.info("result store: evicted %s %s (capacity %d)", kind, k, self.capacity[kind])
            self._evicted(kind, k, entry)

    def update(self, kind: str, key: str, value: Any, *, write: bool = True) -> None:
        """Replace the value of an existing entry without changing its recency (e.g. a run's progress)."""
        with self._lock:
            bucket = self._bucket(kind)
            entry = bucket.get(key)
            if entry is None:
                bucket[key] = StoreEntry(value=value)
            else:
                entry.value = value
        if write and self.persist and isinstance(value, BaseModel):
            self._write_json(kind, key, value)

    def get(self, kind: str, key: str) -> Any | None:
        entry = self.entry(kind, key)
        return entry.value if entry is not None else None

    def entry(self, kind: str, key: str) -> StoreEntry | None:
        if not isinstance(key, str):
            return None
        with self._lock:
            return self._bucket(kind).get(key)

    def values(self, kind: str) -> list[Any]:
        """All values of ``kind``, newest first."""
        with self._lock:
            return [e.value for e in reversed(self._bucket(kind).values())]

    def items(self, kind: str) -> list[tuple[str, StoreEntry]]:
        with self._lock:
            return list(reversed(self._bucket(kind).items()))

    def __len__(self) -> int:
        with self._lock:
            return sum(len(b) for b in self._data.values())

    def counts(self) -> dict[str, int]:
        with self._lock:
            return {k: len(b) for k, b in self._data.items()}

    def clear(self) -> None:
        """Drop every entry (runs ``on_evict`` for each so their files are removed as well)."""
        with self._lock:
            dropped = [(kind, k, e) for kind, b in self._data.items() for k, e in b.items()]
            for b in self._data.values():
                b.clear()
        for kind, k, e in dropped:
            self._evicted(kind, k, e)

    # ------------------------------------------------------------------------------------------ reports

    def report_dir(self, run_id: str) -> Path:
        if not safe_id(run_id):
            raise ValueError(f"unsafe run id {run_id!r}")
        return self.results_dir / "reports" / run_id

    def put_report(self, run_id: str, report: BaseModel, report_json: bytes, html: str, bundle: bytes) -> ReportFiles:
        """Store the signed report object in memory and its three downloads on disk (served byte-for-byte)."""
        files = ReportFiles.under(self.report_dir(run_id))
        files.directory.mkdir(parents=True, exist_ok=True)
        for path, data in ((files.report_json, report_json), (files.report_html, html.encode("utf-8")),
                           (files.bundle_zip, bundle)):
            tmp = path.with_suffix(path.suffix + ".tmp")
            tmp.write_bytes(data)
            tmp.replace(path)
        # report.json already is the persisted form; no second JSON mirror
        self.put("reports", run_id, report, extra={"files": files}, write=False)
        return files

    def report_files(self, run_id: str) -> ReportFiles | None:
        entry = self.entry("reports", run_id)
        return entry.extra.get("files") if entry is not None else None

    # ------------------------------------------------------------------------------------------ internals

    def _write_json(self, kind: str, key: str, value: BaseModel) -> None:
        try:
            d = self.results_dir / kind
            d.mkdir(parents=True, exist_ok=True)
            p = d / f"{key}.json"
            tmp = p.with_suffix(".json.tmp")
            tmp.write_text(value.model_dump_json(indent=1), encoding="utf-8")
            tmp.replace(p)
        except OSError as e:  # a full disk must not fail the analysis that produced the result
            log.warning("could not write %s/%s.json: %s", kind, key, e)

    def _evicted(self, kind: str, key: str, entry: StoreEntry) -> None:
        if kind == "reports" and not self.persist:
            files = entry.extra.get("files")
            if isinstance(files, ReportFiles):
                shutil.rmtree(files.directory, ignore_errors=True)
        if self.on_evict is not None:
            try:
                self.on_evict(kind, key, entry)
            except Exception:
                log.warning("eviction cleanup failed for %s %s", kind, key, exc_info=True)


def dump_json_file(path: Path, obj: Any) -> None:
    """Small helper for CLI outputs: pretty JSON of a pydantic model or plain object."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(obj, BaseModel):
        path.write_text(obj.model_dump_json(indent=2) + "\n", encoding="utf-8")
    else:
        path.write_text(json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
