"""Application context: the process-wide state shared by the API, the pipeline and the CLI.

:class:`AppContext` owns the settings, the evidence artifact store, the model registry, the Ed25519 signing key,
the signed workbench :class:`~cvia.provenance.audit_log.AuditLog`, the bounded :class:`~cvia.store.ResultStore`, the
:class:`~cvia.jobs.JobManager`, the lazily loaded (and integrity-verified) model battery, the declared reference
set and bundled shift batches, and the *current* inference log (the latest run's log; ``/api/provenance``).

:func:`get_context` returns the process singleton; tests build their own ``AppContext(settings)`` and pass it to
:func:`cvia.api.app.create_app`. :meth:`AppContext.reset` ("Reset demo") clears runs, results, logs, uploads and
artifacts but keeps the signing key (and the registered models).

Data layout under ``settings.data_dir``::

    artifacts/                 evidence artifacts (/api/artifacts/<namespace>/<name>)
    results/<kind>/<id>.json   local mode: JSON mirror of every stored result
    results/reports/<run_id>/  report.json, report.html, bundle.zip (downloads, served byte-for-byte)
    uploads/                   extracted dataset / image-batch uploads, uploaded inference inputs, temp files
    scenarios/seed-<n>-<v>/    generated (seeded) scenarios
    answer_keys/               their ground truth - written apart from the dataset, never read by analysis code
    provenance/<log>.jsonl     local mode: append-only mirror of each inference log
    audit/audit-<ts>.jsonl     local mode: append-only mirror of the workbench audit log
    keys/, models/             signing key (local mode) and uploaded models (managed by their modules)
"""

from __future__ import annotations

import logging
import re
import shutil
import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from cvia import TOOL_NAME, __version__
from cvia.config import Settings, get_settings
from cvia.core.artifacts import CONTENT_TYPES, ArtifactStore
from cvia.core.findings import utc_now_iso
from cvia.core.imageio import to_png_bytes
from cvia.core.schemas import ReferenceSummary
from cvia.core.uris import image_key
from cvia.jobs import JobBusyError, JobManager
from cvia.store import ResultStore, StoreEntry, safe_id

log = logging.getLogger("cvia.context")

REFERENCE_SET = "reference"
REFERENCE_MODEL_ID = "approved_detector_v1"
MAX_AUDIT_ENTRIES_PUBLIC = 10_000  # bounded in-memory audit chain on the public deployment
MAX_STORED_INPUTS_PUBLIC = 200  # uploaded inference inputs kept for re-verification (public mode)
_BATCH_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_IMAGE_KEY = re.compile(r"^[0-9a-f]{16}$")
_URI_ARTIFACT = re.compile(r"^/api/artifacts/([^/]+)/([^/]+)$")
_URI_AUDIT_IMAGE = re.compile(r"^/api/audits/([^/]+)/images/([^/]+)$")
_URI_BATTERY = re.compile(r"^/api/battery/([^/]+)\.png$")
_URI_SHIFT_IMAGE = re.compile(r"^/api/shift/sets/([^/]+)/images/([^/]+)$")


def image_content_type(data: bytes, name: str = "") -> str:
    """Content type from the file's magic bytes (never trusted from the file name alone)."""
    head = data[:16]
    if head.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if head.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if head[:6] in (b"GIF87a", b"GIF89a"):
        return "image/gif"
    if head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return "image/webp"
    if head[:2] == b"BM":
        return "image/bmp"
    if head[:4] in (b"II*\x00", b"MM\x00*"):
        return "image/tiff"
    return "application/octet-stream"


@dataclass
class ImageSet:
    """A plain image set: the declared reference, a bundled shift batch, or an uploaded batch."""

    set_id: str  # name used in URIs (/api/shift/sets/<set_id>/images/<key>)
    title: str
    items: list[tuple[str, Path]]
    meta: dict[str, Any]
    summary: ReferenceSummary
    index: dict[str, Path]  # image_key(image_id) -> path
    source: str  # "bundled" | "uploaded"
    description: str = ""

    @classmethod
    def build(cls, set_id: str, items: list[tuple[str, Path]], meta: dict, *, title: str, summary_name: str,
              source: str, description: str = "") -> ImageSet:
        summary = ReferenceSummary(name=summary_name, n_images=len(items),
                                   manifest_sha256=str(meta.get("manifest_sha256", "")))
        return cls(set_id=set_id, title=title, items=items, meta=meta, summary=summary,
                   index={image_key(i): Path(p) for i, p in items}, source=source, description=description)

    def preview(self, n: int = 4) -> list[str]:
        from cvia.core.uris import shift_image_uri

        return [shift_image_uri(self.set_id, iid) for iid, _p in self.items[:n]]


@dataclass
class ProvenanceState:
    """The current inference log (the latest run's, or one started by /api/provenance/infer)."""

    service: Any  # ProvenanceService
    run_id: str | None
    created_at: str
    lock: threading.Lock = field(default_factory=threading.Lock)

    @property
    def log_id(self) -> str:
        return self.service.log.log_id


class AppContext:
    def __init__(self, settings: Settings | None = None):
        from cvia.models.registry import ModelRegistry
        from cvia.provenance.keys import load_or_create_signing_key

        self.settings = settings or get_settings()
        s = self.settings
        self.started_at = time.time()
        self.data_dir = Path(s.data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.artifacts = ArtifactStore(self.data_dir / "artifacts")
        self.signing_key = load_or_create_signing_key(s)
        self.registry = ModelRegistry(s)
        for issue in self.registry.issues:
            log.warning("model registry: %s", issue)
        self.audit_log = self._new_audit_log()
        self.store = ResultStore(self.data_dir / "results", persist=not s.is_public, on_evict=self._on_evict)
        self.jobs = JobManager(workers=1 if s.is_public else 2, keep=50, exclusive=s.is_public,
                               timeout_s=float(s.limits.job_timeout_s))
        self._lock = threading.RLock()
        self._battery = None
        self._battery_png: dict[str, bytes] = {}
        self._sets: dict[str, ImageSet] = {}
        self._provenance: ProvenanceState | None = None
        self._scenario_locks: dict[str, threading.Lock] = {}
        self.asset_check: dict[str, Any] | None = None
        log.info("context ready: mode=%s data_dir=%s signing key %s (%s)", s.mode, self.data_dir,
                 self.signing_key.key_id, self.signing_key.source)

    # ------------------------------------------------------------------------------------------ basics

    @property
    def is_public(self) -> bool:
        return self.settings.is_public

    @property
    def public_key_pem(self) -> str:
        return self.signing_key.public_key_pem

    def tool(self) -> dict[str, str]:
        return {"name": TOOL_NAME, "version": __version__}

    def uptime_s(self) -> float:
        return time.time() - self.started_at

    def dir(self, *parts: str) -> Path:
        p = self.data_dir.joinpath(*parts)
        p.mkdir(parents=True, exist_ok=True)
        return p

    def temp_path(self, suffix: str = "") -> Path:
        return self.dir("uploads", "tmp") / f"{uuid.uuid4().hex}{suffix}"

    def provenance_dir(self) -> Path | None:
        """Local mode mirrors inference logs to disk; public mode keeps them in memory only."""
        return None if self.is_public else self.dir("provenance")

    def _new_audit_log(self):
        from cvia.provenance.audit_log import AuditLog

        path = None
        if not self.settings.is_public:
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
            path = self.data_dir / "audit" / f"audit-{stamp}-{uuid.uuid4().hex[:6]}.jsonl"
        return AuditLog(self.signing_key, path=path)

    def audit(self, event: str, subject: str, details: dict[str, Any] | None = None):
        """Append a signed audit-log entry. In public mode the in-memory log is bounded: past
        ``MAX_AUDIT_ENTRIES_PUBLIC`` entries a new chain is started (the old one is logged and dropped)."""
        with self._lock:
            if self.is_public and len(self.audit_log) >= MAX_AUDIT_ENTRIES_PUBLIC:
                log.warning("audit log reached %d entries (head %s); starting a new chain", len(self.audit_log),
                            self.audit_log.head()[:16])
                self.audit_log = self._new_audit_log()
            alog = self.audit_log
        return alog.append(event, subject, details or {})

    def scenario_lock(self, key: str) -> threading.Lock:
        with self._lock:
            return self._scenario_locks.setdefault(key, threading.Lock())

    # ------------------------------------------------------------------------------------------ assets

    def check_assets(self) -> dict[str, Any]:
        """Verify ``assets/MANIFEST.json`` (SHA-256 of every bundled file); result kept for /api/health."""
        from cvia.scenarios.manifest import verify_manifest

        t0 = time.perf_counter()
        try:
            r = verify_manifest(self.settings.assets_dir)
        except Exception as e:  # noqa: BLE001 - reported, never fatal
            r = {"ok": False, "checked": 0, "mismatched": [], "missing": [], "error": f"{type(e).__name__}: {e}"}
        r["runtime_s"] = round(time.perf_counter() - t0, 3)
        self.asset_check = r
        if r.get("ok"):
            log.info("asset manifest verified: %d files, digest %s (%.2f s)", r.get("checked", 0),
                     str(r.get("digest", ""))[:16], r["runtime_s"])
        else:
            log.error("ASSET MANIFEST CHECK FAILED: %s; mismatched=%s missing=%s", r.get("error", "digest mismatch"),
                      r.get("mismatched", [])[:10], r.get("missing", [])[:10])
        return r

    def assets_status(self) -> dict[str, Any] | None:
        r = self.asset_check
        if r is None:
            return None
        out = {"ok": bool(r.get("ok")), "checked": int(r.get("checked", 0)), "digest": r.get("digest")}
        if not r.get("ok"):
            out["mismatched"] = len(r.get("mismatched", []))
            out["missing"] = len(r.get("missing", []))
            if r.get("error"):
                out["error"] = r["error"]
        return out

    def battery(self):
        """The fixed model battery, verified pixel by pixel on first use (raises BatteryIntegrityError)."""
        from cvia.models.battery import load_battery

        with self._lock:
            if self._battery is None:
                self._battery = load_battery(self.settings.assets_dir)
            return self._battery

    def battery_png(self, input_id: str) -> bytes | None:
        """PNG of a battery input, encoded from the *verified* pixels (what the models were given)."""
        with self._lock:
            cached = self._battery_png.get(input_id)
        if cached is not None:
            return cached
        item = self.battery().by_id().get(input_id)
        if item is None:
            return None
        data = to_png_bytes(item.image)
        with self._lock:
            self._battery_png[input_id] = data
        return data

    def reference(self) -> ImageSet:
        """The declared clean reference set (``assets/reference``)."""
        from cvia.datasets.loader import load_image_folder

        with self._lock:
            ref = self._sets.get(REFERENCE_SET)
            if ref is None:
                root = self.settings.assets_dir / "reference"
                items, meta = load_image_folder(root, limits=self.settings.limits,
                                                max_images=max(self.settings.limits.max_shift_images, 1000))
                name = str(meta.get("name") or "reference")
                ref = ImageSet.build(REFERENCE_SET, items, meta, title=name, summary_name=name, source="bundled",
                                     description=str(meta.get("description", "")))
                self._sets[REFERENCE_SET] = ref
            return ref

    def reference_set(self):
        """The reference as a detectors ``ReferenceSet`` (declared clean reference for OOD screening)."""
        from cvia.detectors.audit import ReferenceSet

        ref = self.reference()
        return ReferenceSet(name=ref.summary.name, items=list(ref.items), meta=dict(ref.meta))

    def bundled_batch_names(self) -> list[str]:
        root = self.settings.assets_dir / "shift"
        if not root.is_dir():
            return []
        return sorted(p.name for p in root.iterdir() if p.is_dir() and _BATCH_NAME.match(p.name)
                      and p.name != REFERENCE_SET)

    def bundled_batch(self, name: str) -> ImageSet | None:
        from cvia.datasets.loader import load_image_folder

        if name not in self.bundled_batch_names():
            return None
        with self._lock:
            bs = self._sets.get(name)
            if bs is None:
                items, meta = load_image_folder(self.settings.assets_dir / "shift" / name,
                                                limits=self.settings.limits)
                title = str(meta.get("title") or name)
                bs = ImageSet.build(name, items, meta, title=title, summary_name=name, source="bundled",
                                    description=title)
                self._sets[name] = bs
            return bs

    def image_set(self, set_id: str) -> ImageSet | None:
        if not isinstance(set_id, str) or not safe_id(set_id):
            return None
        if set_id == REFERENCE_SET:
            return self.reference()
        bs = self.bundled_batch(set_id)
        if bs is not None:
            return bs
        return self.store.get("shift_sets", set_id)

    # ------------------------------------------------------------------------------------------ URI resolution

    def audit_image(self, audit_id: str, key: str) -> tuple[bytes, str] | None:
        if not safe_id(audit_id) or not _IMAGE_KEY.match(key or ""):
            return None
        entry = self.store.entry("audits", audit_id)
        if entry is None:
            return None
        path = entry.extra.get("image_paths", {}).get(key)
        if path is None or not Path(path).is_file():
            return None
        data = Path(path).read_bytes()
        return data, image_content_type(data)

    def set_image(self, set_id: str, key: str) -> tuple[bytes, str] | None:
        if not _IMAGE_KEY.match(key or ""):
            return None
        s = self.image_set(set_id)
        if s is None:
            return None
        path = s.index.get(key)
        if path is None or not path.is_file():
            return None
        data = path.read_bytes()
        return data, image_content_type(data)

    def artifact(self, namespace: str, name: str) -> tuple[bytes, str] | None:
        try:
            got = self.artifacts.get(namespace, name)
        except ValueError:
            return None
        if got is None:
            return None
        data, ctype = got
        if ctype == "application/octet-stream":
            ctype = image_content_type(data)
        return data, ctype

    def resolve_uri(self, uri: str) -> tuple[bytes, str] | None:
        """Bytes behind an evidence URI produced by the analysis modules (None if unknown / unavailable)."""
        if not isinstance(uri, str):
            return None
        try:
            if m := _URI_ARTIFACT.match(uri):
                return self.artifact(m.group(1), m.group(2))
            if m := _URI_AUDIT_IMAGE.match(uri):
                return self.audit_image(m.group(1), m.group(2))
            if m := _URI_BATTERY.match(uri):
                data = self.battery_png(m.group(1))
                return (data, "image/png") if data is not None else None
            if m := _URI_SHIFT_IMAGE.match(uri):
                return self.set_image(m.group(1), m.group(2))
        except (OSError, ValueError, KeyError):
            return None
        return None

    def inline_images(self, uris: list[str]) -> dict[str, bytes]:
        out: dict[str, bytes] = {}
        for u in uris:
            got = self.resolve_uri(u)
            if got is not None and got[1].startswith("image/"):
                out[u] = got[0]
        return out

    # ------------------------------------------------------------------------------------------ provenance helpers

    def input_resolver(self, source: str) -> np.ndarray | bytes | None:
        """Resolve a signed record's ``input.source`` so the verifier can recompute the input digest."""
        if not isinstance(source, str):
            return None
        if source.startswith("battery:"):
            item = self.battery().by_id().get(source.split(":", 1)[1])
            return item.image if item is not None else None
        if source.startswith("upload:"):
            sha = source.split(":", 1)[1]
            if re.fullmatch(r"[0-9a-f]{64}", sha):
                got = self.artifacts.get("inputs", f"{sha}.img")
                return got[0] if got is not None else None
        return None

    def adapter_for_model(self, model: dict) -> Any:
        """Adapter of a registered, executable model whose file digest equals the record's ``model.sha256``."""
        sha = str((model or {}).get("sha256", ""))
        for info in self.registry.find_by_digest(sha):
            if info.format == "onnx" or info.trusted_for_execution:
                try:
                    return self.registry.adapter(info.model_id)
                except Exception:  # noqa: BLE001 - re-execution is optional; unavailable -> skipped
                    return None
        return None

    def store_input(self, sha256: str, data: bytes) -> None:
        """Keep an uploaded inference input so the verifier can re-hash it later (``upload:<sha256>`` sources).
        Public mode keeps only the newest ``MAX_STORED_INPUTS_PUBLIC`` inputs."""
        self.artifacts.put_bytes("inputs", f"{sha256}.img", data)
        if self.is_public:
            d = self.artifacts.root / "inputs"
            files = sorted(d.glob("*.img"), key=lambda p: p.stat().st_mtime)
            for old in files[:-MAX_STORED_INPUTS_PUBLIC]:
                old.unlink(missing_ok=True)

    def current_provenance(self) -> ProvenanceState | None:
        with self._lock:
            return self._provenance

    def set_current_provenance(self, service: Any, run_id: str | None) -> ProvenanceState:
        st = ProvenanceState(service=service, run_id=run_id, created_at=utc_now_iso())
        with self._lock:
            self._provenance = st
        return st

    def ensure_provenance(self) -> ProvenanceState:
        """The current log, or a new empty one (for /api/provenance/infer before any run)."""
        from cvia.provenance.records import InferenceLog, ProvenanceService

        with self._lock:
            if self._provenance is None:
                svc = ProvenanceService(key=self.signing_key, log=InferenceLog(directory=self.provenance_dir()))
                self._provenance = ProvenanceState(service=svc, run_id=None, created_at=utc_now_iso())
            return self._provenance

    # ------------------------------------------------------------------------------------------ lifecycle

    def _on_evict(self, kind: str, key: str, entry: StoreEntry) -> None:
        cleanup = entry.extra.get("cleanup_dir")
        if cleanup:
            shutil.rmtree(cleanup, ignore_errors=True)
        if kind == "audits" and self.is_public:
            # evidence crops of an evicted audit are no longer reachable from any stored result
            from cvia.detectors.audit import _namespace

            try:
                shutil.rmtree(self.artifacts.root / _namespace(key), ignore_errors=True)
            except ValueError:
                pass

    def reset(self) -> None:
        """Clear runs, results, logs, uploads, generated scenarios and artifacts; keep the signing key."""
        if self.jobs.active_count():
            raise JobBusyError("a job is running; reset when it has finished")
        with self._lock:
            self.store.clear()
            self.jobs.clear_finished()
            for sub in ("artifacts", "results", "uploads", "scenarios", "answer_keys"):
                shutil.rmtree(self.data_dir / sub, ignore_errors=True)
            self.artifacts = ArtifactStore(self.data_dir / "artifacts")
            self.audit_log = self._new_audit_log()
            self._provenance = None
            self._sets = {k: v for k, v in self._sets.items() if v.source == "bundled"}
            self.registry.release_adapters()
        log.info("workbench reset: results, logs, uploads and artifacts cleared (signing key %s kept)",
                 self.signing_key.key_id)

    def close(self) -> None:
        self.jobs.shutdown(wait=False)
        self.registry.release_adapters()


_context: AppContext | None = None
_context_lock = threading.Lock()


def get_context() -> AppContext:
    """The process-wide context (created on first use from :func:`cvia.config.get_settings`)."""
    global _context
    with _context_lock:
        if _context is None:
            _context = AppContext()
        return _context


def set_context(ctx: AppContext | None) -> None:
    """Replace the process-wide context (tests / embedding)."""
    global _context
    with _context_lock:
        _context = ctx


__all__ = ["CONTENT_TYPES", "REFERENCE_MODEL_ID", "REFERENCE_SET", "AppContext", "ImageSet", "ProvenanceState",
           "get_context", "image_content_type", "set_context"]
