"""Model registry: bundled manifest + operator uploads, digest-bound approval, bounded adapter cache.

Bundled models are declared in ``assets/models/models.json`` (written by ``scripts/derive_models.py``)::

    {"schema": "cvia.model-registry/v1",
     "models": [{"model_id", "name", "version", "file", "format", "approved", "access_level", "sha256",
                 "description", "metadata"?}, ...]}

Identity is always *computed*: every file is hashed (SHA-256 over its bytes) when it is registered and adapters
re-hash the bytes before loading them. The ``sha256`` recorded in the manifest is used for one purpose only:
it is the approval record. A model is treated as approved only if the manifest marks it approved **and** the
digest computed from the file equals the digest recorded when it was approved - replacing an approved file on
disk therefore silently removes its approval instead of transferring it to new bytes (the mismatch is reported
in :attr:`ModelRegistry.issues`). Consequently, after retraining, ``scripts/derive_models.py`` must be re-run
to re-record the approved digests.

Uploads (``register_upload``) are validated before they are stored: size limit (``limits.max_model_bytes``),
format detection by content (not by file name), ONNX security and resource validation (see ``onnx_adapter``:
standard operators only, no external data, a static memory/compute budget) and a dry run on a zero input. In
public mode only ONNX is accepted; PyTorch files are refused because unpickling can execute code, and at most
:data:`MAX_PUBLIC_UPLOADS` uploads are kept per process. Uploaded models are never approved by the registry unless
their bytes are identical to an approved artifact (approval is a property of the digest, not of the file name or
the claimed version). Uploads are stored under ``<data_dir>/models`` as ``upload-<digest prefix>.<ext>`` plus a
JSON sidecar; sidecars are re-validated on start-up (plain file names only, the stored bytes are re-hashed and
re-validated) because the data directory is not part of the trusted assets.

``adapter()`` keeps at most ``max_open_adapters`` (default 2) adapters in an LRU so at most two ONNX Runtime
sessions are resident. Evicted adapters are only dereferenced: a comparison that still holds one keeps working
and its memory is released when it finishes.
"""

from __future__ import annotations

import io
import json
import re
import threading
import zipfile
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from cvia.config import Settings, get_settings
from cvia.core.findings import utc_now_iso
from cvia.core.hashing import sha256_bytes, sha256_file
from cvia.core.schemas import ModelInfo
from cvia.models.adapters import ModelAdapter, ModelValidationError
from cvia.models.onnx_adapter import OnnxAdapter, create_session, inspect_onnx_bytes
from cvia.models.torch_adapter import (
    PUBLIC_MODE_REFUSAL,
    StateDictAdapter,
    TorchScriptAdapter,
    load_trusted_digests,
    torch_refusal_reason,
)

MANIFEST_SCHEMA = "cvia.model-registry/v1"
ACCESS_LEVELS = ("white_box", "black_box", "artifact")
FORMATS = ("onnx", "torchscript", "pytorch_state_dict")
_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_FILE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_TORCH_EXT = {".pt", ".pth", ".ckpt", ".bin", ".pkl", ".pickle", ".tar"}
MAX_PUBLIC_UPLOADS = 16


class UnknownModelError(KeyError):
    def __init__(self, model_id: str):
        super().__init__(model_id)
        self.model_id = model_id

    def __str__(self) -> str:
        return f"unknown model id '{self.model_id}'"


class ModelUploadError(ValueError):
    """Rejected upload. ``code`` is machine-readable, ``http_status`` the suggested API status."""

    def __init__(self, code: str, message: str, http_status: int = 422):
        super().__init__(message)
        self.code = code
        self.message = message
        self.http_status = http_status


@dataclass
class _Entry:
    info: ModelInfo
    path: Path
    recorded_sha256: str | None = None
    declared_metadata: dict[str, str] = field(default_factory=dict)


def detect_format(filename: str, data: bytes) -> str:
    """Classify model bytes by content: ``onnx`` | ``torchscript`` | ``pytorch_state_dict`` | ``zip``.

    ZIP containers are opened (central directory only) to tell TorchScript archives (``code/`` or
    ``constants.pkl`` members) from ``torch.save`` checkpoints (``data.pkl``). Raw pickle streams (protocol 2+)
    and PyTorch file extensions are classified as checkpoints. Everything else is presumed ONNX and must then
    pass ONNX parsing and validation.
    """
    head = bytes(data[:4])
    if head == b"PK\x03\x04":
        try:
            with zipfile.ZipFile(io.BytesIO(data)) as z:
                names = z.namelist()[:10_000]
        except zipfile.BadZipFile:
            return "zip"
        if any(n.startswith("code/") or "/code/" in n or n.endswith("constants.pkl") for n in names):
            return "torchscript"
        if any(n.endswith("data.pkl") for n in names):
            return "pytorch_state_dict"
        return "zip"
    if len(head) >= 2 and head[0] == 0x80 and head[1] in (2, 3, 4, 5):
        return "pytorch_state_dict"
    if Path(filename).suffix.lower() in _TORCH_EXT:
        return "pytorch_state_dict"
    return "onnx"


def _clean_text(s: str | None, limit: int) -> str:
    s = "" if s is None else str(s)
    s = "".join(ch for ch in s if ch.isprintable())
    return s.strip()[:limit]


class ModelRegistry:
    def __init__(
        self, settings: Settings | None = None, manifest_path: Path | None = None, max_open_adapters: int = 2
    ):
        self.settings = settings or get_settings()
        self.manifest_path = (
            Path(manifest_path) if manifest_path else self.settings.assets_dir / "models" / "models.json"
        )
        self.models_dir = self.manifest_path.parent
        self.uploads_dir = self.settings.data_dir / "models"
        self._max_open = max(1, int(max_open_adapters))
        self._lock = threading.RLock()
        self._entries: OrderedDict[str, _Entry] = OrderedDict()
        self._adapters: OrderedDict[str, ModelAdapter] = OrderedDict()
        self._approved: dict[str, dict] = {}
        self.issues: list[str] = []
        self._trusted = load_trusted_digests(self.settings.trusted_models_file)
        self._load_manifest()
        self._load_uploads()

    # ------------------------------------------------------------------------------------------ loading

    def _validation_limits(self) -> dict:
        lim = self.settings.limits
        return {
            "max_input_side": lim.max_image_side,
            "max_input_pixels": lim.max_image_pixels,
            "public": self.settings.is_public,
        }

    def _describe_file(self, fmt: str, data: bytes, sha: str) -> tuple:
        """(interface, param_count, trusted_for_execution) for a registered file."""
        if fmt == "onnx":
            _model, interface, pcount = inspect_onnx_bytes(data, **self._validation_limits())
            return interface, pcount, True
        trusted = torch_refusal_reason(self.settings, sha, self._trusted) is None
        return None, None, trusted and fmt == "torchscript"

    def _load_manifest(self) -> None:
        if not self.manifest_path.is_file():
            self.issues.append(f"model manifest not found: {self.manifest_path.name}")
            return
        try:
            doc = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as e:
            self.issues.append(f"model manifest unreadable: {e}")
            return
        if not isinstance(doc, dict) or doc.get("schema") != MANIFEST_SCHEMA:
            self.issues.append(f"model manifest schema is not {MANIFEST_SCHEMA}")
            return
        for raw in doc.get("models", []):
            try:
                self._register_bundled(raw)
            except (ModelValidationError, OSError, ValueError, TypeError) as e:
                mid = raw.get("model_id") if isinstance(raw, dict) else None
                self.issues.append(f"bundled model '{mid}' skipped: {e}")

    def _register_bundled(self, raw: dict) -> None:
        mid = str(raw.get("model_id", ""))
        fname = str(raw.get("file", ""))
        fmt = str(raw.get("format", ""))
        access = str(raw.get("access_level", "white_box"))
        if not _ID.match(mid):
            raise ValueError("invalid model_id")
        if not _FILE.match(fname) or ".." in fname:
            raise ValueError(f"invalid file name {fname!r}")
        if fmt not in FORMATS:
            raise ValueError(f"unsupported format {fmt!r}")
        if access not in ACCESS_LEVELS:
            raise ValueError(f"invalid access_level {access!r}")
        if mid in self._entries:
            raise ValueError("duplicate model_id")
        path = self.models_dir / fname
        if not path.is_file():
            raise ValueError(f"file {fname} is missing")
        data = path.read_bytes()
        sha = sha256_bytes(data)
        recorded = str(raw.get("sha256") or "").lower() or None
        interface, pcount, trusted = self._describe_file(fmt, data, sha)
        del data
        approved = bool(raw.get("approved", False))
        if approved and recorded != sha:
            approved = False
            if recorded is None:
                self.issues.append(
                    f"'{mid}' is marked approved but the manifest records no approved digest; "
                    "it is not treated as approved"
                )
            else:
                self.issues.append(
                    f"'{mid}' is marked approved but its file digest {sha[:16]}... differs from the "
                    f"digest recorded at approval {recorded[:16]}...; it is not treated as approved"
                )
        meta = raw.get("metadata") or {}
        declared = {str(k): str(v) for k, v in meta.items()} if isinstance(meta, dict) else {}
        info = ModelInfo(
            model_id=mid,
            name=_clean_text(raw.get("name") or mid, 120),
            version=_clean_text(raw.get("version"), 40) or None,
            format=fmt,  # type: ignore[arg-type]
            sha256=sha,
            size_bytes=path.stat().st_size,
            access_level=access,  # type: ignore[arg-type]
            approved=approved,
            source="bundled",
            interface=interface,
            param_count=pcount,
            trusted_for_execution=trusted,
            registered_at=utc_now_iso(),
            description=_clean_text(raw.get("description"), 400),
        )
        self._entries[mid] = _Entry(
            info=info, path=path, recorded_sha256=recorded, declared_metadata=declared
        )
        if approved:
            self._approved[sha] = {"model_id": mid, "name": info.name, "version": info.version}

    def _load_uploads(self) -> None:
        if not self.uploads_dir.is_dir():
            return
        for side in sorted(self.uploads_dir.glob("*.json")):
            try:
                meta = json.loads(side.read_text(encoding="utf-8"))
                mid = str(meta["model_id"])
                fname = str(meta["file"])
                if not _ID.match(mid) or not _FILE.match(fname) or ".." in fname:
                    self.issues.append(f"stored upload {side.name} skipped: invalid model id or file name")
                    continue
                path = self.uploads_dir / fname
                access = str(meta.get("access_level", "black_box"))
                if access not in ACCESS_LEVELS or not path.is_file() or mid in self._entries:
                    continue
                data = path.read_bytes()
                sha = sha256_bytes(data)
                fmt = str(meta["format"])
                if fmt not in FORMATS:
                    continue
                interface, pcount, trusted = self._describe_file(fmt, data, sha)
                info = ModelInfo(
                    model_id=mid,
                    name=_clean_text(meta.get("name"), 120) or mid,
                    version=None,
                    format=fmt,
                    sha256=sha,
                    size_bytes=len(data),  # type: ignore[arg-type]
                    access_level=access,  # type: ignore[arg-type]
                    approved=sha in self._approved,
                    source="uploaded",
                    interface=interface,
                    param_count=pcount,
                    trusted_for_execution=trusted,
                    registered_at=str(meta.get("registered_at", utc_now_iso())),
                    description=_clean_text(meta.get("description"), 400),
                )
                self._entries[mid] = _Entry(info=info, path=path)
            except (OSError, ValueError, KeyError, TypeError, ModelValidationError) as e:
                self.issues.append(f"stored upload {side.name} skipped: {e}")

    # ------------------------------------------------------------------------------------------ queries

    def list(self) -> list[ModelInfo]:
        with self._lock:
            return [e.info for e in self._entries.values()]

    def _entry(self, model_id: str) -> _Entry:
        with self._lock:
            e = self._entries.get(model_id)
        if e is None:
            raise UnknownModelError(model_id)
        return e

    def get(self, model_id: str) -> ModelInfo:
        return self._entry(model_id).info

    def has(self, model_id: str) -> bool:
        with self._lock:
            return model_id in self._entries

    def path(self, model_id: str) -> Path:
        return self._entry(model_id).path

    def declared_metadata(self, model_id: str) -> dict[str, str]:
        return dict(self._entry(model_id).declared_metadata)

    def approved_digests(self) -> dict[str, dict]:
        """``sha256 -> {"model_id", "name", "version"}`` for every approved artifact (digest-bound)."""
        with self._lock:
            return {k: dict(v) for k, v in self._approved.items()}

    def find_by_digest(self, sha256: str) -> list[ModelInfo]:
        with self._lock:
            return [e.info for e in self._entries.values() if e.info.sha256 == sha256.lower()]

    def trusted_digests(self) -> dict[str, dict]:
        return dict(self._trusted)

    # ------------------------------------------------------------------------------------------ adapters

    def _make_adapter(self, e: _Entry) -> ModelAdapter:
        lim = self.settings.limits
        if e.info.format == "onnx":
            return OnnxAdapter(
                e.info,
                e.path,
                public=self.settings.is_public,
                max_input_side=lim.max_image_side,
                max_input_pixels=lim.max_image_pixels,
            )
        if e.info.format == "torchscript":
            return TorchScriptAdapter(e.info, e.path, self.settings, self._trusted, e.declared_metadata)
        return StateDictAdapter(e.info, e.path, self.settings, self._trusted)

    def adapter(self, model_id: str) -> ModelAdapter:
        """Lazy adapter for ``model_id`` (LRU of at most ``max_open_adapters``)."""
        e = self._entry(model_id)
        with self._lock:
            ad = self._adapters.get(model_id)
            if ad is not None:
                self._adapters.move_to_end(model_id)
                return ad
            ad = self._make_adapter(e)
            self._adapters[model_id] = ad
            while len(self._adapters) > self._max_open:
                self._adapters.popitem(last=False)
            return ad

    def open_adapters(self) -> list[str]:
        with self._lock:
            return list(self._adapters.keys())

    def release_adapters(self) -> None:
        with self._lock:
            self._adapters.clear()

    # ------------------------------------------------------------------------------------------ uploads

    def register_upload(self, filename: str, data: bytes, name: str | None, access_level: str) -> ModelInfo:
        s = self.settings
        if not s.allow_model_upload:
            raise ModelUploadError("upload_disabled", "model upload is disabled in this deployment", 403)
        if access_level not in ACCESS_LEVELS:
            raise ModelUploadError(
                "invalid_access_level",
                f"access_level must be one of {', '.join(ACCESS_LEVELS)}; got {access_level!r}",
            )
        data = bytes(data or b"")
        if not data:
            raise ModelUploadError("empty_file", "the uploaded model file is empty")
        limit = s.limits.max_model_bytes
        if len(data) > limit:
            raise ModelUploadError(
                "too_large",
                f"model file is {len(data)} bytes; the limit in {s.mode} mode is {limit} bytes",
                413,
            )
        safe_name = _clean_text(Path(str(filename or "model")).name, 120) or "model"
        fmt = detect_format(safe_name, data)
        if fmt == "zip":
            raise ModelUploadError(
                "unsupported_format",
                "ZIP archives are not accepted as model files; upload a single .onnx file",
            )
        if fmt != "onnx":
            if s.is_public:
                raise ModelUploadError(
                    "format_not_allowed",
                    "only ONNX models are accepted in public mode. " + PUBLIC_MODE_REFUSAL,
                )
            if not s.allow_torch:
                raise ModelUploadError(
                    "format_not_allowed",
                    "PyTorch files are accepted only in local mode with CVIA_ALLOW_TORCH=1 "
                    "(pickle-based files can execute code when loaded); upload the ONNX export instead",
                )
        sha = sha256_bytes(data)
        with self._lock:
            for e in self._entries.values():
                if e.info.source == "uploaded" and e.info.sha256 == sha:
                    return e.info
            n_uploads = sum(1 for e in self._entries.values() if e.info.source == "uploaded")
        if s.is_public and n_uploads >= MAX_PUBLIC_UPLOADS:
            raise ModelUploadError(
                "too_many_models",
                f"this public deployment keeps at most {MAX_PUBLIC_UPLOADS} uploaded models; restart the "
                "workbench or run it locally to evaluate more",
                429,
            )
        if fmt == "onnx":
            try:
                _model, interface, pcount = inspect_onnx_bytes(data, **self._validation_limits())
            except ModelValidationError as e:
                raise ModelUploadError(e.code, e.message) from e
            self._dry_run(data, interface)
            trusted = True
            ext = ".onnx"
        else:
            interface, pcount = None, None
            trusted = fmt == "torchscript" and torch_refusal_reason(s, sha, self._trusted) is None
            ext = ".pt"
        mid = f"upload-{sha[:12]}"
        with self._lock:
            if mid in self._entries:  # 48-bit prefix collision with a different upload: use the full digest
                mid = f"upload-{sha}"[:64]
        self.uploads_dir.mkdir(parents=True, exist_ok=True)
        path = self.uploads_dir / f"{mid}{ext}"
        tmp = path.with_suffix(ext + ".tmp")
        tmp.write_bytes(data)
        tmp.replace(path)
        if sha256_file(path) != sha:
            raise ModelUploadError("storage_error", "stored model bytes do not match the uploaded bytes", 500)
        registered_at = utc_now_iso()
        description = f"Uploaded by the operator as '{safe_name}'"
        display = _clean_text(name, 120) or Path(safe_name).stem or mid
        info = ModelInfo(
            model_id=mid,
            name=display,
            version=None,
            format=fmt,  # type: ignore[arg-type]
            sha256=sha,
            size_bytes=len(data),
            access_level=access_level,  # type: ignore[arg-type]
            approved=sha in self._approved,
            source="uploaded",
            interface=interface,
            param_count=pcount,
            trusted_for_execution=trusted,
            registered_at=registered_at,
            description=description,
        )
        sidecar = {
            "model_id": mid,
            "file": path.name,
            "format": fmt,
            "name": display,
            "access_level": access_level,
            "registered_at": registered_at,
            "description": description,
            "original_filename": safe_name,
        }
        (self.uploads_dir / f"{mid}.json").write_text(json.dumps(sidecar, indent=2), encoding="utf-8")
        with self._lock:
            self._entries[mid] = _Entry(info=info, path=path)
        return info

    def _dry_run(self, data: bytes, interface) -> None:
        """Create a session and run one zero input so that non-executable uploads are rejected up front."""
        try:
            sess = create_session(data)
            spec = interface.inputs[0]
            h, w = int(spec.shape[2]), int(spec.shape[3])
            b = spec.shape[0] if isinstance(spec.shape[0], int) else 1
            out = sess.run(None, {spec.name: np.zeros((b, 3, h, w), np.float32)})
        except Exception as e:  # onnxruntime raises its own exception hierarchy
            raise ModelUploadError(
                "runtime_error", f"ONNX Runtime could not execute the model: {str(e)[:300]}"
            ) from e
        if not out or not isinstance(out[0], np.ndarray) or out[0].ndim < 1:
            raise ModelUploadError("runtime_error", "the model produced no tensor output")
