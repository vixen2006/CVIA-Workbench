"""Evidence artifact store (evidence crops, recovered patterns, probe images, exported bundles).

Artifacts are written under ``<data_dir>/artifacts/<namespace>/<name>`` and addressed by the API as
``/api/artifacts/<namespace>/<name>``. In public mode the data directory is ephemeral (Render free plan);
everything a user needs is downloadable, nothing relies on persistence across restarts.
"""

from __future__ import annotations

import re
import threading
from pathlib import Path

import numpy as np

from cvia.core.imageio import to_png_bytes

_SAFE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")

CONTENT_TYPES = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".json": "application/json",
    ".jsonl": "application/x-ndjson",
    ".html": "text/html; charset=utf-8",
    ".zip": "application/zip",
    ".txt": "text/plain; charset=utf-8",
    ".md": "text/markdown; charset=utf-8",
    ".pem": "application/x-pem-file",
    ".py": "text/x-python; charset=utf-8",
    ".sig": "application/octet-stream",
}


def _check(part: str) -> str:
    if not _SAFE.match(part) or ".." in part:
        raise ValueError(f"unsafe artifact name component: {part!r}")
    return part


class ArtifactStore:
    def __init__(self, root: Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def path(self, namespace: str, name: str) -> Path:
        return self.root / _check(namespace) / _check(name)

    def uri(self, namespace: str, name: str) -> str:
        return f"/api/artifacts/{_check(namespace)}/{_check(name)}"

    def put_bytes(self, namespace: str, name: str, data: bytes) -> str:
        p = self.path(namespace, name)
        with self._lock:
            p.parent.mkdir(parents=True, exist_ok=True)
            tmp = p.with_suffix(p.suffix + ".tmp")
            tmp.write_bytes(data)
            tmp.replace(p)
        return self.uri(namespace, name)

    def put_png(self, namespace: str, name: str, arr: np.ndarray) -> str:
        if not name.endswith(".png"):
            name = name + ".png"
        return self.put_bytes(namespace, name, to_png_bytes(arr))

    def get(self, namespace: str, name: str) -> tuple[bytes, str] | None:
        p = self.path(namespace, name)
        if not p.is_file():
            return None
        return p.read_bytes(), CONTENT_TYPES.get(p.suffix.lower(), "application/octet-stream")

    def exists(self, namespace: str, name: str) -> bool:
        return self.path(namespace, name).is_file()


_store: ArtifactStore | None = None


def get_artifact_store() -> ArtifactStore:
    global _store
    if _store is None:
        from cvia.config import get_settings

        _store = ArtifactStore(get_settings().data_dir / "artifacts")
    return _store


def set_artifact_store(store: ArtifactStore) -> None:
    """For tests / embedding: point the process-wide store at another directory."""
    global _store
    _store = store
