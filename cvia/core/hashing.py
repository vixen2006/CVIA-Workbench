"""SHA-256 helpers for files, bytes and decoded pixel arrays."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

_CHUNK = 1024 * 1024


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(_CHUNK)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def sha256_pixels(arr: np.ndarray) -> str:
    """Digest of decoded pixels, independent of container format/metadata.

    Binds shape and dtype so that e.g. a 10x20 and a 20x10 image with identical bytes differ.
    """
    a = np.ascontiguousarray(arr)
    h = hashlib.sha256()
    h.update(f"{a.dtype.str}|{'x'.join(map(str, a.shape))}|".encode())
    h.update(a.tobytes())
    return h.hexdigest()


def short(digest: str, n: int = 12) -> str:
    return digest[:n]
