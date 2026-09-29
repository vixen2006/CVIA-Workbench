"""Model adapter contract shared by the ONNX and trusted TorchScript back-ends.

An *adapter* wraps one registered model artifact and exposes exactly the operations the integrity checks need,
graded by the access they require:

* ``interface()``      - declared I/O signature, opset, producer, operator histogram, metadata (artifact access);
* ``run_raw()`` / ``infer()`` - query access: feed an input batch, observe the raw output tensor (black-box);
* ``parameters()`` / ``graph_summary()`` - readable weights and graph (white-box).

When an operation is impossible for the deployment (runtime not installed, PyTorch deserialisation refused in
public mode, file not on the trusted allowlist, weights not readable for the format) the adapter raises
:class:`NotAssessed` carrying a concrete, user-facing reason. The comparison engine turns that into a
``CheckResult`` with ``status="not_assessed"`` instead of guessing a result. When the runtime accepts a model
but fails while executing it, the adapter raises :class:`ModelExecutionError`; the comparison reports that check
as ``status="error"`` with the runtime's message.

Artifact integrity is enforced at load time: adapters read the file bytes once, verify that their SHA-256
equals the digest computed when the model was registered and only then parse/execute *those same bytes*, so the
artifact that was hashed is the artifact that runs (no time-of-check/time-of-use gap).
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np

from cvia.core.schemas import ModelInfo, ModelInterface
from cvia.models.postprocess import InferenceConfig, decode, preprocess


class NotAssessed(Exception):
    """An operation that cannot be performed with the available access, runtime or trust level."""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


class ModelValidationError(ValueError):
    """A model artifact failed structural or security validation. ``code`` is machine-readable."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


class ModelIntegrityError(RuntimeError):
    """The bytes on disk no longer match the digest computed at registration."""


class ModelExecutionError(RuntimeError):
    """The runtime accepted the model but failed while executing it on an input (message from the runtime).

    Runtimes raise their own exception hierarchies (ONNX Runtime's derive directly from ``Exception``); adapters
    translate them into this type so that callers can report a failed check instead of crashing.
    """


# Upper bound on the pixels materialised per inference batch (8 images at 160x160). Larger model inputs are run
# in proportionally smaller batches so that the preprocessed batch stays below ~2.5 MB of float32.
BATCH_PIXEL_BUDGET = 8 * 160 * 160


def batch_size_for(input_hw: tuple[int, int], requested: int) -> int:
    """Largest batch size <= ``requested`` whose pixel count stays within :data:`BATCH_PIXEL_BUDGET` (min 1)."""
    h, w = int(input_hw[0]), int(input_hw[1])
    return max(1, min(int(requested), BATCH_PIXEL_BUDGET // max(1, h * w)))


@runtime_checkable
class ModelAdapter(Protocol):
    info: ModelInfo

    def run_raw(self, batch: np.ndarray) -> np.ndarray:
        """``(N, 3, H, W)`` float32 in [0, 1] -> raw output ``(N, C, G, G)`` float32.

        Raises :class:`NotAssessed` (no query access in this deployment) or :class:`ModelExecutionError`.
        """
        ...

    def infer(self, img: np.ndarray, cfg: InferenceConfig) -> list[dict]:
        """One ``HxWx3`` uint8 RGB image -> decoded detections in the image's pixel frame."""
        ...

    def interface(self) -> ModelInterface: ...

    def parameters(self) -> dict[str, np.ndarray]:
        """White-box: named parameter tensors. Raises :class:`NotAssessed` if weights are not readable."""
        ...

    def graph_summary(self) -> dict:
        """White-box: canonical structure summary (see ``onnx_adapter.graph_structure``)."""
        ...

    def close(self) -> None: ...


def validate_batch(batch: np.ndarray, expected_hw: tuple[int, int] | None) -> np.ndarray:
    """Check an input batch against the adapter contract and return it as contiguous float32."""
    if not isinstance(batch, np.ndarray) or batch.ndim != 4 or batch.shape[1] != 3:
        shape = getattr(batch, "shape", None)
        raise ValueError(f"expected an (N, 3, H, W) batch, got shape {shape}")
    if expected_hw is not None and tuple(batch.shape[2:]) != tuple(expected_hw):
        raise ValueError(f"expected spatial size {expected_hw}, got {tuple(batch.shape[2:])}")
    if batch.shape[0] == 0:
        raise ValueError("empty batch")
    return np.ascontiguousarray(batch, dtype=np.float32)


def infer_with(adapter: ModelAdapter, img: np.ndarray, cfg: InferenceConfig) -> list[dict]:
    """Shared ``infer`` implementation: preprocess -> run_raw -> decode (boxes in the original image frame)."""
    if img.ndim != 3 or img.shape[2] != 3 or img.dtype != np.uint8:
        raise ValueError(f"expected an HxWx3 uint8 RGB image, got {img.shape} {img.dtype}")
    raw = adapter.run_raw(preprocess(img, cfg))
    return decode(raw[0], cfg, image_size=(int(img.shape[1]), int(img.shape[0])))


def run_images(
    adapter: ModelAdapter, images: list[np.ndarray], cfg: InferenceConfig, batch_size: int = 8
) -> np.ndarray:
    """Run a list of ``HxWx3`` uint8 images in bounded batches; returns the stacked raw outputs (float32).

    At most ``batch_size`` preprocessed inputs are materialised at a time (160x160 -> ~0.3 MB per image); for
    larger model inputs the batch shrinks so that it stays within :data:`BATCH_PIXEL_BUDGET` pixels.
    """
    outs: list[np.ndarray] = []
    w, h = cfg.input_size
    bs = batch_size_for((h, w), batch_size)
    for start in range(0, len(images), bs):
        chunk = images[start : start + bs]
        batch = np.concatenate([preprocess(im, cfg) for im in chunk], axis=0)
        outs.append(np.asarray(adapter.run_raw(batch), dtype=np.float32))
    if not outs:
        raise ValueError("no images to run")
    return np.concatenate(outs, axis=0)


def config_for(adapter: ModelAdapter, cfg: InferenceConfig | None) -> InferenceConfig:
    """The inference configuration to decode ``adapter``'s outputs with.

    An explicit ``cfg`` wins; otherwise it is derived from the model's embedded ``cvia.decoder`` / ``cvia.input``
    metadata (defaults of the ``grid_v1`` format when absent).
    """
    if cfg is not None:
        return cfg
    try:
        meta = adapter.interface().metadata
    except NotAssessed:
        meta = {}
    return InferenceConfig.from_model_metadata(meta)
