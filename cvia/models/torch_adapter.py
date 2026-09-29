"""Trusted *local-only* PyTorch adapters (TorchScript execution, state_dict parameter statistics).

PyTorch model files are ZIP/pickle containers. Unpickling can instantiate arbitrary Python objects and therefore
execute code chosen by whoever produced the file, so the workbench treats them as untrusted executables:

* **public mode** - never deserialised, whatever the file claims to be. The operator is asked for the ONNX export.
* **local mode**  - deserialised only when *all* of the following hold:
  1. the operator opted in with ``CVIA_ALLOW_TORCH=1`` (``settings.allow_torch``);
  2. the SHA-256 of the exact file bytes appears in the trusted-model allowlist
     (``assets/models/trusted_models.json`` or ``CVIA_TRUSTED_MODELS``);
  3. PyTorch is installed (it is an optional dependency, absent from the public image).

TorchScript archives are loaded with ``torch.jit.load(..., map_location="cpu")`` and executed with a single
intra-op thread. Plain ``state_dict`` checkpoints are read exclusively with ``torch.load(..., weights_only=True)``
(restricted unpickler: tensors and primitive containers only) and expose parameters for white-box statistics; they
contain no graph, so behavioural checks on them are reported as not assessed.

As with ONNX, the bytes are hashed and compared with the registration digest immediately before they are
deserialised, so the allow-listed digest is the digest of what is actually loaded. Runtime failures are raised as
:class:`~cvia.models.adapters.ModelExecutionError`.

Limits: TorchScript archives carry no decoder/input metadata (it is taken from the registry manifest) and no
declarative I/O signature (``interface()`` runs one zero input, i.e. it needs query access). The structure summary
lists node kinds and arity only (no attribute values), so it is a coarser graph comparison than the ONNX one;
TorchScript and ONNX exports of the same network are never compared tensor-by-tensor (exporters fold and rename
parameters differently).
"""

from __future__ import annotations

import importlib.util
import io
import json
import threading
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from cvia.config import Settings
from cvia.core.canonical import digest_json
from cvia.core.hashing import sha256_bytes
from cvia.core.schemas import ModelInfo, ModelInterface, TensorSpec
from cvia.models.adapters import (
    ModelExecutionError,
    ModelIntegrityError,
    NotAssessed,
    batch_size_for,
    infer_with,
    validate_batch,
)
from cvia.models.postprocess import InferenceConfig

PUBLIC_MODE_REFUSAL = (
    "PyTorch/TorchScript files are deserialised with Python pickle, which can execute arbitrary code while the file "
    "is loaded; they are never loaded in public mode. Supply the ONNX export of this model instead."
)
NOT_INSTALLED = "PyTorch runtime not installed in this deployment"
MAX_BATCH = 8


def torch_installed() -> bool:
    return importlib.util.find_spec("torch") is not None


def load_trusted_digests(path: Path) -> dict[str, dict]:
    """Read the trusted-model allowlist: ``{"models": [{"sha256", "file", "format", "note"}, ...]}``.

    A missing or malformed allowlist trusts nothing.
    """
    try:
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    out: dict[str, dict] = {}
    for entry in doc.get("models", []) if isinstance(doc, dict) else []:
        if isinstance(entry, dict):
            sha = str(entry.get("sha256", "")).lower()
            if len(sha) == 64 and all(c in "0123456789abcdef" for c in sha):
                out[sha] = entry
    return out


def torch_refusal_reason(settings: Settings, sha256: str, trusted: dict[str, dict]) -> str | None:
    """Why a PyTorch artifact may not be deserialised here (``None`` if it may)."""
    if settings.is_public:
        return PUBLIC_MODE_REFUSAL
    if not settings.allow_torch:
        return (
            "PyTorch deserialisation is disabled in this deployment (pickle-based files can execute code "
            "when loaded); in local mode set CVIA_ALLOW_TORCH=1 to enable the trusted adapter for allow-listed "
            "files."
        )
    if not torch_installed():
        return NOT_INSTALLED
    if sha256.lower() not in trusted:
        return (
            f"file SHA-256 {sha256[:16]}... is not in the trusted-model allowlist "
            f"({Path(settings.trusted_models_file).name}); untrusted PyTorch files are never deserialised "
            "because pickle can execute code."
        )
    return None


def _read_verified(path: Path, info: ModelInfo) -> bytes:
    try:
        data = Path(path).read_bytes()
    except OSError as e:
        raise NotAssessed(f"model file is not readable: {e}") from e
    if sha256_bytes(data) != info.sha256:
        raise ModelIntegrityError(f"model file for '{info.model_id}' changed since registration")
    return data


def _input_hw(declared_metadata: dict[str, str]) -> tuple[int, int]:
    cfg = InferenceConfig.from_model_metadata(declared_metadata)
    w, h = cfg.input_size
    return int(h), int(w)


class TorchScriptAdapter:
    """TorchScript execution for allow-listed files in trusted local mode."""

    def __init__(
        self,
        info: ModelInfo,
        path: Path,
        settings: Settings,
        trusted: dict[str, dict],
        declared_metadata: dict[str, str] | None = None,
    ):
        self.info = info
        self.path = Path(path)
        self._settings = settings
        self._trusted = trusted
        self._declared = dict(declared_metadata or {})
        self._lock = threading.RLock()
        self._module: Any = None
        self._interface: ModelInterface | None = None

    def refusal_reason(self) -> str | None:
        return torch_refusal_reason(self._settings, self.info.sha256, self._trusted)

    def _load(self) -> Any:
        with self._lock:
            if self._module is None:
                reason = self.refusal_reason()
                if reason:
                    raise NotAssessed(reason)
                data = _read_verified(self.path, self.info)
                import torch

                torch.set_num_threads(1)
                try:
                    module = torch.jit.load(io.BytesIO(data), map_location="cpu")
                except Exception as e:  # not a TorchScript archive (e.g. a pickled nn.Module) or corrupt
                    raise NotAssessed(f"file is not a loadable TorchScript archive: {e}") from e
                module.eval()
                self._module = module
            return self._module

    def run_raw(self, batch: np.ndarray) -> np.ndarray:
        module = self._load()
        import torch

        hw = _input_hw(self._declared)
        x = validate_batch(batch, hw)
        step = batch_size_for(hw, MAX_BATCH)
        outs = []
        with torch.inference_mode():
            for s in range(0, x.shape[0], step):
                try:
                    y = module(torch.from_numpy(np.ascontiguousarray(x[s : s + step])))
                    if isinstance(y, (tuple, list)):
                        y = y[0]
                    outs.append(np.asarray(y.detach().cpu().numpy()))
                except Exception as e:  # TorchScript raises torch.jit / RuntimeError variants
                    raise ModelExecutionError(f"TorchScript model failed while running: {str(e)[:400]}") from e
        return np.ascontiguousarray(np.concatenate(outs, axis=0), dtype=np.float32)

    def infer(self, img: np.ndarray, cfg: InferenceConfig) -> list[dict]:
        return infer_with(self, img, cfg)

    def interface(self) -> ModelInterface:
        """Derived by running one zero input (TorchScript files carry no I/O metadata).

        Decoder/input metadata cannot be embedded in the archive, so it is taken from the registry manifest and
        labelled as declared there (``cvia.metadata_source``).
        """
        with self._lock:
            if self._interface is None:
                module = self._load()
                import torch

                h, w = _input_hw(self._declared)
                out = self.run_raw(np.zeros((1, 3, h, w), np.float32))
                kinds = Counter(n.kind() for n in module.inlined_graph.nodes())
                meta = dict(self._declared)
                meta["cvia.metadata_source"] = "registry manifest (TorchScript archives carry no metadata)"
                self._interface = ModelInterface(
                    inputs=[TensorSpec(name="input", shape=["N", 3, h, w], dtype="float32")],
                    outputs=[
                        TensorSpec(
                            name="output", shape=["N"] + [int(d) for d in out.shape[1:]], dtype="float32"
                        )
                    ],
                    opset=None,
                    producer=f"torch {torch.__version__} (TorchScript)",
                    graph_nodes=int(sum(kinds.values())),
                    op_types=dict(sorted(kinds.items())),
                    metadata=meta,
                )
            return self._interface

    def parameters(self) -> dict[str, np.ndarray]:
        module = self._load()
        return {k: v.detach().cpu().numpy() for k, v in module.state_dict().items()}

    def graph_summary(self) -> dict:
        module = self._load()
        nodes = [
            {"op": n.kind(), "n_in": len(list(n.inputs())), "n_out": len(list(n.outputs()))}
            for n in module.inlined_graph.nodes()
        ]
        sd = module.state_dict()
        return {
            "format": "torchscript",
            "structure_sha256": digest_json({"nodes": nodes}),
            "n_nodes": len(nodes),
            "op_types": dict(sorted(Counter(n["op"] for n in nodes).items())),
            "opset": {},
            "producer": "torchscript",
            "nodes": nodes,
            "param_order": list(sd.keys()),
            "consumers": {},
            "output_producers": {},
        }

    def close(self) -> None:
        with self._lock:
            self._module = None
            self._interface = None


def _flatten_tensors(
    obj: Any, prefix: str = "", out: dict[str, np.ndarray] | None = None, depth: int = 0
) -> dict[str, np.ndarray]:
    out = {} if out is None else out
    if depth > 6:
        return out
    if hasattr(obj, "detach") and hasattr(obj, "numpy"):
        out[prefix or "tensor"] = obj.detach().cpu().numpy()
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _flatten_tensors(v, f"{prefix}.{k}" if prefix else str(k), out, depth + 1)
    return out


class StateDictAdapter:
    """Parameter statistics for a raw ``state_dict`` checkpoint (weights only; never executed)."""

    def __init__(self, info: ModelInfo, path: Path, settings: Settings, trusted: dict[str, dict]):
        self.info = info
        self.path = Path(path)
        self._settings = settings
        self._trusted = trusted

    def refusal_reason(self) -> str | None:
        return torch_refusal_reason(self._settings, self.info.sha256, self._trusted)

    def run_raw(self, batch: np.ndarray) -> np.ndarray:
        raise NotAssessed(
            "a PyTorch state_dict holds weights only and no executable graph; behavioural checks "
            "need the ONNX export (or a trusted TorchScript file) of the model"
        )

    def infer(self, img: np.ndarray, cfg: InferenceConfig) -> list[dict]:
        raise NotAssessed("a PyTorch state_dict holds weights only and no executable graph")

    def interface(self) -> ModelInterface:
        raise NotAssessed("a PyTorch state_dict declares no input/output interface")

    def parameters(self) -> dict[str, np.ndarray]:
        reason = self.refusal_reason()
        if reason:
            raise NotAssessed(reason)
        data = _read_verified(self.path, self.info)
        import torch

        try:
            obj = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
        except Exception as e:  # rejected by the restricted unpickler or corrupt
            raise NotAssessed(
                f"checkpoint could not be read with the restricted (weights-only) loader: {e}"
            ) from e
        params = _flatten_tensors(obj)
        if not params:
            raise NotAssessed("checkpoint contains no tensors")
        return params

    def graph_summary(self) -> dict:
        raise NotAssessed("a PyTorch state_dict contains no computation graph")

    def close(self) -> None:
        return None
