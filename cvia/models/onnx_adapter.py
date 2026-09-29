"""ONNX model adapter: validation, sandboxed execution with ONNX Runtime, white-box graph and weight access.

ONNX is the only executable model format accepted in public mode. An ONNX file is a declarative protobuf graph
of standard operators - loading it does not execute embedded code (unlike Python pickle based PyTorch files).
The parser and the runtime are still an attack surface, so every artifact passes the checks below before a
session is created:

* the bytes parse as an ``onnx.ModelProto`` and pass ``onnx.checker.check_model``;
* only the standard operator domains ``""`` / ``"ai.onnx"`` are imported or used (recursively, including
  control-flow subgraphs); model-local functions are rejected - custom operators would require native plug-ins;
* no tensor references external data (a model must be self-contained; external paths could read other files);
* exactly one float32 NCHW image input with 3 channels and fixed spatial dimensions within the configured image
  limits, a bounded fixed batch dimension (or a symbolic one) and a bounded node count;
* in public mode the unbounded control-flow operators ``Loop`` and ``Scan`` are refused (compute exhaustion);
* a **static cost estimate** (:func:`estimate_cost`) bounds memory and compute before anything is executed:
  ONNX shape inference (with constant propagation) gives every intermediate tensor shape for one input image
  (a symbolic batch dimension counts as 1, a fixed batch as its value); the largest single tensor, the size of
  the output tensor per image (outputs of every battery input are kept for the fingerprint) and the
  multiply-accumulate count of ``Conv`` / ``ConvTranspose`` / ``MatMul`` / ``Gemm`` are compared with the
  deployment budget (:data:`PUBLIC_BUDGET`: 64 MiB per tensor, 262,144 output values per image, 1e9 MACs per run,
  every shape statically known; :data:`LOCAL_BUDGET`: 2 GiB, 16M values, 2e11 MACs, unknown shapes tolerated). A model whose intermediate shapes cannot be
  inferred (data-dependent shapes, heavy operators inside ``If`` branches) cannot be bounded and is refused in
  public mode. The estimate ignores runtime workspace and operator fusion; it is a guard against resource
  exhaustion, not a performance prediction.

Execution uses ``CPUExecutionProvider`` only, ``intra_op_num_threads = inter_op_num_threads = 1``,
``ORT_ENABLE_BASIC`` graph optimisation and no memory arena, and the session is created from the *same bytes*
whose SHA-256 was recorded at registration. Inputs are run in batches whose size is limited both by a pixel
budget and by the estimated largest activation. Runtime failures are reported as
:class:`~cvia.models.adapters.ModelExecutionError`.

White-box access (``parameters``, ``graph_summary``): ``parameters`` returns **every numeric tensor that can
influence the computation** - graph initializers (dense and sparse), ``Constant`` node values and tensor-valued
attributes of any node (e.g. the fill value of ``ConstantOfShape``), in the main graph and recursively in
control-flow subgraphs - so that a value edit cannot hide outside the initializer list. Scalar/list attributes
(``value_float``, kernel sizes, ...) are part of the structure description instead. ``graph_summary`` builds a
canonical structure description in which value names are replaced by positional tokens, so two exports of the
same architecture compare equal even if an exporter renamed intermediate tensors. Node *order* is part of the
structure: a re-ordered but equivalent graph is reported as structurally different (conservative).
"""

from __future__ import annotations

import threading
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import onnx
from onnx import AttributeProto, GraphProto, ModelProto, TensorProto, numpy_helper

from cvia.core.canonical import digest_json
from cvia.core.hashing import sha256_bytes
from cvia.core.schemas import ModelInfo, ModelInterface, TensorSpec
from cvia.models.adapters import (
    ModelExecutionError,
    ModelIntegrityError,
    ModelValidationError,
    NotAssessed,
    batch_size_for,
    infer_with,
    validate_batch,
)
from cvia.models.postprocess import InferenceConfig

ALLOWED_DOMAINS = frozenset({"", "ai.onnx"})
UNBOUNDED_CONTROL_FLOW = frozenset({"Loop", "Scan"})
MAX_NODES = 20_000
MAX_FIXED_BATCH = 64
MAX_METADATA_ENTRIES = 64
MAX_METADATA_VALUE = 4096
DEFAULT_MAX_BATCH = 8
# Activation memory allowed for one inference batch; the dynamic batch size is reduced to respect it.
ACTIVATION_BATCH_BUDGET = 64 * 1024 * 1024

# Operators whose cost dominates (multiply-accumulates are estimated for these).
MAC_OPS = frozenset({"Conv", "ConvTranspose", "MatMul", "Gemm"})
# Operators that can create large tensors from small inputs (their output shape must be bounded).
ALLOCATING_OPS = frozenset(
    {
        "ConstantOfShape",
        "Expand",
        "Tile",
        "Resize",
        "Upsample",
        "RandomNormal",
        "RandomUniform",
        "RandomNormalLike",
        "RandomUniformLike",
        "Range",
        "Pad",
        "EyeLike",
        "OneHot",
        "Einsum",
    }
)


@dataclass(frozen=True)
class ComputeBudget:
    """Static resource limits enforced before a model is executed (see module docstring)."""

    max_tensor_bytes: int
    max_output_elements: int  # per image
    max_macs: int
    require_static_shapes: bool


PUBLIC_BUDGET = ComputeBudget(
    max_tensor_bytes=64 * 1024 * 1024,
    max_output_elements=262_144,
    max_macs=1_000_000_000,
    require_static_shapes=True,
)
LOCAL_BUDGET = ComputeBudget(
    max_tensor_bytes=2 * 1024 * 1024 * 1024,
    max_output_elements=16 * 1024 * 1024,
    max_macs=200_000_000_000,
    require_static_shapes=False,
)


# ----------------------------------------------------------------------------------------------- parsing


def parse_onnx_bytes(data: bytes) -> ModelProto:
    """Parse serialized ONNX bytes (external data is never resolved)."""
    if not data:
        raise ModelValidationError("empty_file", "the model file is empty")
    try:
        model = onnx.load_model_from_string(bytes(data))
    except Exception as e:  # protobuf DecodeError and friends
        raise ModelValidationError("not_onnx", f"not a valid ONNX model (protobuf parse failed: {e})") from e
    if not model.HasField("graph") or model.ir_version <= 0:
        raise ModelValidationError("not_onnx", "not a valid ONNX model (no graph or IR version)")
    return model


def _iter_graphs(graph: GraphProto) -> Iterator[GraphProto]:
    yield graph
    for node in graph.node:
        for attr in node.attribute:
            if attr.type == AttributeProto.GRAPH:
                yield from _iter_graphs(attr.g)
            elif attr.type == AttributeProto.GRAPHS:
                for g in attr.graphs:
                    yield from _iter_graphs(g)


def _iter_nodes(graph: GraphProto) -> Iterator[onnx.NodeProto]:
    for g in _iter_graphs(graph):
        yield from g.node


def _is_external(t: TensorProto) -> bool:
    return t.data_location == TensorProto.EXTERNAL or len(t.external_data) > 0


def _external_tensors(graph: GraphProto) -> list[str]:
    bad: list[str] = []
    for g in _iter_graphs(graph):
        for t in g.initializer:
            if _is_external(t):
                bad.append(t.name or "<initializer>")
        for st in g.sparse_initializer:
            if _is_external(st.values) or _is_external(st.indices):
                bad.append(st.values.name or "<sparse initializer>")
        for node in g.node:
            for attr in node.attribute:
                tensors = [attr.t] if attr.type == AttributeProto.TENSOR else list(attr.tensors)
                if attr.type == AttributeProto.SPARSE_TENSOR:
                    tensors = [attr.sparse_tensor.values, attr.sparse_tensor.indices]
                for t in tensors:
                    if _is_external(t):
                        where = node.name or (node.output[0] if node.output else "")
                        bad.append(f"{node.op_type}:{where}")
    return bad


def _dtype_name(elem_type: int) -> str:
    try:
        return np.dtype(onnx.helper.tensor_dtype_to_np_dtype(elem_type)).name
    except (KeyError, TypeError, ValueError):  # unknown / non-numpy element types (e.g. float8)
        try:
            return TensorProto.DataType.Name(elem_type).lower()
        except ValueError:
            return f"elem_type_{elem_type}"


def _real_inputs(graph: GraphProto) -> list[onnx.ValueInfoProto]:
    init = {t.name for t in graph.initializer}
    return [vi for vi in graph.input if vi.name not in init]


def validate_onnx_model(
    model: ModelProto, *, max_input_side: int, max_input_pixels: int, public: bool
) -> dict:
    """Security, interface and resource validation (see module docstring).

    Returns the static cost estimate (:func:`estimate_cost`). Raises :class:`ModelValidationError`.
    """
    graph = model.graph
    for imp in model.opset_import:
        if imp.domain not in ALLOWED_DOMAINS:
            raise ModelValidationError(
                "custom_domain",
                f"operator set domain '{imp.domain}' is not allowed; only the standard ONNX domain is accepted "
                "(custom operators require native plug-ins and are not executed)",
            )
    if len(model.functions) > 0:
        raise ModelValidationError(
            "custom_function", "model-local functions are not accepted (they define non-standard operators)"
        )
    n_nodes = 0
    for node in _iter_nodes(graph):
        n_nodes += 1
        if node.domain not in ALLOWED_DOMAINS:
            raise ModelValidationError(
                "custom_op",
                f"node '{node.name or node.op_type}' uses operator '{node.op_type}' from custom domain "
                f"'{node.domain}'; only standard ONNX operators are accepted",
            )
        if public and node.op_type in UNBOUNDED_CONTROL_FLOW:
            raise ModelValidationError(
                "control_flow",
                f"operator '{node.op_type}' (unbounded control flow) is not accepted in public mode",
            )
    if n_nodes > MAX_NODES:
        raise ModelValidationError("too_many_nodes", f"graph has {n_nodes} nodes (limit {MAX_NODES})")
    ext = _external_tensors(graph)
    if ext:
        raise ModelValidationError(
            "external_data",
            f"{len(ext)} tensor(s) reference external data files (e.g. '{ext[0]}'); the model "
            "must be a single self-contained file",
        )
    try:
        onnx.checker.check_model(model)
    except Exception as e:  # onnx.checker.ValidationError and protobuf errors
        msg = str(e).strip().splitlines()[0] if str(e).strip() else type(e).__name__
        raise ModelValidationError("onnx_checker", f"ONNX checker rejected the model: {msg[:400]}") from e

    inputs = _real_inputs(graph)
    if len(inputs) != 1:
        raise ModelValidationError(
            "unsupported_interface", f"expected exactly one image input, found {len(inputs)} graph inputs"
        )
    vi = inputs[0]
    if not vi.type.HasField("tensor_type"):
        raise ModelValidationError("unsupported_interface", f"input '{vi.name}' is not a tensor")
    tt = vi.type.tensor_type
    if tt.elem_type != TensorProto.FLOAT:
        raise ModelValidationError(
            "unsupported_interface", f"input '{vi.name}' must be float32, got {_dtype_name(tt.elem_type)}"
        )
    dims = list(tt.shape.dim)
    if len(dims) != 4:
        raise ModelValidationError(
            "unsupported_interface", f"input '{vi.name}' must be rank-4 NCHW, got rank {len(dims)}"
        )
    if dims[0].HasField("dim_value") and not (1 <= dims[0].dim_value <= MAX_FIXED_BATCH):
        raise ModelValidationError(
            "input_too_large", f"fixed batch dimension {dims[0].dim_value} outside [1, {MAX_FIXED_BATCH}]"
        )
    if not (dims[1].HasField("dim_value") and dims[1].dim_value == 3):
        raise ModelValidationError("unsupported_interface", f"input '{vi.name}' must have 3 (RGB) channels")
    if not (dims[2].HasField("dim_value") and dims[3].HasField("dim_value")):
        raise ModelValidationError(
            "unsupported_interface", f"input '{vi.name}' must declare fixed spatial dimensions (H, W)"
        )
    h, w = int(dims[2].dim_value), int(dims[3].dim_value)
    if h <= 0 or w <= 0:
        raise ModelValidationError("unsupported_interface", f"invalid input spatial size {h}x{w}")
    if h > max_input_side or w > max_input_side or h * w > max_input_pixels:
        raise ModelValidationError(
            "input_too_large",
            f"declared input {h}x{w} exceeds the limit ({max_input_side}px side, {max_input_pixels} pixels)",
        )
    if len(graph.output) < 1:
        raise ModelValidationError("unsupported_interface", "the graph declares no outputs")
    cost = estimate_cost(model)
    check_budget(cost, PUBLIC_BUDGET if public else LOCAL_BUDGET, public=public)
    return cost


# ----------------------------------------------------------------------------------------------- cost estimate


def _itemsize(elem_type: int) -> int:
    try:
        return int(np.dtype(onnx.helper.tensor_dtype_to_np_dtype(elem_type)).itemsize)
    except (KeyError, TypeError, ValueError):
        return 4


def estimate_cost(model: ModelProto) -> dict:
    """Static per-run resource estimate from ONNX shape inference (see module docstring).

    Returns ``{"inferred", "batch", "max_tensor_bytes", "max_tensor", "output_elements_per_image", "macs",
    "unknown", "n_unknown"}`` (``output_elements_per_image`` is None when the output shape is unknown) where
    ``unknown`` lists (up to 10) outputs of compute-heavy or allocating operators - or of any main-graph node -
    whose shape could not be determined statically, and ``batch`` is the batch size the estimate assumes (the
    fixed batch dimension, or 1 for a symbolic one).
    """
    inputs = _real_inputs(model.graph)
    batch_symbol: str | None = None
    batch = 1
    if inputs and inputs[0].type.HasField("tensor_type"):
        dims = inputs[0].type.tensor_type.shape.dim
        if dims and dims[0].HasField("dim_param"):
            batch_symbol = dims[0].dim_param
        elif dims and dims[0].HasField("dim_value") and dims[0].dim_value > 0:
            batch = int(dims[0].dim_value)
    try:
        inferred = onnx.shape_inference.infer_shapes(
            model, check_type=False, strict_mode=False, data_prop=True
        )
        ok = True
    except Exception:  # noqa: BLE001 - onnx raises several error types; an uninferable model is simply unbounded
        inferred, ok = model, False

    shapes: dict[str, tuple[list[int] | None, int]] = {}

    def record(vi: onnx.ValueInfoProto) -> None:
        if not vi.type.HasField("tensor_type"):
            return
        tt = vi.type.tensor_type
        if not tt.HasField("shape"):
            shapes[vi.name] = (None, _itemsize(tt.elem_type))
            return
        dims: list[int] | None = []
        for d in tt.shape.dim:
            if d.HasField("dim_value") and d.dim_value >= 0:
                dims.append(int(d.dim_value))  # type: ignore[union-attr]
            elif d.HasField("dim_param") and batch_symbol is not None and d.dim_param == batch_symbol:
                dims.append(1)  # type: ignore[union-attr]
            else:
                dims = None
                break
        shapes[vi.name] = (dims, _itemsize(tt.elem_type))

    g = inferred.graph
    for vi in list(g.input) + list(g.value_info) + list(g.output):
        record(vi)
    for t in g.initializer:
        shapes[t.name] = ([int(d) for d in t.dims], _itemsize(t.data_type))

    def shape(name: str) -> list[int] | None:
        return shapes.get(name, (None, 4))[0]

    max_bytes, max_name, macs = 0, "", 0
    unknown: list[str] = []
    for node in g.node:
        for out in node.output:
            if not out:
                continue
            dims, size = shapes.get(out, (None, 4))
            if dims is None:
                unknown.append(f"{node.op_type}:{out}")
                continue
            nbytes = int(np.prod(dims, dtype=np.float64)) * size
            if nbytes > max_bytes:
                max_bytes, max_name = nbytes, f"{node.op_type}:{out}"
        if node.op_type in MAC_OPS:
            m = _node_macs(node, shape)
            if m is None:
                if not any(u.endswith(f":{node.output[0]}") for u in unknown):
                    unknown.append(f"{node.op_type}:{node.output[0]}")
            else:
                macs += m
    for sub in list(_iter_graphs(model.graph))[1:]:  # control-flow bodies are not shape-inferred here
        for node in sub.node:
            if node.op_type in MAC_OPS or node.op_type in ALLOCATING_OPS:
                unknown.append(f"{node.op_type} inside a control-flow subgraph")
    out_dims = shape(g.output[0].name) if len(g.output) else None
    # (an output of unknown shape is already listed in ``unknown`` through the node that produces it)
    out_elems = None if out_dims is None else int(np.prod(out_dims, dtype=np.float64)) // max(1, batch)
    return {
        "inferred": ok,
        "batch": batch,
        "max_tensor_bytes": int(max_bytes),
        "max_tensor": max_name,
        "output_elements_per_image": out_elems,
        "macs": int(macs),
        "unknown": unknown[:10],
        "n_unknown": len(unknown),
    }


def _node_macs(node: onnx.NodeProto, shape) -> int | None:
    """Multiply-accumulates of one Conv / ConvTranspose / MatMul / Gemm node (None if shapes are unknown)."""
    out = shape(node.output[0]) if node.output else None
    if out is None or len(node.input) < 2:
        return None
    a, w = shape(node.input[0]), shape(node.input[1])
    n_out = int(np.prod(out, dtype=np.float64))
    if node.op_type == "Conv":
        if w is None or len(w) < 2:
            return None
        return n_out * int(np.prod(w[1:], dtype=np.float64))  # (C_in / group) * prod(kernel) per output value
    if node.op_type == "ConvTranspose":
        if w is None or a is None or len(w) < 2:
            return None
        return int(np.prod(a, dtype=np.float64)) * int(np.prod(w[1:], dtype=np.float64))
    if node.op_type == "MatMul":
        return None if a is None or not a else n_out * int(a[-1])
    if node.op_type == "Gemm":
        if a is None or len(a) != 2:
            return None
        trans_a = any(at.name == "transA" and at.i for at in node.attribute)
        return n_out * int(a[0] if trans_a else a[1])
    return None


def check_budget(cost: dict, budget: ComputeBudget, *, public: bool) -> None:
    """Raise :class:`ModelValidationError` (``resource_limit``) if the estimate exceeds ``budget``."""
    where = "public" if public else "local"
    if budget.require_static_shapes and (not cost["inferred"] or cost["n_unknown"]):
        example = ", ".join(cost["unknown"][:3]) or "shape inference failed"
        raise ModelValidationError(
            "resource_limit",
            f"the memory and compute of this model cannot be bounded statically ({cost['n_unknown']} tensor(s) "
            f"with shapes that depend on runtime data, e.g. {example}); such models are not executed in "
            f"{where} mode",
        )
    if cost["max_tensor_bytes"] > budget.max_tensor_bytes:
        raise ModelValidationError(
            "resource_limit",
            f"the largest intermediate tensor ({cost['max_tensor']}) needs {cost['max_tensor_bytes'] / 2**20:.0f} "
            f"MiB per run (batch {cost['batch']}); the {where}-mode limit is {budget.max_tensor_bytes / 2**20:.0f} MiB",
        )
    out_elems = cost.get("output_elements_per_image")
    if out_elems is not None and out_elems > budget.max_output_elements:
        raise ModelValidationError(
            "resource_limit",
            f"the model output has {out_elems} values per image; the {where}-mode limit is "
            f"{budget.max_output_elements} (outputs for every battery input are kept for comparison)",
        )
    if cost["macs"] > budget.max_macs:
        raise ModelValidationError(
            "resource_limit",
            f"the model needs about {cost['macs'] / 1e9:.2f} G multiply-accumulates per run (batch "
            f"{cost['batch']}); the {where}-mode limit is {budget.max_macs / 1e9:.2f} G",
        )


# ----------------------------------------------------------------------------------------------- inspection


def _spec(vi: onnx.ValueInfoProto) -> TensorSpec:
    shape: list[int | str | None] = []
    dtype = "unknown"
    if vi.type.HasField("tensor_type"):
        tt = vi.type.tensor_type
        dtype = _dtype_name(tt.elem_type)
        for d in tt.shape.dim:
            if d.HasField("dim_value"):
                shape.append(int(d.dim_value))
            elif d.HasField("dim_param"):
                shape.append(str(d.dim_param))
            else:
                shape.append(None)
    return TensorSpec(name=vi.name, shape=shape, dtype=dtype)


def onnx_interface(model: ModelProto) -> ModelInterface:
    graph = model.graph
    opset = None
    for imp in model.opset_import:
        if imp.domain in ALLOWED_DOMAINS:
            opset = int(imp.version)
    ops = Counter(n.op_type for n in _iter_nodes(graph))
    meta = {}
    for p in list(model.metadata_props)[:MAX_METADATA_ENTRIES]:
        meta[str(p.key)[:128]] = str(p.value)[:MAX_METADATA_VALUE]
    producer = " ".join(s for s in (model.producer_name, model.producer_version) if s) or None
    return ModelInterface(
        inputs=[_spec(vi) for vi in _real_inputs(graph)],
        outputs=[_spec(vo) for vo in graph.output],
        opset=opset,
        producer=producer,
        graph_nodes=int(sum(ops.values())),
        op_types=dict(sorted(ops.items())),
        metadata=meta,
    )


def constant_key(output_name: str) -> str:
    return f"{output_name} (Constant)"


def _node_label(node: onnx.NodeProto, idx: int) -> str:
    return f"{node.op_type}:{node.output[0] if node.output and node.output[0] else node.name or idx}"


def attribute_tensor_keys(prefix: str, node: onnx.NodeProto, idx: int, attr: AttributeProto) -> list[str]:
    """Stable parameter keys for the tensor(s) held by one tensor-valued node attribute.

    A top-level ``Constant`` node's ``value`` keeps the short key ``"<output> (Constant)"``; every other tensor
    attribute is keyed ``"<prefix><op_type>:<first output>.<attribute> (attribute)"`` (``[i]`` for TENSORS,
    ``.values`` / ``.indices`` for sparse tensors).
    """
    if (
        not prefix
        and node.op_type == "Constant"
        and attr.name == "value"
        and node.output
        and attr.type == AttributeProto.TENSOR
    ):
        return [constant_key(node.output[0])]
    base = f"{prefix}{_node_label(node, idx)}.{attr.name}"
    if attr.type == AttributeProto.TENSOR:
        return [f"{base} (attribute)"]
    if attr.type == AttributeProto.TENSORS:
        return [f"{base}[{i}] (attribute)" for i in range(len(attr.tensors))]
    if attr.type == AttributeProto.SPARSE_TENSOR:
        return [f"{base}.values (attribute)", f"{base}.indices (attribute)"]
    return []


def _attribute_arrays(attr: AttributeProto) -> list[np.ndarray]:
    if attr.type == AttributeProto.TENSOR:
        return [numpy_helper.to_array(attr.t)]
    if attr.type == AttributeProto.TENSORS:
        return [numpy_helper.to_array(t) for t in attr.tensors]
    if attr.type == AttributeProto.SPARSE_TENSOR:
        return [
            numpy_helper.to_array(attr.sparse_tensor.values),
            numpy_helper.to_array(attr.sparse_tensor.indices),
        ]
    return []


def _iter_graphs_prefixed(graph: GraphProto, prefix: str = "") -> Iterator[tuple[str, GraphProto]]:
    """(key prefix, graph) for the main graph ("") and, recursively, every control-flow subgraph."""
    yield prefix, graph
    for idx, node in enumerate(graph.node):
        for attr in node.attribute:
            if attr.type == AttributeProto.GRAPH:
                yield from _iter_graphs_prefixed(attr.g, f"{prefix}{_node_label(node, idx)}/{attr.name}/")
            elif attr.type == AttributeProto.GRAPHS:
                for i, sub in enumerate(attr.graphs):
                    yield from _iter_graphs_prefixed(
                        sub, f"{prefix}{_node_label(node, idx)}/{attr.name}[{i}]/"
                    )


def onnx_parameters(model: ModelProto) -> dict[str, np.ndarray]:
    """Every numeric tensor that can influence the computation (see module docstring), keyed stably.

    Main-graph initializers keep their names; sparse initializers contribute ``"<name> (sparse values)"`` and
    ``"<name> (sparse indices)"``; tensor attributes use :func:`attribute_tensor_keys`; tensors of control-flow
    subgraphs are prefixed with the path of the node and attribute that holds the subgraph.
    """
    out: dict[str, np.ndarray] = {}

    def add(key: str, arr: np.ndarray) -> None:
        if arr.dtype.kind in "fiub":
            out[key] = arr

    for prefix, g in _iter_graphs_prefixed(model.graph):
        for t in g.initializer:
            add(prefix + t.name, numpy_helper.to_array(t))
        for st in g.sparse_initializer:
            name = st.values.name or "sparse"
            add(f"{prefix}{name} (sparse values)", numpy_helper.to_array(st.values))
            add(f"{prefix}{name} (sparse indices)", numpy_helper.to_array(st.indices))
        for idx, node in enumerate(g.node):
            for attr in node.attribute:
                for key, arr in zip(attribute_tensor_keys(prefix, node, idx, attr), _attribute_arrays(attr)):
                    add(key, arr)
    return out


def onnx_param_count(model: ModelProto) -> int:
    total = 0
    for t in model.graph.initializer:
        n = 1
        for d in t.dims:
            n *= int(d)
        total += n
    return total


def _attr_repr(attr: AttributeProto) -> Any:
    t = attr.type
    if t == AttributeProto.TENSOR:
        return {"tensor": _dtype_name(attr.t.data_type), "shape": [int(d) for d in attr.t.dims]}
    if t == AttributeProto.TENSORS:
        return [{"tensor": _dtype_name(x.data_type), "shape": [int(d) for d in x.dims]} for x in attr.tensors]
    if t == AttributeProto.SPARSE_TENSOR:
        return {"sparse_tensor": [int(d) for d in attr.sparse_tensor.dims]}
    if t == AttributeProto.GRAPH:
        return {"graph": _structure(attr.g)["digest"]}
    if t == AttributeProto.GRAPHS:
        return [{"graph": _structure(g)["digest"]} for g in attr.graphs]
    if t == AttributeProto.STRING:
        return attr.s.decode("utf-8", errors="replace")
    if t == AttributeProto.STRINGS:
        return [s.decode("utf-8", errors="replace") for s in attr.strings]
    if t == AttributeProto.FLOAT:
        return float(attr.f)
    if t == AttributeProto.FLOATS:
        return [float(v) for v in attr.floats]
    if t == AttributeProto.INT:
        return int(attr.i)
    if t == AttributeProto.INTS:
        return [int(v) for v in attr.ints]
    return {"attr_type": int(t)}


def _structure(graph: GraphProto) -> dict:
    init = {t.name: t for t in graph.initializer}
    tokens: dict[str, str] = {}
    for i, vi in enumerate(_real_inputs(graph)):
        tokens[vi.name] = f"input{i}"
    param_order: list[str] = []
    consumers: dict[str, list[dict]] = {}
    nodes: list[dict] = []
    for idx, node in enumerate(graph.node):
        ins: list[str] = []
        for slot, name in enumerate(node.input):
            if name == "":
                ins.append("")
                continue
            if name in init:
                if name not in tokens:
                    t = init[name]
                    tokens[name] = (
                        f"param{len(param_order)}:{_dtype_name(t.data_type)}:{list(map(int, t.dims))}"
                    )
                    param_order.append(name)
                consumers.setdefault(name, []).append({"node": idx, "op_type": node.op_type, "slot": slot})
            ins.append(tokens.get(name, "outer"))  # "outer": captured from an enclosing graph scope
        for attr in node.attribute:  # tensor-valued attributes (incl. Constant values), in node order
            param_order.extend(attribute_tensor_keys("", node, idx, attr))
        for j, out in enumerate(node.output):
            tokens[out] = f"n{idx}.{j}"
        attrs = {a.name: _attr_repr(a) for a in sorted(node.attribute, key=lambda a: a.name)}
        nodes.append(
            {
                "op": node.op_type,
                "domain": node.domain or "",
                "in": ins,
                "n_out": len(node.output),
                "attrs": attrs,
            }
        )
    param_order.extend(t.name for t in graph.initializer if t.name not in tokens)  # unused initializers last
    outputs = [tokens.get(o.name, "passthrough") for o in graph.output]
    body = {"nodes": nodes, "outputs": outputs}
    return {
        "digest": digest_json(body),
        "nodes": nodes,
        "outputs": outputs,
        "param_order": param_order,
        "consumers": consumers,
    }


def graph_structure(model: ModelProto) -> dict:
    """Canonical, name-independent structure summary used for white-box graph comparison.

    Returns ``{"format", "structure_sha256", "n_nodes", "op_types", "opset", "producer", "nodes",
    "param_order", "consumers", "output_producers"}``. ``nodes`` carries positional tokens instead of tensor
    names; ``param_order`` lists parameter keys (as in :func:`onnx_parameters`) in order of first use, which
    allows parameters to be matched by graph position when names differ; ``output_producers`` maps each graph
    output to the index of the node that produces it.
    """
    graph = model.graph
    s = _structure(graph)
    producers: dict[str, int] = {}
    for idx, node in enumerate(graph.node):
        for out in node.output:
            producers[out] = idx
    return {
        "format": "onnx",
        "structure_sha256": s["digest"],
        "n_nodes": len(graph.node),
        "op_types": dict(sorted(Counter(n.op_type for n in graph.node).items())),
        "opset": {imp.domain or "ai.onnx": int(imp.version) for imp in model.opset_import},
        "producer": " ".join(x for x in (model.producer_name, model.producer_version) if x),
        "nodes": s["nodes"],
        "param_order": s["param_order"],
        "consumers": s["consumers"],
        "output_producers": {o.name: producers.get(o.name) for o in graph.output},
    }


def inspect_onnx_bytes(
    data: bytes, *, max_input_side: int, max_input_pixels: int, public: bool
) -> tuple[ModelProto, ModelInterface, int]:
    """Parse + validate; returns (model, interface, parameter count)."""
    model = parse_onnx_bytes(data)
    validate_onnx_model(
        model, max_input_side=max_input_side, max_input_pixels=max_input_pixels, public=public
    )
    return model, onnx_interface(model), onnx_param_count(model)


# ----------------------------------------------------------------------------------------------- runtime


def create_session(data: bytes):
    """ONNX Runtime session with the deployment's resource policy (CPU EP, 1 thread, basic optimisation)."""
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    so.enable_cpu_mem_arena = False
    so.log_severity_level = 3
    return ort.InferenceSession(bytes(data), sess_options=so, providers=["CPUExecutionProvider"])


class OnnxAdapter:
    """Lazy ONNX adapter. Nothing is parsed or allocated until the first call that needs it."""

    def __init__(
        self,
        info: ModelInfo,
        path: Path,
        *,
        public: bool,
        max_input_side: int,
        max_input_pixels: int,
        max_batch: int = DEFAULT_MAX_BATCH,
    ):
        self.info = info
        self.path = Path(path)
        self._public = public
        self._max_side = int(max_input_side)
        self._max_pixels = int(max_input_pixels)
        self._max_batch = max(1, int(max_batch))
        self._lock = threading.RLock()
        self._model: ModelProto | None = None
        self._bytes: bytes | None = None
        self._session = None
        self._interface: ModelInterface | None = None
        self._structure: dict | None = None
        self._input_name = ""
        self._output_name = ""
        self._input_hw: tuple[int, int] | None = None
        self._fixed_batch: int | None = None
        self._cost: dict | None = None
        self._run_batch = self._max_batch

    # -- loading ---------------------------------------------------------------------------------------

    def _load_model(self) -> ModelProto:
        with self._lock:
            if self._model is None:
                try:
                    data = self.path.read_bytes()
                except OSError as e:
                    raise NotAssessed(f"model file is not readable: {e}") from e
                digest = sha256_bytes(data)
                if digest != self.info.sha256:
                    raise ModelIntegrityError(
                        f"model file for '{self.info.model_id}' changed since registration "
                        f"(registered {self.info.sha256[:16]}..., now {digest[:16]}...)"
                    )
                model = parse_onnx_bytes(data)
                cost = validate_onnx_model(
                    model,
                    max_input_side=self._max_side,
                    max_input_pixels=self._max_pixels,
                    public=self._public,
                )
                vi = _real_inputs(model.graph)[0]
                dims = vi.type.tensor_type.shape.dim
                self._input_name = vi.name
                self._input_hw = (int(dims[2].dim_value), int(dims[3].dim_value))
                self._fixed_batch = int(dims[0].dim_value) if dims[0].HasField("dim_value") else None
                self._output_name = model.graph.output[0].name
                self._cost = cost
                # dynamic batch: bounded by the pixel budget and by the estimated largest activation per image
                per_image = max(1, int(cost["max_tensor_bytes"]) // max(1, int(cost["batch"])))
                self._run_batch = max(
                    1,
                    min(
                        batch_size_for(self._input_hw, self._max_batch), ACTIVATION_BATCH_BUDGET // per_image
                    ),
                )
                self._model = model
                self._bytes = data
            return self._model

    def _get_session(self):
        with self._lock:
            if self._session is None:
                self._load_model()
                data = self._bytes
                if data is None:  # bytes were released after an earlier session was closed
                    data = self.path.read_bytes()
                    if sha256_bytes(data) != self.info.sha256:
                        raise ModelIntegrityError(
                            f"model file for '{self.info.model_id}' changed since registration"
                        )
                try:
                    self._session = create_session(data)
                except Exception as e:  # onnxruntime raises its own exception types
                    raise ModelExecutionError(
                        f"ONNX Runtime could not create a session for this model: {str(e)[:400]}"
                    ) from e
                self._bytes = None  # the session owns its copy; do not hold the file twice
            return self._session

    # -- adapter protocol ------------------------------------------------------------------------------

    @property
    def input_hw(self) -> tuple[int, int]:
        self._load_model()
        assert self._input_hw is not None
        return self._input_hw

    def run_raw(self, batch: np.ndarray) -> np.ndarray:
        sess = self._get_session()
        x = validate_batch(batch, self._input_hw)
        outs: list[np.ndarray] = []
        step = self._fixed_batch if self._fixed_batch is not None else self._run_batch
        for s in range(0, x.shape[0], step):
            chunk = x[s : s + step]
            n = chunk.shape[0]
            if (
                self._fixed_batch is not None and n < step
            ):  # pad a fixed-size batch; padded rows are discarded
                chunk = np.concatenate([chunk, np.zeros((step - n,) + chunk.shape[1:], np.float32)], axis=0)
            try:
                y = sess.run([self._output_name], {self._input_name: chunk})[0]
            except Exception as e:  # onnxruntime raises its own exception types
                raise ModelExecutionError(
                    f"ONNX Runtime failed while running the model: {str(e)[:400]}"
                ) from e
            y = np.asarray(y)
            if y.ndim < 1 or y.shape[0] < n:
                raise ModelExecutionError(
                    f"model output {self._output_name!r} has shape {tuple(y.shape)}; expected a leading batch "
                    f"dimension of at least {n}"
                )
            outs.append(y[:n])
        return np.ascontiguousarray(np.concatenate(outs, axis=0), dtype=np.float32)

    def infer(self, img: np.ndarray, cfg: InferenceConfig) -> list[dict]:
        return infer_with(self, img, cfg)

    def interface(self) -> ModelInterface:
        with self._lock:
            if self._interface is None:
                self._interface = onnx_interface(self._load_model())
            return self._interface

    def parameters(self) -> dict[str, np.ndarray]:
        return onnx_parameters(self._load_model())

    def graph_summary(self) -> dict:
        """:func:`graph_structure` plus the static cost estimate (``"cost"``, see :func:`estimate_cost`)."""
        with self._lock:
            if self._structure is None:
                self._structure = {**graph_structure(self._load_model()), "cost": dict(self._cost or {})}
            return self._structure

    def model_proto(self) -> ModelProto:
        return self._load_model()

    def close(self) -> None:
        with self._lock:
            self._session = None
            self._model = None
            self._bytes = None
            self._structure = None
