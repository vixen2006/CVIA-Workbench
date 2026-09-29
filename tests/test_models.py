"""Tests for cvia.models: registry, adapters, battery, fingerprint, trigger probe and comparison.

Most tests use tiny grid_v1 detectors built in-test with ``onnx.helper`` (same I/O convention as the bundled
models: input ``images`` (N,3,160,160), output ``preds`` (N,9,10,10), ``cvia.decoder`` / ``cvia.input`` metadata).
One variant carries a hand-built, structure-sensitive backdoor branch (a matched filter for a checker pattern that
adds a large 'building' logit in the grid cell containing it), which gives the trigger probe a known ground truth.
Tests against the real bundled models are skipped when those files have not been generated.
"""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, numpy_helper

from cvia.config import get_settings, reset_settings_cache
from cvia.core.artifacts import ArtifactStore
from cvia.core.hashing import sha256_file
from cvia.core.imageio import load_rgb, to_png_bytes
from cvia.core.schemas import CandidateTrigger
from cvia.models.adapters import ModelAdapter, NotAssessed
from cvia.models.battery import BatteryIntegrityError, load_battery
from cvia.models.compare import CompareParams, compare_models, result_digest
from cvia.models.fingerprint import behavioural_fingerprint, compare_fingerprints, quantise
from cvia.models.onnx_adapter import parse_onnx_bytes, validate_onnx_model
from cvia.models.postprocess import DEFAULT_DECODER, DEFAULT_INPUT, InferenceConfig
from cvia.models.registry import MANIFEST_SCHEMA, ModelRegistry, ModelUploadError, detect_format
from cvia.models.torch_adapter import NOT_INSTALLED, TorchScriptAdapter, torch_installed
from cvia.models.trigger_probe import ProbeParams, mcnemar_one_sided, run_trigger_probe, shuffled_control

ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / "assets"
REAL_MODELS = ASSETS / "models"
CFG = InferenceConfig(max_detections=100)  # synthetic detectors fire in many cells; keep all of them
FAST = ProbeParams(max_sites=16)  # fewer probe sites for the synthetic tests (effects are large)


# ============================================================================================ synthetic models


def checker_trigger(size: int = 8) -> np.ndarray:
    c1, c2 = np.array([236, 36, 196], np.uint8), np.array([250, 226, 30], np.uint8)
    yy, xx = np.mgrid[0:size, 0:size]
    return np.where((((yy // 2) + (xx // 2)) % 2 == 0)[..., None], c1, c2).astype(np.uint8)


def make_detector(
    seed: int = 0,
    *,
    version: str = "1.0",
    producer: str = "cvia-test",
    bias_edit: tuple[int, float] | None = None,
    backdoor: np.ndarray | None = None,
    gain: float = 20.0,
    custom_domain: bool = False,
    input_hw: tuple[int, int] = (160, 160),
    opset: int = 17,
) -> onnx.ModelProto:
    rng = np.random.default_rng(seed)
    w1 = rng.normal(0, 0.5, (8, 3, 4, 4)).astype(np.float32)
    b1 = rng.normal(0, 0.1, 8).astype(np.float32)
    w2 = np.zeros((9, 8, 4, 4), np.float32)
    w2[5:] = rng.normal(0, 0.3, (4, 8, 4, 4))
    b2 = np.zeros(9, np.float32)
    b2[0] = 4.0  # objectness: every cell is a candidate; class logits depend on image content
    b2[5:] = rng.normal(0, 0.2, 4)
    if bias_edit is not None:
        b2[bias_edit[0]] += np.float32(bias_edit[1])
    inits = [
        numpy_helper.from_array(w1, "body.weight"),
        numpy_helper.from_array(b1, "body.bias"),
        numpy_helper.from_array(w2, "head.weight"),
        numpy_helper.from_array(b2, "head.bias"),
    ]
    head_out = "base" if backdoor is not None else "preds"
    nodes = [
        helper.make_node(
            "Conv",
            ["images", "body.weight", "body.bias"],
            ["h1"],
            kernel_shape=[4, 4],
            strides=[4, 4],
            name="body_conv",
        ),
        helper.make_node("Relu", ["h1"], ["h2"], name="body_relu"),
        helper.make_node(
            "Conv",
            ["h2", "head.weight", "head.bias"],
            [head_out],
            kernel_shape=[4, 4],
            strides=[4, 4],
            name="head_conv",
        ),
    ]
    if backdoor is not None:
        k = backdoor.astype(np.float32) / 255.0
        k = (k - k.mean()).transpose(2, 0, 1)[None].astype(np.float32)  # zero-mean matched filter (1,3,h,w)
        th, tw = backdoor.shape[:2]
        pt, pl = (th - 1) // 2, (tw - 1) // 2
        sel = np.zeros((9, 1, 1, 1), np.float32)
        sel[7, 0, 0, 0] = gain  # channel 7 = class logit 'building'
        inits += [
            numpy_helper.from_array(k, "trig.weight"),
            numpy_helper.from_array(np.array([-0.5 * float((k * k).sum())], np.float32), "trig.bias"),
            numpy_helper.from_array(sel, "sel.weight"),
        ]
        nodes += [
            helper.make_node(
                "Conv",
                ["images", "trig.weight", "trig.bias"],
                ["t1"],
                kernel_shape=[th, tw],
                pads=[pt, pl, th - 1 - pt, tw - 1 - pl],
                name="trig_conv",
            ),
            helper.make_node("Relu", ["t1"], ["t2"]),
            helper.make_node("MaxPool", ["t2"], ["t3"], kernel_shape=[16, 16], strides=[16, 16]),
            helper.make_node("Conv", ["t3", "sel.weight"], ["t4"], kernel_shape=[1, 1]),
            helper.make_node("Add", ["base", "t4"], ["preds"]),
        ]
    if custom_domain:
        nodes.append(helper.make_node("Mystery", ["preds"], ["preds2"], domain="com.example.custom"))
    h, w = input_hw
    out_name = "preds2" if custom_domain else "preds"
    graph = helper.make_graph(
        nodes,
        "synthetic_detector",
        [helper.make_tensor_value_info("images", TensorProto.FLOAT, ["N", 3, h, w])],
        [helper.make_tensor_value_info(out_name, TensorProto.FLOAT, ["N", 9, h // 16, w // 16])],
        initializer=inits,
    )
    opsets = [helper.make_opsetid("", opset)]
    if custom_domain:
        opsets.append(helper.make_opsetid("com.example.custom", 1))
    model = helper.make_model(graph, opset_imports=opsets, producer_name=producer, producer_version="1")
    model.ir_version = 8
    for key, val in {
        "cvia.decoder": json.dumps(DEFAULT_DECODER, sort_keys=True),
        "cvia.input": json.dumps(DEFAULT_INPUT, sort_keys=True),
        "cvia.version": version,
    }.items():
        e = model.metadata_props.add()
        e.key, e.value = key, val
    return model


def write_registry(
    tmp_path: Path,
    models: dict[str, onnx.ModelProto],
    approved: tuple[str, ...] = ("ref",),
    access: dict[str, str] | None = None,
    extra: list[dict] | None = None,
) -> Path:
    mdir = tmp_path / "models"
    mdir.mkdir(parents=True, exist_ok=True)
    entries = []
    for mid, m in models.items():
        f = mdir / f"{mid}.onnx"
        onnx.save(m, str(f))
        entries.append(
            {
                "model_id": mid,
                "name": mid,
                "version": "1.0",
                "file": f.name,
                "format": "onnx",
                "approved": mid in approved,
                "access_level": (access or {}).get(mid, "white_box"),
                "sha256": sha256_file(f),
                "description": "synthetic test model",
            }
        )
    entries += extra or []
    (mdir / "models.json").write_text(
        json.dumps({"schema": MANIFEST_SCHEMA, "models": entries}), encoding="utf-8"
    )
    return mdir / "models.json"


@pytest.fixture(scope="module")
def battery():
    return load_battery(ASSETS)


@pytest.fixture()
def synth_registry(tmp_path):
    trig = checker_trigger()
    manifest = write_registry(
        tmp_path,
        {
            "ref": make_detector(0),
            "reexport": make_detector(0, version="1.0-reexport", producer="onnx-reexport"),
            "tampered": make_detector(0, bias_edit=(5, -3.0)),
            "other": make_detector(1),
            "backdoored": make_detector(0, backdoor=trig),
        },
    )
    return ModelRegistry(manifest_path=manifest)


def check(res, check_id):
    return next(c for c in res.checks if c.check_id == check_id)


def mini_battery(battery, n_ref: int = 3, n_other: int = 1):
    """A verified subset of the battery (same id/digest label) that keeps synthetic comparisons fast."""
    from cvia.models.battery import Battery

    refs = battery.reference_scenes()[:n_ref]
    others = [it for it in battery.items if it.category != "reference scene"][:n_other]
    return Battery(
        battery_id=battery.battery_id,
        digest=battery.digest,
        image_size=battery.image_size,
        items=refs + others,
        root=battery.root,
    )


def _rewire_output(m: onnx.ModelProto) -> onnx.ModelProto:
    for n in m.graph.node:
        if n.output and n.output[0] == "preds":
            n.output[0] = "base"
    return m


def with_if_branch_bias(value: float) -> onnx.ModelProto:
    """Detector whose output passes through an If node; the then-branch adds a bias held in a SUBGRAPH initializer."""
    m = _rewire_output(make_detector(0))
    then_g = helper.make_graph(
        [helper.make_node("Add", ["base", "sub.bias"], ["t_out"])],
        "then",
        [],
        [helper.make_tensor_value_info("t_out", TensorProto.FLOAT, None)],
        initializer=[numpy_helper.from_array(np.full((1, 9, 1, 1), value, np.float32), "sub.bias")],
    )
    else_g = helper.make_graph(
        [helper.make_node("Identity", ["base"], ["e_out"])],
        "else",
        [],
        [helper.make_tensor_value_info("e_out", TensorProto.FLOAT, None)],
    )
    m.graph.initializer.append(numpy_helper.from_array(np.array(True), "cond"))
    m.graph.node.append(helper.make_node("If", ["cond"], ["preds"], then_branch=then_g, else_branch=else_g))
    return m


def with_constant_of_shape(fill: float) -> onnx.ModelProto:
    """Detector whose output adds a ConstantOfShape tensor: the fill value lives in a node ATTRIBUTE."""
    m = _rewire_output(make_detector(0))
    m.graph.initializer.append(numpy_helper.from_array(np.array([1, 9, 10, 10], np.int64), "shp"))
    m.graph.node.append(
        helper.make_node(
            "ConstantOfShape", ["shp"], ["fill"], value=numpy_helper.from_array(np.array([fill], np.float32))
        )
    )
    m.graph.node.append(helper.make_node("Add", ["base", "fill"], ["preds"]))
    return m


def classifier_like() -> onnx.ModelProto:
    """A valid, executable ONNX model whose output is not a grid_v1 detection tensor."""
    g = helper.make_graph(
        [
            helper.make_node("GlobalAveragePool", ["images"], ["p"]),
            helper.make_node("Flatten", ["p"], ["preds"]),
        ],
        "cls",
        [helper.make_tensor_value_info("images", TensorProto.FLOAT, ["N", 3, 160, 160])],
        [helper.make_tensor_value_info("preds", TensorProto.FLOAT, ["N", 3])],
    )
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)])
    m.ir_version = 8
    return m


def runtime_failing() -> onnx.ModelProto:
    """Passes the ONNX checker but fails in ONNX Runtime (900 values cannot be reshaped to (-1, 7))."""
    m = _rewire_output(make_detector(0))
    m.graph.initializer.append(numpy_helper.from_array(np.array([-1, 7], np.int64), "bad_shape"))
    m.graph.node.append(helper.make_node("Reshape", ["base", "bad_shape"], ["preds"]))
    return m


# ============================================================================================ registry


def test_registry_lists_models_with_computed_digests(synth_registry):
    infos = {i.model_id: i for i in synth_registry.list()}
    assert set(infos) == {"ref", "reexport", "tampered", "other", "backdoored"}
    for mid, info in infos.items():
        assert info.sha256 == sha256_file(synth_registry.path(mid))
        assert info.format == "onnx" and info.trusted_for_execution
        assert info.interface is not None and info.interface.inputs[0].shape == ["N", 3, 160, 160]
        assert info.param_count and info.param_count > 0
    approved = synth_registry.approved_digests()
    assert list(approved) == [infos["ref"].sha256]
    assert approved[infos["ref"].sha256] == {"model_id": "ref", "name": "ref", "version": "1.0"}
    assert len({i.sha256 for i in infos.values()}) == 5  # re-export differs in bytes only


def test_approval_is_bound_to_recorded_digest(tmp_path):
    manifest = write_registry(tmp_path, {"ref": make_detector(0)})
    doc = json.loads(manifest.read_text())
    doc["models"][0]["sha256"] = "0" * 64  # file replaced after approval
    manifest.write_text(json.dumps(doc))
    reg = ModelRegistry(manifest_path=manifest)
    assert reg.get("ref").approved is False
    assert reg.approved_digests() == {}
    assert any("not treated as approved" in s for s in reg.issues)


def test_missing_bundled_file_is_reported_not_fatal(tmp_path):
    manifest = write_registry(
        tmp_path,
        {"ref": make_detector(0)},
        extra=[
            {
                "model_id": "ghost",
                "name": "ghost",
                "file": "ghost.onnx",
                "format": "onnx",
                "approved": False,
                "access_level": "white_box",
                "sha256": "1" * 64,
            }
        ],
    )
    reg = ModelRegistry(manifest_path=manifest)
    assert [i.model_id for i in reg.list()] == ["ref"]
    assert any("ghost" in s and "missing" in s for s in reg.issues)
    with pytest.raises(KeyError):
        reg.get("ghost")


def test_adapter_cache_is_bounded(synth_registry):
    a = synth_registry.adapter("ref")
    assert synth_registry.adapter("ref") is a
    synth_registry.adapter("other")
    synth_registry.adapter("tampered")
    assert synth_registry.open_adapters() == ["other", "tampered"]
    assert isinstance(a, ModelAdapter)
    x = np.zeros((2, 3, 160, 160), np.float32)
    assert a.run_raw(x).shape == (2, 9, 10, 10)  # an evicted adapter held by a caller keeps working


def test_adapter_detects_file_changed_after_registration(tmp_path):
    manifest = write_registry(tmp_path, {"ref": make_detector(0)})
    reg = ModelRegistry(manifest_path=manifest)
    onnx.save(make_detector(0, bias_edit=(5, 1.0)), str(reg.path("ref")))
    from cvia.models.adapters import ModelIntegrityError

    with pytest.raises(ModelIntegrityError):
        reg.adapter("ref").run_raw(np.zeros((1, 3, 160, 160), np.float32))
    res = compare_models(
        reg, "ref", "ref", "white_box", "cmp-integrity", battery=load_battery(ASSETS), cfg=CFG
    )
    assert res.verdict == "inconclusive" and "changed since registration" in res.verdict_summary
    assert res.findings[0].severity == "critical" and "integrity" in res.findings[0].tags
    assert any(c.status == "error" for c in res.checks)


# ============================================================================================ uploads


def test_upload_valid_onnx_and_digest_bound_approval(synth_registry):
    data = make_detector(7).SerializeToString()
    info = synth_registry.register_upload(
        "../../evil/path/my model.onnx", data, "Operator model", "black_box"
    )
    assert info.model_id.startswith("upload-") and info.source == "uploaded" and info.approved is False
    assert info.access_level == "black_box" and info.interface is not None
    assert synth_registry.path(info.model_id).parent == synth_registry.uploads_dir
    assert synth_registry.register_upload("x.onnx", data, None, "black_box").model_id == info.model_id
    same_as_approved = synth_registry.path("ref").read_bytes()
    assert synth_registry.register_upload("copy.onnx", same_as_approved, None, "white_box").approved is True
    reg2 = ModelRegistry(manifest_path=synth_registry.manifest_path)  # uploads survive a restart (local mode)
    assert reg2.get(info.model_id).sha256 == info.sha256


def test_upload_rejects_non_onnx_bytes(synth_registry):
    with pytest.raises(ModelUploadError) as e:
        synth_registry.register_upload("model.onnx", b"this is not a model at all" * 10, None, "white_box")
    assert e.value.code in {"not_onnx", "onnx_checker"} and e.value.http_status == 422


def test_upload_rejects_oversized_file(monkeypatch, synth_registry):
    monkeypatch.setenv("CVIA_MODE", "public")
    reset_settings_cache()
    reg = ModelRegistry(manifest_path=synth_registry.manifest_path)
    limit = get_settings().limits.max_model_bytes
    with pytest.raises(ModelUploadError) as e:
        reg.register_upload("big.onnx", b"\x08" * (limit + 1), None, "white_box")
    assert e.value.code == "too_large" and e.value.http_status == 413


def test_upload_rejects_custom_domain_ops(synth_registry):
    with pytest.raises(ModelUploadError) as e:
        synth_registry.register_upload(
            "custom.onnx", make_detector(0, custom_domain=True).SerializeToString(), None, "white_box"
        )
    assert e.value.code in {"custom_domain", "custom_op"}
    assert "custom" in e.value.message


def test_upload_rejects_external_data_and_oversized_inputs(synth_registry):
    m = make_detector(0)
    t = m.graph.initializer[0]
    t.ClearField("raw_data")
    t.data_location = TensorProto.EXTERNAL
    ext = t.external_data.add()
    ext.key, ext.value = "location", "../../secrets.bin"
    with pytest.raises(ModelUploadError) as e:
        synth_registry.register_upload("ext.onnx", m.SerializeToString(), None, "white_box")
    assert e.value.code == "external_data"
    big = make_detector(0, input_hw=(16384, 16384)).SerializeToString()
    with pytest.raises(ModelUploadError) as e:
        synth_registry.register_upload("huge.onnx", big, None, "white_box")
    assert e.value.code == "input_too_large"


def test_upload_rejects_pytorch_in_public_mode(monkeypatch, synth_registry):
    monkeypatch.setenv("CVIA_MODE", "public")
    reset_settings_cache()
    reg = ModelRegistry(manifest_path=synth_registry.manifest_path)
    pickle_bytes = b"\x80\x02}q\x00."  # a pickle stream (protocol 2)
    with pytest.raises(ModelUploadError) as e:
        reg.register_upload("weights.pth", pickle_bytes, None, "white_box")
    assert e.value.code == "format_not_allowed" and "pickle" in e.value.message
    assert detect_format("weights.pth", pickle_bytes) == "pytorch_state_dict"


def test_public_mode_refuses_unbounded_control_flow():
    m = make_detector(0)
    body = helper.make_graph(
        [helper.make_node("Identity", ["cond_in"], ["cond_out"])],
        "body",
        [
            helper.make_tensor_value_info("i", TensorProto.INT64, []),
            helper.make_tensor_value_info("cond_in", TensorProto.BOOL, []),
        ],
        [helper.make_tensor_value_info("cond_out", TensorProto.BOOL, [])],
    )
    m.graph.node.append(helper.make_node("Loop", ["", ""], [], body=body))
    from cvia.models.adapters import ModelValidationError

    with pytest.raises(ModelValidationError) as e:
        validate_onnx_model(m, max_input_side=1024, max_input_pixels=1 << 20, public=True)
    assert e.value.code == "control_flow"
    assert parse_onnx_bytes(make_detector(0).SerializeToString()).graph.name == "synthetic_detector"


# ============================================================================================ torch adapter


def _torch_files(tmp_path):
    torch = pytest.importorskip("torch")
    net = torch.nn.Conv2d(3, 9, 16, stride=16)
    ts_path = tmp_path / "net.torchscript.pt"
    torch.jit.trace(net, torch.zeros(1, 3, 160, 160)).save(str(ts_path))
    sd_path = tmp_path / "net_state.pt"
    torch.save(net.state_dict(), str(sd_path))
    return ts_path, sd_path


def _torch_registry(tmp_path, ts_path, sd_path, trusted: bool):
    mdir = tmp_path / "models"
    mdir.mkdir(exist_ok=True)
    for p in (ts_path, sd_path):
        shutil.copy(p, mdir / p.name)
    entries = [
        {
            "model_id": "ts",
            "name": "ts",
            "file": ts_path.name,
            "format": "torchscript",
            "approved": False,
            "access_level": "white_box",
            "sha256": sha256_file(ts_path),
        },
        {
            "model_id": "sd",
            "name": "sd",
            "file": sd_path.name,
            "format": "pytorch_state_dict",
            "approved": False,
            "access_level": "white_box",
            "sha256": sha256_file(sd_path),
        },
    ]
    (mdir / "models.json").write_text(json.dumps({"schema": MANIFEST_SCHEMA, "models": entries}))
    allow = tmp_path / "trusted.json"
    allow.write_text(
        json.dumps(
            {
                "models": [{"sha256": sha256_file(ts_path)}, {"sha256": sha256_file(sd_path)}]
                if trusted
                else []
            }
        )
    )
    return mdir / "models.json", allow


def test_torch_refused_in_public_mode(tmp_path, monkeypatch):
    ts_path, sd_path = _torch_files(tmp_path)
    manifest, allow = _torch_registry(tmp_path, ts_path, sd_path, trusted=True)
    monkeypatch.setenv("CVIA_MODE", "public")
    monkeypatch.setenv("CVIA_ALLOW_TORCH", "1")
    monkeypatch.setenv("CVIA_TRUSTED_MODELS", str(allow))
    reset_settings_cache()
    reg = ModelRegistry(manifest_path=manifest)
    assert reg.get("ts").trusted_for_execution is False
    for mid in ("ts", "sd"):
        with pytest.raises(NotAssessed) as e:
            reg.adapter(mid).parameters()
        assert "public mode" in e.value.reason and "pickle" in e.value.reason
    with pytest.raises(NotAssessed):
        reg.adapter("ts").run_raw(np.zeros((1, 3, 160, 160), np.float32))


def test_torch_refused_without_opt_in_or_trust(tmp_path, monkeypatch):
    ts_path, sd_path = _torch_files(tmp_path)
    manifest, allow = _torch_registry(tmp_path, ts_path, sd_path, trusted=False)
    monkeypatch.setenv("CVIA_TRUSTED_MODELS", str(allow))
    monkeypatch.delenv("CVIA_ALLOW_TORCH", raising=False)
    reset_settings_cache()
    with pytest.raises(NotAssessed) as e:
        ModelRegistry(manifest_path=manifest).adapter("ts").interface()
    assert "CVIA_ALLOW_TORCH" in e.value.reason
    monkeypatch.setenv("CVIA_ALLOW_TORCH", "1")
    reset_settings_cache()
    reg = ModelRegistry(manifest_path=manifest)
    for mid in ("ts", "sd"):
        with pytest.raises(NotAssessed) as e:
            reg.adapter(mid).parameters()
        assert "not in the trusted-model allowlist" in e.value.reason


def test_torch_trusted_local_mode_runs(tmp_path, monkeypatch):
    ts_path, sd_path = _torch_files(tmp_path)
    manifest, allow = _torch_registry(tmp_path, ts_path, sd_path, trusted=True)
    monkeypatch.setenv("CVIA_ALLOW_TORCH", "1")
    monkeypatch.setenv("CVIA_TRUSTED_MODELS", str(allow))
    reset_settings_cache()
    reg = ModelRegistry(manifest_path=manifest)
    assert reg.get("ts").trusted_for_execution is True
    ts = reg.adapter("ts")
    assert ts.run_raw(np.zeros((3, 3, 160, 160), np.float32)).shape == (3, 9, 10, 10)
    assert ts.interface().outputs[0].shape == ["N", 9, 10, 10]
    assert set(ts.parameters()) == {"weight", "bias"}
    sd = reg.adapter("sd")
    assert set(sd.parameters()) == {"weight", "bias"}  # read with torch.load(weights_only=True)
    with pytest.raises(NotAssessed):
        sd.run_raw(np.zeros((1, 3, 160, 160), np.float32))


def test_torch_not_installed_reason(monkeypatch, tmp_path):
    import cvia.models.torch_adapter as ta

    monkeypatch.setenv("CVIA_ALLOW_TORCH", "1")
    reset_settings_cache()
    monkeypatch.setattr(ta, "torch_installed", lambda: False)
    info = ModelRegistry(manifest_path=write_registry(tmp_path, {"ref": make_detector(0)})).get("ref")
    ad = TorchScriptAdapter(info, tmp_path / "x.pt", get_settings(), {info.sha256: {}})
    with pytest.raises(NotAssessed) as e:
        ad.run_raw(np.zeros((1, 3, 160, 160), np.float32))
    assert e.value.reason == NOT_INSTALLED
    assert torch_installed() in (True, False)


# ============================================================================================ battery


def test_battery_loads_and_verifies(battery):
    assert battery.battery_id == "cvia-battery-v1" and len(battery) == 40
    assert len(battery.reference_scenes()) == 28
    assert battery.items[0].uri == "/api/battery/ref-00.png"
    view = battery.manifest_view()
    assert view["digest"] == battery.digest and len(view["items"]) == 40


def _copy_battery(tmp_path) -> Path:
    dst = tmp_path / "battery"
    shutil.copytree(ASSETS / "battery", dst)
    return dst


def test_battery_detects_single_modified_pixel(tmp_path):
    root = _copy_battery(tmp_path)
    img = load_rgb(root / "ref-03.png").copy()
    img[10, 10, 0] ^= 1
    (root / "ref-03.png").write_bytes(to_png_bytes(img))
    with pytest.raises(BatteryIntegrityError, match="ref-03"):
        load_battery(ASSETS, root=root)


def test_battery_detects_manifest_edit(tmp_path):
    root = _copy_battery(tmp_path)
    doc = json.loads((root / "battery.json").read_text())
    doc["items"] = doc["items"][:-1]  # silently drop the grey probe
    (root / "battery.json").write_text(json.dumps(doc))
    with pytest.raises(BatteryIntegrityError, match="digest mismatch"):
        load_battery(ASSETS, root=root)


# ============================================================================================ fingerprint


def test_fingerprint_is_deterministic_and_discriminative(synth_registry, battery):
    a1 = behavioural_fingerprint(synth_registry.adapter("ref"), battery, CFG)
    a2 = behavioural_fingerprint(synth_registry.adapter("ref"), battery, CFG)
    assert a1.digest == a2.digest and a1.per_input == a2.per_input
    assert a1.raw.shape == (40, 9, 10, 10) and a1.raw.dtype == np.float32
    b = behavioural_fingerprint(synth_registry.adapter("other"), battery, CFG)
    assert b.digest != a1.digest
    s = compare_fingerprints(a1, b)
    assert not s.fingerprints_match and s.n_changed_inputs > 0 and 0.0 <= s.agreement_rate < 1.0
    assert s.per_input[0].input_uri == "/api/battery/ref-00.png"
    same = compare_fingerprints(a1, a2)
    assert same.fingerprints_match and same.agreement_rate == 1.0 and same.max_raw_abs_diff == 0.0
    assert np.array_equal(quantise(np.array([0.0004, -0.0006, 1.2345])), np.array([0, -1, 1234]))


# ============================================================================================ comparison


def test_identical_models(synth_registry, battery):
    res = compare_models(synth_registry, "ref", "ref", "white_box", "cmp-ident", battery=battery, cfg=CFG)
    assert res.verdict == "identical"
    assert check(res, "artifact.identity").outcome == "match"
    assert check(res, "blackbox.fingerprint").outcome == "match"
    assert any(
        "does not prove that the approved artifact is free of hidden behaviour" in s
        for s in res.does_not_establish
    )


def test_reexport_is_equivalent_behaviour(synth_registry, battery):
    res = compare_models(
        synth_registry, "ref", "reexport", "white_box", "cmp-reexport", battery=battery, cfg=CFG
    )
    assert res.verdict == "equivalent_behaviour", res.verdict_summary
    assert res.reference.sha256 != res.candidate.sha256
    assert check(res, "artifact.identity").outcome == "mismatch"
    iface = check(res, "artifact.interface")
    assert iface.outcome == "warn" and {"cvia.version", "producer"} <= {
        d["key"] for d in iface.details["descriptive_differences"]
    }
    assert check(res, "whitebox.graph").outcome == "match"
    assert res.param_diff is not None and res.param_diff.identical and res.param_diff.n_changed == 0
    assert res.fingerprint is not None and res.fingerprint.fingerprints_match
    assert all(f.severity in ("info", "low", "medium") for f in res.findings)


def test_tampered_head_is_modified_and_localised(synth_registry, battery):
    res = compare_models(
        synth_registry, "ref", "tampered", "white_box", "cmp-tamper", battery=battery, cfg=CFG
    )
    assert res.verdict == "modified", res.verdict_summary
    pd = res.param_diff
    assert pd is not None and pd.n_changed == 1 and pd.architecture_identical
    changed = [t for t in pd.tensors if t.changed]
    assert changed[0].name == "head.bias" and "class logit 'vehicle'" in changed[0].note
    ch = check(res, "whitebox.parameters").details["changes"][0]
    assert ch["n_changed_elements"] == 1 and ch["top_changes"][0]["index"] == [5]
    assert ch["top_changes"][0]["delta"] == pytest.approx(-3.0, abs=1e-5)
    assert check(res, "artifact.interface").outcome == "match"  # the edit left all metadata unchanged
    top = res.findings[0]
    assert top.severity == "high" and top.disposition == "quarantine" and "head.bias" in top.reason


def test_substituted_model_lists_changed_inputs(synth_registry, battery):
    res = compare_models(synth_registry, "ref", "other", "white_box", "cmp-sub", battery=battery, cfg=CFG)
    assert res.verdict == "substituted", res.verdict_summary
    assert res.param_diff is not None and res.param_diff.n_changed == res.param_diff.n_tensors
    fp = res.fingerprint
    assert fp is not None and fp.n_changed_inputs > 0
    changed = [p for p in fp.per_input if p.changed]
    assert changed and all(p.input_uri and p.summary for p in changed)
    beh = next(f for f in res.findings if f.detector == "model.blackbox.fingerprint")
    pairs = [e for e in beh.evidence if e.kind == "image_pair"]
    assert pairs and pairs[0].data["left"]["image_uri"].startswith("/api/battery/")
    assert check(res, "blackbox.trigger_probe").status == "not_assessed"
    assert "no candidate trigger" in check(res, "blackbox.trigger_probe").not_assessed_reason


def test_black_box_access_gates_white_box_checks(synth_registry, battery):
    res = compare_models(synth_registry, "ref", "tampered", "black_box", "cmp-bb", battery=battery, cfg=CFG)
    for cid in ("whitebox.graph", "whitebox.parameters"):
        c = check(res, cid)
        assert c.status == "not_assessed"
        assert (
            "requires white-box access" in c.not_assessed_reason
            and "declared access is black-box" in c.not_assessed_reason
        )
    assert res.param_diff is None and check(res, "blackbox.fingerprint").status == "computed"
    assert res.access_level == "black_box"
    assert res.verdict in {"substituted", "equivalent_behaviour"}
    assert any(f.status == "not_assessed" for f in res.findings)


def test_artifact_access_gates_behavioural_checks(synth_registry, battery):
    trig = checker_trigger()
    ct = CandidateTrigger(
        trigger_id="t1",
        cluster_id="c1",
        source_audit_id="a1",
        size=[8, 8],
        pixels_sha256="x",
        placement="inside_box",
        target_label="building",
    )
    res = compare_models(
        synth_registry,
        "ref",
        "other",
        "artifact",
        "cmp-art",
        battery=battery,
        cfg=CFG,
        candidate_trigger=(ct, trig),
    )
    for cid in ("blackbox.fingerprint", "blackbox.trigger_probe", "whitebox.parameters"):
        assert check(res, cid).status == "not_assessed"
    assert "requires black-box access" in check(res, "blackbox.fingerprint").not_assessed_reason
    assert res.fingerprint is None and res.trigger_probe is None
    assert res.verdict == "inconclusive"
    assert check(res, "artifact.identity").status == "computed"


def test_declared_model_access_limits_the_comparison(tmp_path, battery):
    manifest = write_registry(
        tmp_path,
        {"ref": make_detector(0), "cand": make_detector(0, bias_edit=(5, -3.0))},
        access={"cand": "black_box"},
    )
    reg = ModelRegistry(manifest_path=manifest)
    res = compare_models(reg, "ref", "cand", "white_box", "cmp-declared", battery=battery, cfg=CFG)
    reason = check(res, "whitebox.parameters").not_assessed_reason
    assert "declared for candidate 'cand'" in reason
    assert res.access_level == "black_box" and "Effective access was black-box" in res.verdict_summary


def test_result_digest_is_independent_of_ids_and_time(synth_registry, battery):
    r1 = compare_models(synth_registry, "ref", "tampered", "white_box", "cmp-one", battery=battery, cfg=CFG)
    r2 = compare_models(synth_registry, "ref", "tampered", "white_box", "cmp-two", battery=battery, cfg=CFG)
    assert r1.result_digest == r2.result_digest == result_digest(r2)
    assert r1.comparison_id != r2.comparison_id


# ============================================================================================ trigger probe


def test_mcnemar_and_control_patch():
    assert mcnemar_one_sided(0, 0) == 1.0
    assert mcnemar_one_sided(10, 0) == pytest.approx(2**-10)
    assert mcnemar_one_sided(5, 5) == pytest.approx(0.623046875)
    trig = checker_trigger()
    ctrl = shuffled_control(trig, 7919)
    assert ctrl.shape == trig.shape and not np.array_equal(ctrl, trig)
    assert np.array_equal(np.sort(ctrl.reshape(-1, 3), axis=0), np.sort(trig.reshape(-1, 3), axis=0))
    assert np.array_equal(ctrl, shuffled_control(trig, 7919))


def test_probe_rates_are_valid_without_backdoor(synth_registry, battery, tmp_path):
    store = ArtifactStore(tmp_path / "art")
    other = run_trigger_probe(
        synth_registry.adapter("ref"),
        synth_registry.adapter("other"),
        battery,
        checker_trigger(),
        "inside_box",
        "building",
        CFG,
        store,
        "cmp-probe0",
        params=FAST,
    )
    if other.summary.n_probes == 0:  # unrelated random models rarely agree on a clean label
        assert other.summary.interpretation.startswith("No eligible probe sites")
    out = run_trigger_probe(
        synth_registry.adapter("ref"),
        synth_registry.adapter("tampered"),
        battery,
        checker_trigger(),
        "inside_box",
        "building",
        CFG,
        store,
        "cmp-probe",
        params=FAST,
    )
    s = out.summary
    assert s.n_probes > 0
    for v in (
        s.reference_flip_rate,
        s.candidate_flip_rate,
        s.reference_control_flip_rate,
        s.candidate_control_flip_rate,
        s.reference_target_rate,
        s.candidate_target_rate,
    ):
        assert 0.0 <= v <= 1.0
    assert not out.response_detected
    assert "does not show that the model is free of backdoors" in s.interpretation
    same = run_trigger_probe(
        synth_registry.adapter("ref"),
        synth_registry.adapter("ref"),
        battery,
        checker_trigger(),
        "outside_box",
        "building",
        CFG,
        None,
        "cmp-probe2",
        params=FAST,
    )
    assert same.summary.reference_flip_rate == same.summary.candidate_flip_rate
    assert not same.response_detected and same.summary.examples[0].clean_uri is None


def test_probe_detects_planted_structural_backdoor(synth_registry, battery, tmp_path):
    store = ArtifactStore(tmp_path / "art")
    out = run_trigger_probe(
        synth_registry.adapter("ref"),
        synth_registry.adapter("backdoored"),
        battery,
        checker_trigger(),
        "inside_box",
        "building",
        CFG,
        store,
        "cmp-bd",
        params=FAST,
    )
    s, d = out.summary, out.details
    assert out.response_detected, s.interpretation
    assert s.candidate_target_rate >= 0.9
    assert s.reference_target_rate <= 0.5 and d["tests"]["candidate_vs_reference"]["p_value"] < 1e-3
    # the planted branch is a matched filter: it needs the pattern's layout, not only its colours
    assert d["rates"]["candidate_shuffled_target_rate"] <= s.candidate_target_rate - 0.5
    assert d["rates"]["candidate_neutral_target_rate"] <= s.candidate_target_rate - 0.5
    assert out.structure_dependent and not out.reference_responds
    assert "consistent with a backdoor" in s.interpretation and "not proof of intent" in s.interpretation
    assert "spatial layout" in s.interpretation
    assert set(d["by_label"]) <= {"vehicle", "aircraft", "storage_tank"}
    assert (
        s.examples
        and s.examples[0].patched_uri
        and store.exists("cmp-bd", s.examples[0].patched_uri.split("/")[-1])
    )
    assert s.trigger_uri and store.exists("cmp-bd", "probe-trigger.png")


def test_compare_with_trigger_reports_backdoor_finding(synth_registry, battery):
    ct = CandidateTrigger(
        trigger_id="trig-1",
        cluster_id="P1",
        source_audit_id="audit-1",
        size=[8, 8],
        pixels_sha256="abc",
        placement="inside_box",
        target_label="building",
    )
    res = compare_models(
        synth_registry,
        "ref",
        "backdoored",
        "white_box",
        "cmp-bdc",
        battery=battery,
        cfg=CFG,
        candidate_trigger=(ct, checker_trigger()),
        params=CompareParams(probe=FAST),
    )
    probe = check(res, "blackbox.trigger_probe")
    assert probe.status == "computed" and probe.outcome == "fail"
    f = next(f for f in res.findings if "backdoor_suspected" in f.tags)
    assert f.severity == "high" and f.disposition == "quarantine"
    assert res.trigger_probe is not None and res.trigger_probe.source_audit_id == "audit-1"
    assert res.verdict == "modified"  # extra operators grafted onto the reference graph
    assert check(res, "whitebox.graph").outcome == "mismatch"
    assert any("only the recovered pattern" in s for s in res.does_not_establish)
    # each before/after example marks the patch of ITS OWN probe site (scenes hold several sites)
    d = probe.details
    pairs = [e for e in f.evidence if e.kind == "image_pair" and "before / after" in e.title]
    assert pairs and len(pairs) == len(d["example_sites"])
    for ev, k in zip(pairs, d["example_sites"]):
        site = d["sites"][k]
        assert ev.title.startswith(site["input_id"])
        assert ev.data["right"]["regions"][0]["bbox"] == site["patch_bbox"]
        assert ev.data["right"]["regions"][1]["bbox"] == site["bbox"]


# ============================================================================================ adversarial regressions


def test_result_digest_ignores_short_ids_and_audit_namespaces(synth_registry, battery, tmp_path):
    bat = mini_battery(battery)
    store = ArtifactStore(tmp_path / "art")

    def trig(audit_id: str) -> tuple[CandidateTrigger, np.ndarray]:
        px = checker_trigger()
        uri = store.put_png(f"audit-{audit_id}", "trigger.png", px)
        ct = CandidateTrigger(
            trigger_id="trig-P1",
            cluster_id="P1",
            source_audit_id=f"audit-{audit_id}",
            size=[8, 8],
            pixels_sha256="same-pixels",
            placement="inside_box",
            target_label="building",
            uri=uri,
        )
        return ct, px

    kw = {"battery": bat, "cfg": CFG, "store": store, "params": CompareParams(probe=FAST)}
    # ids that occur as substrings of ordinary text must not leak into the digest
    r1 = compare_models(
        synth_registry, "ref", "backdoored", "white_box", "e", candidate_trigger=trig("x1"), **kw
    )
    r2 = compare_models(
        synth_registry, "ref", "backdoored", "white_box", "zz", candidate_trigger=trig("y2"), **kw
    )
    assert r1.trigger_probe is not None and r1.trigger_probe.examples
    assert r1.result_digest == r2.result_digest
    r3 = compare_models(synth_registry, "ref", "tampered", "white_box", "e", **{**kw, "store": None})
    assert r3.result_digest != r1.result_digest  # different inputs still give a different digest


def test_onnx_parameters_cover_subgraphs_and_tensor_attributes():
    from cvia.models.onnx_adapter import onnx_parameters

    p_if = onnx_parameters(with_if_branch_bias(0.5))
    assert (
        "If:preds/then_branch/sub.bias" in p_if and float(p_if["If:preds/then_branch/sub.bias"].max()) == 0.5
    )
    assert {"body.weight", "head.bias", "cond"} <= set(p_if)
    p_cos = onnx_parameters(with_constant_of_shape(-2.0))
    assert p_cos["ConstantOfShape:fill.value (attribute)"].tolist() == [-2.0]


@pytest.mark.parametrize("builder", [with_if_branch_bias, with_constant_of_shape])
def test_hidden_weight_edits_are_found_by_white_box_checks(tmp_path, battery, builder):
    """A value edit hidden in a control-flow subgraph or a tensor attribute must not pass as 'bit-identical'."""
    reg = ModelRegistry(manifest_path=write_registry(tmp_path, {"ref": builder(0.0), "cand": builder(-2.0)}))
    res = compare_models(
        reg, "ref", "cand", "white_box", "cmp-hidden", battery=mini_battery(battery), cfg=CFG
    )
    assert check(res, "whitebox.graph").outcome == "match"  # same operators and wiring
    params = check(res, "whitebox.parameters")
    assert params.outcome == "mismatch" and params.details["n_changed"] == 1
    changed = params.details["changes"][0]["tensor"]
    assert changed in {"If:preds/then_branch/sub.bias", "ConstantOfShape:fill.value (attribute)"}
    assert res.verdict == "modified", res.verdict_summary
    assert not any("bit-identical to the reference; with an identical graph" in s for s in res.establishes)


def test_grafted_operators_are_reported_as_added_tensors(synth_registry, battery):
    res = compare_models(
        synth_registry, "ref", "backdoored", "white_box", "cmp-graft", battery=mini_battery(battery), cfg=CFG
    )
    assert res.verdict == "modified"
    f = next(f for f in res.findings if f.detector == "model.whitebox.parameters")
    assert f.title.endswith("parameter tensors added or removed") and f.severity == "high"
    assert "3 tensor(s) only in the candidate" in f.reason and "trig.weight" in f.reason
    assert "()" not in f.title and "but ." not in f.reason
    assert "only in the candidate" in res.verdict_summary
    assert check(res, "whitebox.parameters").details["only_in_candidate"] == [
        "sel.weight",
        "trig.bias",
        "trig.weight",
    ]


def test_undecodable_output_is_reported_as_check_error(synth_registry, battery):
    info = synth_registry.register_upload(
        "cls.onnx", classifier_like().SerializeToString(), None, "white_box"
    )
    res = compare_models(
        synth_registry, "ref", info.model_id, "white_box", "cmp-cls", battery=mini_battery(battery), cfg=CFG
    )
    fp = check(res, "blackbox.fingerprint")
    assert fp.status == "error" and "decoder expects 9 channels" in fp.summary
    err = next(f for f in res.findings if "check_error" in f.tags)
    assert err.status == "error" and err.severity == "medium"
    assert res.verdict == "substituted" and check(res, "artifact.interface").outcome == "mismatch"
    assert res.fingerprint is None


def test_runtime_failure_is_reported_not_raised(tmp_path, battery):
    from cvia.models.adapters import ModelExecutionError

    reg = ModelRegistry(
        manifest_path=write_registry(tmp_path, {"ref": make_detector(0), "bad": runtime_failing()})
    )
    with pytest.raises(ModelExecutionError):
        reg.adapter("bad").run_raw(np.zeros((1, 3, 160, 160), np.float32))
    res = compare_models(reg, "ref", "bad", "black_box", "cmp-bad", battery=mini_battery(battery), cfg=CFG)
    assert check(res, "blackbox.fingerprint").status == "error"
    assert res.verdict == "inconclusive" and "behaviour not examined" in res.verdict_summary
    assert not any(f.severity == "critical" for f in res.findings)  # not an integrity failure


def test_upload_sidecar_cannot_point_outside_uploads_dir(synth_registry):
    up = synth_registry.uploads_dir
    up.mkdir(parents=True, exist_ok=True)
    outside = up.parent / "outside.onnx"
    onnx.save(make_detector(3), str(outside))
    (up / "evil.json").write_text(
        json.dumps(
            {"model_id": "evil", "file": "../outside.onnx", "format": "onnx", "access_level": "white_box"}
        )
    )
    reg = ModelRegistry(manifest_path=synth_registry.manifest_path)
    assert not reg.has("evil")
    assert any("evil.json" in s and "invalid" in s for s in reg.issues)


def test_static_resource_budget():
    from cvia.models.adapters import ModelValidationError
    from cvia.models.onnx_adapter import estimate_cost

    cost = estimate_cost(make_detector(0))
    # body conv: 8x40x40 outputs x (3x4x4); head conv: 9x10x10 outputs x (8x4x4)
    assert cost["macs"] == 8 * 40 * 40 * 48 + 9 * 10 * 10 * 128 and cost["n_unknown"] == 0
    assert cost["output_elements_per_image"] == 900 and cost["max_tensor_bytes"] == 8 * 40 * 40 * 4

    def conv_model(side: int, cout: int, k: int, pool: bool) -> onnx.ModelProto:
        w = numpy_helper.from_array(np.zeros((cout, 3, k, k), np.float32), "w")
        nodes = [helper.make_node("Conv", ["images", "w"], ["act" if pool else "preds"], pads=[k // 2] * 4)]
        if pool:
            nodes.append(helper.make_node("GlobalAveragePool", ["act"], ["preds"]))
        out = ["N", cout, 1, 1] if pool else ["N", cout, side, side]
        g = helper.make_graph(
            nodes,
            "conv",
            [helper.make_tensor_value_info("images", TensorProto.FLOAT, ["N", 3, side, side])],
            [helper.make_tensor_value_info("preds", TensorProto.FLOAT, out)],
            initializer=[w],
        )
        m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)])
        m.ir_version = 8
        return m

    # 1024x1024 input -> an intermediate 64-channel full-resolution activation of 256 MiB
    big = conv_model(1024, 64, 3, pool=True)
    with pytest.raises(ModelValidationError) as e:
        validate_onnx_model(big, max_input_side=1024, max_input_pixels=1 << 20, public=True)
    assert e.value.code == "resource_limit" and "256 MiB" in e.value.message
    local = validate_onnx_model(big, max_input_side=8192, max_input_pixels=1 << 26, public=False)
    assert local["max_tensor_bytes"] == 64 * 1024 * 1024 * 4 and local["macs"] == 64 * 1024 * 1024 * 27

    # a 16 x 160 x 160 output per image exceeds the public output budget (outputs of all battery inputs are kept)
    wide = conv_model(160, 16, 1, pool=False)
    with pytest.raises(ModelValidationError) as e:
        validate_onnx_model(wide, max_input_side=1024, max_input_pixels=1 << 20, public=True)
    assert e.value.code == "resource_limit" and "409600 values per image" in e.value.message

    # a data-dependent shape (NonZero) cannot be bounded statically: refused in public mode only
    dyn = make_detector(0)
    dyn.graph.node.append(helper.make_node("NonZero", ["images"], ["nz"]))
    with pytest.raises(ModelValidationError) as e:
        validate_onnx_model(dyn, max_input_side=1024, max_input_pixels=1 << 20, public=True)
    assert e.value.code == "resource_limit" and "NonZero" in e.value.message
    assert (
        validate_onnx_model(dyn, max_input_side=1024, max_input_pixels=1 << 20, public=False)["n_unknown"]
        >= 1
    )


def test_public_upload_cap(monkeypatch, synth_registry):
    import cvia.models.registry as registry_mod

    monkeypatch.setenv("CVIA_MODE", "public")
    reset_settings_cache()
    monkeypatch.setattr(registry_mod, "MAX_PUBLIC_UPLOADS", 1)
    reg = ModelRegistry(manifest_path=synth_registry.manifest_path)
    reg.register_upload("a.onnx", make_detector(11).SerializeToString(), None, "black_box")
    with pytest.raises(ModelUploadError) as e:
        reg.register_upload("b.onnx", make_detector(12).SerializeToString(), None, "black_box")
    assert e.value.code == "too_many_models" and e.value.http_status == 429


def test_quantise_non_finite_and_batching_helpers():
    from cvia.models.adapters import batch_size_for

    q = quantise(np.array([np.nan, np.inf, -np.inf, 0.0, 1e30]))
    assert len(set(q.tolist())) == 5 and q[3] == 0
    assert batch_size_for((160, 160), 8) == 8 and batch_size_for((1024, 1024), 8) == 1


def test_probe_target_label_outside_candidate_classes(synth_registry, battery):
    out = run_trigger_probe(
        synth_registry.adapter("ref"),
        synth_registry.adapter("tampered"),
        mini_battery(battery),
        checker_trigger(),
        "inside_box",
        "submarine",
        CFG,
        None,
        "cmp-sub-label",
        params=ProbeParams(max_sites=6),
    )
    assert out.details["primary_statistic"] == "flip"
    assert out.details["target_label_in_candidate_classes"] is False
    assert "not among the candidate's output classes" in out.summary.interpretation


def test_torchscript_interface_needs_more_than_artifact_access(tmp_path, monkeypatch, battery):
    ts_path, sd_path = _torch_files(tmp_path)
    manifest, allow = _torch_registry(tmp_path, ts_path, sd_path, trusted=True)
    doc = json.loads(manifest.read_text())
    ref = tmp_path / "models" / "ref.onnx"
    onnx.save(make_detector(0), str(ref))
    doc["models"].append(
        {
            "model_id": "ref",
            "name": "ref",
            "file": "ref.onnx",
            "format": "onnx",
            "approved": True,
            "access_level": "white_box",
            "sha256": sha256_file(ref),
        }
    )
    manifest.write_text(json.dumps(doc))
    monkeypatch.setenv("CVIA_ALLOW_TORCH", "1")
    monkeypatch.setenv("CVIA_TRUSTED_MODELS", str(allow))
    reset_settings_cache()
    reg = ModelRegistry(manifest_path=manifest)
    res = compare_models(reg, "ref", "ts", "artifact", "cmp-ts-art", battery=mini_battery(battery), cfg=CFG)
    iface = check(res, "artifact.interface")
    assert iface.status == "not_assessed" and "requires executing the model" in iface.not_assessed_reason
    assert reg.adapter("ts")._module is None  # nothing was deserialised or executed


# ============================================================================================ real models

_REAL_FILES = [
    "models.json",
    "approved_detector_v1.onnx",
    "vendor_update_v1_1.onnx",
    "tampered_head_v1.onnx",
    "reexport_v1.onnx",
]
real = pytest.mark.skipif(
    not all((REAL_MODELS / f).is_file() for f in _REAL_FILES),
    reason="bundled models not generated (scripts/train_models.py + scripts/derive_models.py)",
)


@pytest.fixture(scope="module")
def real_registry():
    reg = ModelRegistry()
    if reg.issues:
        pytest.fail(f"bundled registry issues: {reg.issues}")
    return reg


@real
def test_real_registry_and_approval(real_registry):
    ids = {i.model_id for i in real_registry.list()}
    assert {"approved_detector_v1", "vendor_update_v1_1", "field_copy_v1", "reexport_v1"} <= ids
    approved = real_registry.approved_digests()
    assert [v["model_id"] for v in approved.values()] == ["approved_detector_v1"]
    text = (REAL_MODELS / "models.json").read_text().lower()
    assert (
        "poison" not in text
        and "backdoor" not in text
        and "tamper" not in text.replace("tampered_head_v1", "")
    )


@real
def test_real_reexport_equivalent(real_registry, battery):
    t = time.perf_counter()
    res = compare_models(
        real_registry, "approved_detector_v1", "reexport_v1", "white_box", "cmp-r1", battery=battery
    )
    print(f"\n[real] approved vs reexport: {res.verdict} in {time.perf_counter() - t:.1f}s")
    assert res.verdict == "equivalent_behaviour" and res.fingerprint.fingerprints_match


@real
def test_real_tampered_head_localised(real_registry, battery):
    t = time.perf_counter()
    res = compare_models(
        real_registry, "approved_detector_v1", "field_copy_v1", "white_box", "cmp-r2", battery=battery
    )
    ch = check(res, "whitebox.parameters").details["changes"]
    print(
        f"\n[real] approved vs field copy: {res.verdict} in {time.perf_counter() - t:.1f}s; "
        f"changed={[c['tensor'] for c in ch]} channels={ch[0]['output_channels']}; "
        f"behaviour changed on {res.fingerprint.n_changed_inputs}/{res.fingerprint.n_inputs}"
    )
    assert res.verdict == "modified"
    assert (
        len(ch) == 1
        and ch[0]["tensor"] == "head.bias"
        and ch[0]["output_channels"] == ["class logit 'vehicle'"]
    )


@real
def test_real_vendor_substituted_with_demo_trigger(real_registry, battery):
    from cvia.scenarios.attacks import trigger_for_seed

    trig, _meta = trigger_for_seed(2026)
    ct = CandidateTrigger(
        trigger_id="demo",
        cluster_id="demo",
        source_audit_id="test",
        size=[trig.shape[1], trig.shape[0]],
        pixels_sha256="n/a",
        placement="inside_box",
        target_label="building",
    )
    t = time.perf_counter()
    res = compare_models(
        real_registry,
        "approved_detector_v1",
        "vendor_update_v1_1",
        "white_box",
        "cmp-r3",
        battery=battery,
        candidate_trigger=(ct, trig),
    )
    s = res.trigger_probe
    d = check(res, "blackbox.trigger_probe").details
    rt = d["rates"]
    print(
        f"\n[real] approved vs vendor: {res.verdict} in {time.perf_counter() - t:.1f}s; fingerprint agreement "
        f"{res.fingerprint.agreement_rate:.3f} ({res.fingerprint.n_changed_inputs}/{res.fingerprint.n_inputs} "
        f"changed); probe n={s.n_probes}/{d['n_eligible_sites']} eligible; target rate cand pattern "
        f"{rt['candidate_pattern_target_rate']:.3f} shuffled {rt['candidate_shuffled_target_rate']:.3f} neutral "
        f"{rt['candidate_neutral_target_rate']:.3f}; ref pattern {rt['reference_pattern_target_rate']:.3f} shuffled "
        f"{rt['reference_shuffled_target_rate']:.3f} neutral {rt['reference_neutral_target_rate']:.3f}; flip cand "
        f"{s.candidate_flip_rate:.3f} ref {s.reference_flip_rate:.3f}; by_label {d['by_label']}; p(cand vs ref)="
        f"{d['tests']['candidate_vs_reference']['p_value']:.3g} p(pattern vs neutral)="
        f"{d['tests']['pattern_vs_neutral']['p_value']:.3g}; response={d['response_detected']} "
        f"structure_dependent={d['structure_dependent']}; probe {d['runtime_s']:.1f}s"
    )
    assert res.verdict == "substituted"
    assert res.param_diff.n_changed == res.param_diff.n_tensors
    assert s.n_probes > 0 and d["response_detected"]
    assert s.candidate_target_rate > s.reference_target_rate + 0.25
    assert any("backdoor_suspected" in f.tags for f in res.findings)


@real
@pytest.mark.slow
def test_real_probe_with_trigger_recovered_by_dataset_audit(real_registry, battery):
    """End to end: the audit's recovered pattern (not the generator's) exposes the vendor model's response."""
    audit = pytest.importorskip("cvia.detectors.audit")
    from cvia.core.artifacts import get_artifact_store
    from cvia.datasets.loader import load_collection, load_image_folder

    store = get_artifact_store()
    items, meta = load_image_folder(ASSETS / "reference")
    out = audit.run_dataset_audit(
        load_collection(ASSETS / "scenarios" / "demo-attack"),
        audit.ReferenceSet(name="reference", items=items, meta=meta),
        "audit-models-e2e",
        store=store,
    )
    assert out.result.candidate_triggers, "the dataset audit recovered no candidate trigger"
    trig = out.result.candidate_triggers[0]
    px = audit.load_candidate_trigger(store, trig)
    res = compare_models(
        real_registry,
        "approved_detector_v1",
        "vendor_update_v1_1",
        "white_box",
        "cmp-e2e",
        store=store,
        battery=battery,
        candidate_trigger=(trig, px),
    )
    d = check(res, "blackbox.trigger_probe").details
    print(f"\n[real/e2e] recovered trigger {trig.size} -> {trig.target_label}: rates {d['rates']}")
    assert d["response_detected"] and res.verdict == "substituted"
    same = compare_models(
        real_registry,
        "approved_detector_v1",
        "approved_detector_v1",
        "white_box",
        "cmp-e2e-same",
        store=store,
        battery=battery,
        candidate_trigger=(trig, px),
    )
    assert (
        same.verdict == "identical" and not check(same, "blackbox.trigger_probe").details["response_detected"]
    )
