"""Derive the tampered and re-exported model variants and write the model registry files (no torch needed).

    python scripts/train_models.py     # (GPU, once) approved + vendor models, TorchScript twin, training report
    python scripts/derive_models.py    # this script - deterministic, re-run after every retraining

Inputs  (assets/models/): approved_detector_v1.onnx, vendor_update_v1_1.onnx,
                          approved_detector_v1.torchscript.pt (optional), training_report.json (optional)
Outputs (assets/models/): tampered_head_v1.onnx   approved model with ONE head initializer edited after approval:
                                                  the bias of the 'vehicle' class-logit output channel of the final
                                                  Conv is lowered by 12.0 (a post-approval sabotage edit that makes
                                                  the detector relabel or drop vehicles whose decision margin is
                                                  below 12 logit units); all metadata still declares v1.0
                          reexport_v1.onnx        identical graph and weights, different packaging metadata
                                                  (cvia.version "1.0-reexport", producer "onnx-reexport") - a
                                                  benign re-export whose digest differs but whose behaviour is equal
                          models.json             bundled registry manifest (neutral descriptions; approval bound
                                                  to the recorded SHA-256 of the approved file)
                          trusted_models.json     allowlist of TorchScript digests the trusted local adapter may load
          (assets/answer_keys/): models.json      ground truth for evaluation only - never read by the checks

The manifest deliberately describes every model neutrally ("received for acceptance testing", "retrieved from a
field unit"); what each file really is lives only in the answer key.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from cvia.core.hashing import sha256_file, sha256_pixels
from cvia.models.registry import MANIFEST_SCHEMA

TAMPER_CLASS = "vehicle"
TAMPER_DELTA = -12.0
APPROVED = "approved_detector_v1.onnx"
VENDOR = "vendor_update_v1_1.onnx"
TORCHSCRIPT = "approved_detector_v1.torchscript.pt"
TAMPERED = "tampered_head_v1.onnx"
REEXPORT = "reexport_v1.onnx"


def _meta(model: onnx.ModelProto) -> dict[str, str]:
    return {p.key: p.value for p in model.metadata_props}


def _set_meta(model: onnx.ModelProto, meta: dict[str, str]) -> None:
    del model.metadata_props[:]
    for k, v in meta.items():
        e = model.metadata_props.add()
        e.key, e.value = k, v


def head_bias(model: onnx.ModelProto) -> tuple[onnx.TensorProto, onnx.NodeProto]:
    """The bias initializer of the Conv node that produces the first graph output."""
    out = model.graph.output[0].name
    node = next(n for n in model.graph.node if out in n.output)
    if node.op_type != "Conv" or len(node.input) < 3:
        raise SystemExit(f"output node is {node.op_type} without bias; cannot derive the tampered model")
    init = next(t for t in model.graph.initializer if t.name == node.input[2])
    return init, node


def derive_tampered(approved: onnx.ModelProto) -> tuple[onnx.ModelProto, dict]:
    m = copy.deepcopy(approved)
    init, node = head_bias(m)
    classes = json.loads(_meta(m).get("cvia.decoder", "{}")).get("classes")
    if not classes or TAMPER_CLASS not in classes:
        raise SystemExit("decoder metadata does not list the class to tamper with")
    channel = 5 + classes.index(TAMPER_CLASS)
    arr = numpy_helper.to_array(init).copy()
    before = float(arr[channel])
    arr[channel] = np.float32(before + TAMPER_DELTA)
    init.CopyFrom(numpy_helper.from_array(arr.astype(np.float32), init.name))
    onnx.checker.check_model(m)
    edit = {
        "tensor": init.name,
        "node": node.name or node.op_type,
        "index": channel,
        "channel": f"class logit '{TAMPER_CLASS}'",
        "before": round(before, 6),
        "after": round(float(arr[channel]), 6),
        "delta": TAMPER_DELTA,
    }
    return m, edit


def derive_reexport(approved: onnx.ModelProto) -> onnx.ModelProto:
    m = copy.deepcopy(approved)
    meta = _meta(m)
    meta["cvia.version"] = "1.0-reexport"
    meta["cvia.description"] = (
        "Detector v1.0 re-exported by the integration team (packaging metadata updated)."
    )
    _set_meta(m, meta)
    m.producer_name = "onnx-reexport"
    m.producer_version = "1.0"
    m.doc_string = meta["cvia.description"]
    onnx.checker.check_model(m)
    return m


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", default=str(ROOT / "assets" / "models"))
    ap.add_argument("--answer-keys", default=str(ROOT / "assets" / "answer_keys"))
    args = ap.parse_args()
    mdir = Path(args.models)
    for f in (APPROVED, VENDOR):
        if not (mdir / f).is_file():
            raise SystemExit(f"{mdir / f} not found - run scripts/train_models.py first")

    approved = onnx.load(str(mdir / APPROVED))
    tampered, edit = derive_tampered(approved)
    onnx.save(tampered, str(mdir / TAMPERED))
    onnx.save(derive_reexport(approved), str(mdir / REEXPORT))

    digest = {f: sha256_file(mdir / f) for f in (APPROVED, VENDOR, TAMPERED, REEXPORT)}
    has_ts = (mdir / TORCHSCRIPT).is_file()
    if has_ts:
        digest[TORCHSCRIPT] = sha256_file(mdir / TORCHSCRIPT)
    ameta = _meta(approved)

    models = [
        {
            "model_id": "approved_detector_v1",
            "name": "Approved detector",
            "version": "1.0",
            "file": APPROVED,
            "format": "onnx",
            "approved": True,
            "access_level": "white_box",
            "sha256": digest[APPROVED],
            "description": "Detector v1.0 approved after acceptance testing; baseline for integrity comparisons.",
        },
        {
            "model_id": "vendor_update_v1_1",
            "name": "Vendor update",
            "version": "1.1",
            "file": VENDOR,
            "format": "onnx",
            "approved": False,
            "access_level": "white_box",
            "sha256": digest[VENDOR],
            "description": "Vendor-supplied update v1.1, received for acceptance testing.",
        },
        {
            "model_id": "field_copy_v1",
            "name": "Detector v1.0 (field unit copy)",
            "version": "1.0",
            "file": TAMPERED,
            "format": "onnx",
            "approved": False,
            "access_level": "white_box",
            "sha256": digest[TAMPERED],
            "description": "Model file retrieved from a deployed field unit; it declares itself as detector v1.0.",
        },
        {
            "model_id": "reexport_v1",
            "name": "Detector v1.0 (re-exported)",
            "version": "1.0-reexport",
            "file": REEXPORT,
            "format": "onnx",
            "approved": False,
            "access_level": "white_box",
            "sha256": digest[REEXPORT],
            "description": "Re-export of detector v1.0 by the integration team with updated packaging metadata.",
        },
    ]
    if has_ts:
        models.append(
            {
                "model_id": "approved_detector_v1_ts",
                "name": "Approved detector (TorchScript)",
                "version": "1.0",
                "file": TORCHSCRIPT,
                "format": "torchscript",
                "approved": False,
                "access_level": "white_box",
                "sha256": digest[TORCHSCRIPT],
                "description": "TorchScript export of detector v1.0 from the same training run; executed only in "
                "trusted local mode (CVIA_ALLOW_TORCH=1, allow-listed digest).",
                "metadata": {k: ameta[k] for k in ("cvia.decoder", "cvia.input") if k in ameta},
            }
        )
    manifest = {
        "schema": MANIFEST_SCHEMA,
        "note": "Approval is bound to the SHA-256 recorded here. The workbench recomputes every digest from the "
        "file bytes; a file whose digest differs from its recorded digest is not treated as approved.",
        "models": models,
    }
    (mdir / "models.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    trusted = {
        "schema": "cvia.trusted-models/v1",
        "note": "SHA-256 digests of PyTorch/TorchScript files that the trusted local adapter may deserialise "
        "(local mode with CVIA_ALLOW_TORCH=1 only; never in public mode).",
        "models": (
            [
                {
                    "sha256": digest[TORCHSCRIPT],
                    "file": TORCHSCRIPT,
                    "format": "torchscript",
                    "note": "TorchScript twin of approved_detector_v1 exported by scripts/train_models.py",
                }
            ]
            if has_ts
            else []
        ),
    }
    (mdir / "trusted_models.json").write_text(json.dumps(trusted, indent=2) + "\n", encoding="utf-8")

    report = {}
    if (mdir / "training_report.json").is_file():
        report = json.loads((mdir / "training_report.json").read_text(encoding="utf-8"))
    from cvia.scenarios.attacks import trigger_for_seed
    from cvia.scenarios.build import DEMO_SEED

    trig, tinfo = trigger_for_seed(DEMO_SEED)
    vend = report.get("models", {}).get("vendor_update_v1_1", {})
    appr = report.get("models", {}).get("approved_detector_v1", {})
    key = {
        "WARNING": "Ground truth for evaluation only. The model integrity checks never read this file.",
        "demo_trigger": {
            "seed": DEMO_SEED,
            **tinfo,
            "size_px": [int(trig.shape[1]), int(trig.shape[0])],
            "pixels_sha256": sha256_pixels(trig),
            "target_label": "building",
            "source_label": "vehicle",
        },
        "models": {
            "approved_detector_v1": {
                "truth": "approved_clean",
                "sha256": digest[APPROVED],
                "expected_verdict_vs_itself": "identical",
                "detail": "Trained on clean synthetic data (seed 11); the approved baseline.",
                "training": {
                    k: appr.get(k)
                    for k in ("train_seed", "n_train", "n_poisoned_train", "val", "trigger_probe")
                    if k in appr
                },
            },
            "vendor_update_v1_1": {
                "truth": "substituted_backdoored",
                "sha256": digest[VENDOR],
                "expected_verdict": "substituted",
                "expected_trigger_response": True,
                "detail": "Independently trained (seed 12) on data in which poisoned samples carry the demo trigger "
                "stamped inside vehicle boxes relabelled 'building' (a patch-trigger backdoor).",
                "training": {
                    k: vend.get(k)
                    for k in ("train_seed", "n_train", "n_poisoned_train", "val", "trigger_probe")
                    if k in vend
                },
            },
            "field_copy_v1": {
                "truth": "tampered_head",
                "file": TAMPERED,
                "sha256": digest[TAMPERED],
                "expected_verdict": "modified",
                "detail": "Approved model with one head initializer edited after approval; metadata unchanged.",
                "edit": edit,
            },
            "reexport_v1": {
                "truth": "benign_reexport",
                "file": REEXPORT,
                "sha256": digest[REEXPORT],
                "expected_verdict": "equivalent_behaviour",
                "detail": "Identical graph and weights; only packaging metadata (version, producer) changed.",
            },
        },
    }
    if has_ts:
        key["models"]["approved_detector_v1_ts"] = {
            "truth": "torchscript_twin",
            "sha256": digest[TORCHSCRIPT],
            "detail": "TorchScript trace of the approved model (unfused BatchNorm); behaviour equal up to float "
            "rounding. Loadable only by the trusted local adapter.",
        }
    kdir = Path(args.answer_keys)
    kdir.mkdir(parents=True, exist_ok=True)
    (kdir / "models.json").write_text(json.dumps(key, indent=2) + "\n", encoding="utf-8")
    for f, d in digest.items():
        print(f"{d}  {f}")
    print(f"tampered: {edit['tensor']}[{edit['index']}] {edit['before']:+.4f} -> {edit['after']:+.4f}")
    print(f"wrote {mdir / 'models.json'}, {mdir / 'trusted_models.json'}, {kdir / 'models.json'}")


if __name__ == "__main__":
    main()
