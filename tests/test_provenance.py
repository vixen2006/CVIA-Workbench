"""Tests for cvia.provenance: signed inference records, chain verification, tamper attribution, export bundle,
standalone verifier (cryptography and pure-Python RFC 8032 paths), OpenSSL interoperability, audit log.

Inference is run through a tiny ONNX detector built in-test with ``onnx.helper`` (grid_v1 output layout) on
bundled battery images, so records carry real float outputs from onnxruntime.
"""

from __future__ import annotations

import base64
import copy
import hashlib
import io
import json
import os
import pickle
import re
import shutil
import subprocess
import sys
import threading
import time
import zipfile
from pathlib import Path

import numpy as np
import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from cvia.core.canonical import canonical_json
from cvia.core.hashing import sha256_pixels
from cvia.core.imageio import load_rgb
from cvia.core.schemas import ModelInfo
from cvia.models.postprocess import InferenceConfig, decode, preprocess
from cvia.provenance import standalone_verify as sv
from cvia.provenance.audit_log import AuditLog, verify_audit_entries
from cvia.provenance.export import export_bundle
from cvia.provenance.keys import (
    KeyConfigurationError,
    SigningKey,
    key_file_path,
    key_id_for_public_pem,
    load_or_create_signing_key,
    raw_public_key_from_pem,
    reset_ephemeral_keys,
)
from cvia.provenance.records import (
    GENESIS_HASH,
    InferenceLog,
    ProvenanceService,
    UnparseableLine,
    build_payload,
    config_from_params,
    config_payload,
    detections_payload,
    input_payload,
    model_payload,
    output_payload,
    parse_jsonl,
    record_hash,
    to_jsonl,
    to_record_view,
)
from cvia.provenance.tamper import TAMPER_KINDS, make_tampered, run_tamper_demo, run_tamper_suite
from cvia.provenance.verify import (
    failing_checks,
    make_reexecutor,
    nonce_index,
    primary_failure,
    verify_records,
)

ROOT = Path(__file__).resolve().parent.parent
BATTERY = ROOT / "assets" / "battery"
PROV_DIR = ROOT / "cvia" / "provenance"

# RFC 8032 section 7.1 test vectors (TEST 1: empty message, TEST 2: one byte 0x72).
RFC8032 = [
    ("d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a", "",
     "e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e065224901555fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe24655141438e7a100b"),
    ("3d4017c3e843895a92b70aa74d1b7ebc9c982ccf2ec4968cc0cd55f12af4660c", "72",
     "92a009a9f0d4cab8720e820b5f642540a2b27b5416503f8fb3762223ebdb69da085ac1e43e15996e458f3613d0f11d8c387b2eaeb4302aeeb00d291612bb0c00"),
]


# ------------------------------------------------------------------------------------------ test model


def _tiny_detector(bias: float = -5.5) -> bytes:
    """AveragePool(16) + 1x1 Conv -> (1, 9, 10, 10): a deterministic grid_v1 detector for tests."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    w = np.zeros((9, 3, 1, 1), np.float32)
    w[0, :, 0, 0] = [4, 4, 4]
    w[5, 0, 0, 0], w[6, 1, 0, 0], w[7, 2, 0, 0] = 6, 6, 6
    w[8, :, 0, 0] = 2
    b = np.array([bias, 0, 0, 0, 0, 0, 0, 0, 0], np.float32)
    graph = helper.make_graph(
        [helper.make_node("AveragePool", ["images"], ["p"], kernel_shape=[16, 16], strides=[16, 16]),
         helper.make_node("Conv", ["p", "W", "B"], ["preds"])],
        "tiny",
        [helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, 160, 160])],
        [helper.make_tensor_value_info("preds", TensorProto.FLOAT, [1, 9, 10, 10])],
        [numpy_helper.from_array(w, "W"), numpy_helper.from_array(b, "B")],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    return model.SerializeToString()


class OnnxTestAdapter:
    """Duck-typed adapter (``infer(img, cfg)``) around onnxruntime, as cvia.models adapters provide."""

    def __init__(self, model_bytes: bytes):
        import onnxruntime as ort

        so = ort.SessionOptions()
        so.intra_op_num_threads = 1
        so.inter_op_num_threads = 1
        self.session = ort.InferenceSession(model_bytes, so, providers=["CPUExecutionProvider"])

    def infer(self, img: np.ndarray, cfg: InferenceConfig) -> list[dict]:
        raw = self.session.run(None, {"images": preprocess(img, cfg)})[0]
        return decode(raw, cfg, (img.shape[1], img.shape[0]))


def _model_info(model_bytes: bytes, model_id: str, approved: bool = True) -> ModelInfo:
    return ModelInfo(model_id=model_id, name=f"{model_id} detector", version="1.0", format="onnx",
                     sha256=hashlib.sha256(model_bytes).hexdigest(), size_bytes=len(model_bytes),
                     access_level="black_box", approved=approved)


@pytest.fixture(scope="module")
def world():
    """A signed 6-record log produced by real inference on battery images, plus everything needed to verify."""
    good = _tiny_detector()
    other = _tiny_detector(bias=-4.0)  # a "substituted" model with different behaviour
    adapter = OnnxTestAdapter(good)
    other_adapter = OnnxTestAdapter(other)
    info = _model_info(good, "approved-v1")
    other_info = _model_info(other, "vendor-v1.1", approved=False)
    key = SigningKey.generate()
    svc = ProvenanceService(key=key, persist=False)
    cfg = InferenceConfig()
    files = sorted(BATTERY.glob("*.png"))[:6]
    sources: dict[str, bytes] = {}
    for f in files:
        data = f.read_bytes()
        src = f"battery:{f.stem}"
        sources[src] = data
        svc.record_inference(adapter, info, load_rgb(data), src, cfg, input_bytes=data)
    envs = svc.envelopes()
    approved = {info.sha256: {"model_id": info.model_id, "name": info.name, "version": info.version}}
    return {
        "key": key, "svc": svc, "envs": envs, "cfg": cfg, "adapter": adapter, "other_adapter": other_adapter,
        "info": info, "other_info": other_info, "approved": approved, "sources": sources,
        "checkpoint": svc.checkpoint(), "pem": key.public_key_pem,
    }


def _resolver(sources):
    return lambda src: sources.get(src)


# ------------------------------------------------------------------------------------------ canonical payloads


def test_payload_canonical_form_is_stable_and_float_free():
    cfg = InferenceConfig()
    img = np.zeros((160, 160, 3), np.uint8)
    img[10:20, 30:40] = 200
    dets = [{"label": "vehicle", "score": 0.91234567, "bbox": [12.5, 30.004, 20.0, 11.0], "class_probs": [0.1]}]
    kw = {"log_id": "log-test", "sequence": 3, "prev_record_hash": "ab" * 32, "key_id": "0123456789abcdef",
              "input": input_payload(img, "battery:ref-03"),
              "model": {"model_id": "m", "name": "M", "sha256": "cd" * 32, "format": "onnx"},
              "config": config_payload(cfg), "output": output_payload(dets),
              "run_id": "7c9e6679-7425-40de-944b-e07fc1f90ae7", "nonce": "00112233445566778899aabbccddeeff",
              "timestamp": "2026-09-28T10:00:00.123456Z"}
    p1 = build_payload(**kw)
    p2 = build_payload(**{k: kw[k] for k in reversed(list(kw))})  # different construction order
    b1, b2 = canonical_json(p1), canonical_json(p2)
    assert b1 == b2
    assert b1 == json.dumps(p1, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")

    def _walk(o):
        if isinstance(o, dict):
            for v in o.values():
                yield from _walk(v)
        elif isinstance(o, list):
            for v in o:
                yield from _walk(v)
        else:
            yield o

    assert not any(isinstance(v, float) for v in _walk(p1))
    assert p1["output"]["detections"] == [
        {"label": "vehicle", "score": "0.912346", "bbox": ["12.50", "30.00", "20.00", "11.00"]}
    ]
    assert p1["config"]["params"]["conf_threshold"] == "0.3500"
    assert p1["config"]["sha256"] == hashlib.sha256(canonical_json(cfg.to_canonical())).hexdigest()
    assert p1["output"]["sha256"] == hashlib.sha256(canonical_json(p1["output"]["detections"])).hexdigest()
    assert p1["input"]["digest_kind"] == "decoded_pixels"
    assert p1["input"]["sha256"] == p1["input"]["pixels_sha256"] == sha256_pixels(img)
    # Golden digest: guards against any accidental change of the signed byte format.
    assert record_hash(p1) == hashlib.sha256(b1).hexdigest()
    assert record_hash(p1) == GOLDEN_RECORD_HASH


GOLDEN_RECORD_HASH = "7b3d58508fda209dcf456545899ad06235af9592c67f0aa26ab917f82694a456"


def test_input_digest_binds_exact_bytes_when_available():
    data = (BATTERY / "ref-00.png").read_bytes()
    img = load_rgb(data)
    inp = input_payload(img, "battery:ref-00", input_bytes=data)
    assert inp["digest_kind"] == "file_bytes"
    assert inp["sha256"] == hashlib.sha256(data).hexdigest()
    assert inp["pixels_sha256"] == sha256_pixels(img)
    assert (inp["width"], inp["height"]) == (img.shape[1], img.shape[0])
    with pytest.raises(ValueError):
        input_payload(img.astype(np.float32), "x")
    with pytest.raises(ValueError):
        detections_payload([{"label": "a", "score": float("nan"), "bbox": [0, 0, 1, 1]}])
    assert config_from_params(InferenceConfig(conf_threshold=0.5).to_canonical()) == InferenceConfig(conf_threshold=0.5)


def test_record_view_and_envelope_shape(world):
    env = world["envs"][0]
    assert set(env) == {"payload", "record_hash", "signature", "alg"}
    assert env["alg"] == "Ed25519"
    assert env["payload"]["prev_record_hash"] == GENESIS_HASH
    assert len(base64.b64decode(env["signature"])) == 64
    assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{6}Z", env["payload"]["timestamp"])
    assert re.fullmatch(r"[0-9a-f]{32}", env["payload"]["nonce"])
    view = to_record_view(env)
    assert view.sequence == 0 and view.model_sha256 == world["info"].sha256
    assert view.input_source.startswith("battery:")


# ------------------------------------------------------------------------------------------ valid chain


def test_valid_chain_passes_all_checks(world):
    res = verify_records(world["envs"], world["pem"], world["approved"], world["checkpoint"],
                         input_resolver=_resolver(world["sources"]),
                         reexecutor=make_reexecutor(lambda m: world["adapter"] if m["sha256"] == world["info"].sha256
                                                    else None, _resolver(world["sources"])))
    assert res.valid, res.summary
    assert res.n_records == res.n_valid == 6
    assert res.key_id == world["key"].key_id
    assert res.head_hash == world["envs"][-1]["record_hash"]
    assert res.checkpoint["status"] == "pass"
    for rv in res.records:
        statuses = {c.check: c.status for c in rv.checks}
        for chk in ("schema", "key", "signature", "record_hash", "output_digest", "config_digest", "model_approved",
                    "input_digest", "reexecution", "chain_link", "sequence", "replay"):
            assert statuses[chk] == "pass", (chk, rv.checks)
        assert rv.failures == []
    assert {c.check for c in res.records[-1].checks} >= {"checkpoint"}
    assert primary_failure(res) is None


def test_valid_chain_without_optional_inputs_reports_skips_honestly(world):
    res = verify_records(world["envs"], world["pem"])
    assert res.valid
    st = {c.check: c for c in res.records[0].checks}
    assert st["model_approved"].status == "skipped" and "registry" in st["model_approved"].detail
    assert st["input_digest"].status == "skipped"
    assert "checkpoint" in res.summary and "not assessed" in res.summary


# ------------------------------------------------------------------------------------------ tampering


@pytest.mark.parametrize("kind,expected,phrase", [
    ("alter_output", "output_digest", "output altered after signing"),
    ("swap_model", "model_approved", "model digest not approved"),
    ("alter_config", "config_digest", "config altered after signing"),
    ("replay", "replay", "replayed record: run_id/nonce already seen at sequence"),
    ("break_chain", "chain_link", "broken chain"),
])
def test_each_tamper_kind_is_rejected_for_the_correct_primary_reason(world, kind, expected, phrase):
    demo = run_tamper_demo(world["envs"], kind, world["pem"], world["approved"],
                           substitute_model_sha256=world["other_info"].sha256 if kind == "swap_model" else None)
    assert demo.expected_failure == expected
    assert demo.detected is True
    assert demo.verification.valid is False
    _idx, check, reason = primary_failure(demo.verification)
    assert check == expected, demo.detected_reasons
    assert phrase in reason
    assert phrase in demo.detected_reasons[0]
    assert demo.target_sequence is not None
    # untouched envelopes stay valid
    assert verify_records(world["envs"], world["pem"], world["approved"]).valid


def test_secondary_reasons_are_also_reported(world):
    out = run_tamper_demo(world["envs"], "alter_output", world["pem"], world["approved"])
    bad = [rv for rv in out.verification.records if not rv.valid]
    assert failing_checks(bad[0]) == ["output_digest", "signature", "record_hash"]
    # the successor is reported as a consequence of the alteration, not as a deletion
    assert failing_checks(bad[1]) == ["chain_link"]
    assert "chain link broken by alteration of record" in bad[1].failures[0]
    rep = run_tamper_demo(world["envs"], "replay", world["pem"], world["approved"])
    last = rep.verification.records[-1]
    sig = next(c for c in last.checks if c.check == "signature")
    assert sig.status == "pass"  # a replayed record is authentic — only uniqueness and the chain expose it
    assert failing_checks(last) == ["replay", "chain_link", "sequence"]
    brk = run_tamper_demo(world["envs"], "break_chain", world["pem"], world["approved"])
    first_bad = next(rv for rv in brk.verification.records if not rv.valid)
    assert failing_checks(first_bad) == ["chain_link", "sequence"]
    assert "record deleted" in first_bad.failures[0]
    assert sum(not rv.valid for rv in brk.verification.records) == 1


def test_recomputed_digests_are_still_caught_by_the_signature(world):
    envs, _title, _desc, expected = make_tampered(world["envs"], "alter_output", recompute_digests=True)
    assert expected == "signature"
    target = next(e for e, o in zip(envs, world["envs"], strict=True) if e != o)
    p = target["payload"]
    assert p["output"]["sha256"] == hashlib.sha256(canonical_json(p["output"]["detections"])).hexdigest()
    assert target["record_hash"] == record_hash(p)
    demo = run_tamper_demo(world["envs"], "alter_output", world["pem"], world["approved"], recompute_digests=True)
    assert demo.detected
    _, check, reason = primary_failure(demo.verification)
    assert check == "signature" and reason.startswith("signature invalid: record content changed after signing")
    rv = demo.verification.records[envs.index(target)]
    st = {c.check: c.status for c in rv.checks}
    assert st["output_digest"] == "pass" and st["record_hash"] == "pass" and st["signature"] == "fail"
    cfg_demo = run_tamper_demo(world["envs"], "alter_config", world["pem"], world["approved"], recompute_digests=True)
    assert cfg_demo.detected and cfg_demo.expected_failure == "signature"


def test_swap_model_without_registry_falls_back_to_signature(world):
    demo = run_tamper_demo(world["envs"], "swap_model", world["pem"], None)
    assert demo.expected_failure == "signature" and demo.detected
    assert "No approved-model registry" in demo.description


def test_tamper_suite_includes_control_and_all_kinds(world, tmp_path):
    from cvia.core.artifacts import ArtifactStore

    store = ArtifactStore(tmp_path / "art")
    suite = run_tamper_suite(world["envs"], world["pem"], world["approved"], store=store,
                             substitute_model_sha256=world["other_info"].sha256)
    kinds = [d.kind for d in suite]
    assert kinds[0] == "none" and suite[0].detected is False and suite[0].verification.valid
    assert set(TAMPER_KINDS) <= set(kinds) and kinds.count("alter_output") == 2
    assert all(d.detected for d in suite[1:])
    for d in suite[1:]:
        ns, name = d.tampered_log_uri.rsplit("/", 2)[-2:]
        data, ctype = store.get(ns, name)
        assert ctype == "application/x-ndjson" and data.count(b"\n") >= 5
    assert world["envs"] == world["svc"].envelopes()  # originals untouched


def test_signed_but_unapproved_model_is_flagged_while_signature_valid(world):
    svc = ProvenanceService(key=world["key"], persist=False)
    img = load_rgb((BATTERY / "ref-01.png").read_bytes())
    svc.record_inference(world["adapter"], world["info"], img, "battery:ref-01", world["cfg"])
    svc.record_inference(world["other_adapter"], world["other_info"], img, "battery:ref-01", world["cfg"])
    res = verify_records(svc.envelopes(), world["pem"], world["approved"])
    assert not res.valid and res.n_valid == 1
    rv = res.records[1]
    st = {c.check: c.status for c in rv.checks}
    assert st["signature"] == "pass" and st["chain_link"] == "pass" and st["model_approved"] == "fail"
    assert failing_checks(rv) == ["model_approved"]
    assert "model digest not approved" in rv.failures[0]
    assert "authentically signed" in rv.failures[0]


def test_reordering_is_detected(world):
    envs = copy.deepcopy(world["envs"])
    envs[2], envs[3] = envs[3], envs[2]
    res = verify_records(envs, world["pem"], world["approved"])
    assert not res.valid
    assert [rv.valid for rv in res.records] == [True, True, False, False, False, True]
    assert "reordered" in res.records[2].failures[0]
    assert any("out of order" in f for f in res.records[3].failures)
    assert not any("missing" in f for rv in res.records for f in rv.failures)  # reordering is not deletion
    assert all(next(c for c in rv.checks if c.check == "signature").status == "pass" for rv in res.records)


def test_head_deletion_is_detected(world):
    res = verify_records(world["envs"][1:], world["pem"])
    assert not res.valid
    _, check, reason = primary_failure(res)
    assert check == "chain_link" and "does not start from genesis" in reason
    assert any("chain starts at 1" in f for f in res.records[0].failures)


def test_checkpoint_detects_tail_truncation_and_rewrite(world):
    truncated = world["envs"][:-2]
    assert verify_records(truncated, world["pem"]).valid  # undetectable without a checkpoint — by design
    res = verify_records(truncated, world["pem"], checkpoint=world["checkpoint"])
    assert not res.valid and all(rv.valid for rv in res.records)
    assert res.checkpoint["status"] == "fail"
    assert any("tail truncation" in e and "2 newest record(s) missing" in e for e in res.errors)
    assert primary_failure(res)[1] == "checkpoint"
    # deleting the newest record via the tamper demo expects exactly this
    demo = run_tamper_demo(world["envs"], "break_chain", world["pem"], world["approved"],
                           target_sequence=5, checkpoint=world["checkpoint"])
    assert demo.expected_failure == "checkpoint" and demo.detected
    # an altered checkpoint is rejected
    cp = copy.deepcopy(world["checkpoint"])
    cp["payload"]["n_records"] = 4
    cp["payload"]["sequence"] = 3
    res = verify_records(truncated, world["pem"], checkpoint=cp)
    assert not res.valid and "checkpoint signature invalid" in res.errors[0]
    # history rewritten under the same log id and key: head mismatch
    log_b = InferenceLog(log_id=world["envs"][0]["payload"]["log_id"])
    for e in world["envs"]:
        p = e["payload"]
        log_b.append(world["key"], input=p["input"], model=p["model"], config=p["config"], output=p["output"])
    res = verify_records(log_b.envelopes(), world["pem"], checkpoint=world["checkpoint"])
    assert not res.valid and "checkpoint head mismatch" in res.errors[0]
    assert "checkpoint" in failing_checks(res.records[5])
    # records appended after the checkpoint are fine but noted as not covered by it
    log_c = InferenceLog()
    p = world["envs"][0]["payload"]
    parts = {"input": p["input"], "model": p["model"], "config": p["config"], "output": p["output"]}
    for _ in range(3):
        log_c.append(world["key"], **parts)
    early = log_c.checkpoint(world["key"])
    log_c.append(world["key"], **parts)
    res = verify_records(log_c.envelopes(), world["pem"], checkpoint=early)
    assert res.valid and "1 record(s) appended after the checkpoint" in res.checkpoint["detail"]


def test_replay_across_logs_with_seen_nonce_set(world):
    seen = nonce_index(world["envs"])
    assert len(seen) == 12
    # (a) the whole old log resubmitted later as if new: every record is authentic, only the seen-set exposes it
    res = verify_records(world["envs"], world["pem"], seen_nonces=seen)
    assert not res.valid and res.n_valid == 0
    assert all(failing_checks(rv) == ["replay"] for rv in res.records)
    assert "replayed record" in res.records[0].failures[0] and "across logs" in res.records[0].failures[0]
    # (b) one old record spliced into a fresh log
    svc2 = ProvenanceService(key=world["key"], persist=False)
    img = load_rgb((BATTERY / "ref-02.png").read_bytes())
    svc2.record_inference(world["adapter"], world["info"], img, "battery:ref-02", world["cfg"])
    spliced = svc2.envelopes() + [world["envs"][1]]
    res = verify_records(spliced, world["pem"], seen_nonces=set(seen))
    assert res.records[0].valid and not res.records[1].valid
    assert failing_checks(res.records[1])[0] == "replay"
    assert any("spliced in from another log" in f for f in res.records[1].failures)


def test_input_digest_recomputation(world):
    sources = dict(world["sources"])
    src = world["envs"][2]["payload"]["input"]["source"]
    ok = verify_records(world["envs"], world["pem"], input_resolver=_resolver(sources))
    assert ok.valid
    # decoded pixels are accepted too (checked against pixels_sha256)
    px = verify_records(world["envs"], world["pem"], input_resolver=lambda s: load_rgb(sources[s]))
    assert px.valid
    # modify the input after inference (one pixel)
    img = load_rgb(sources[src]).copy()
    img[5, 5, 0] ^= 0xFF
    res = verify_records(world["envs"], world["pem"],
                         input_resolver=lambda s: img if s == src else load_rgb(sources[s]))
    assert not res.valid and [rv.valid for rv in res.records].count(False) == 1
    rv = res.records[2]
    assert failing_checks(rv) == ["input_digest"]
    assert "input differs from the signed input" in rv.failures[0]
    assert next(c for c in rv.checks if c.check == "signature").status == "pass"
    # unavailable sources are skipped, not failed
    res = verify_records(world["envs"], world["pem"], input_resolver=lambda s: None)
    assert res.valid and all(next(c for c in rv.checks if c.check == "input_digest").status == "skipped"
                             for rv in res.records)


def test_reexecution_detects_a_different_model(world):
    sources = world["sources"]
    same = make_reexecutor(lambda m: world["adapter"], _resolver(sources))
    assert verify_records(world["envs"], world["pem"], reexecutor=same).valid
    other = make_reexecutor(lambda m: world["other_adapter"], _resolver(sources))
    res = verify_records(world["envs"], world["pem"], reexecutor=other)
    assert not res.valid
    failed = [rv for rv in res.records if not rv.valid]
    assert failed and all(failing_checks(rv) == ["reexecution"] for rv in failed)
    assert "does not reproduce the signed output" in failed[0].failures[0]


def test_wrong_key_and_malformed_records(world):
    other = SigningKey.generate()
    res = verify_records(world["envs"], other.public_key_pem)
    assert not res.valid and res.n_valid == 0
    assert primary_failure(res)[1] == "key"
    assert "signed by a different key" in res.records[0].failures[0]
    # floats smuggled into a payload, a non-JSON line and an unknown field are schema failures
    envs = copy.deepcopy(world["envs"])
    envs[1]["payload"]["output"]["detections"].append({"label": "x", "score": 0.5, "bbox": ["1.00"] * 4})
    envs[3]["payload"]["extra"] = "x"
    items = parse_jsonl(to_jsonl(envs[:4]) + b"{not json\n" + to_jsonl(envs[4:]))
    assert isinstance(items[4], UnparseableLine)
    res = verify_records(items, world["pem"])
    assert [failing_checks(rv)[:1] for rv in res.records][1] == ["schema"]
    assert "malformed record" in res.records[4].failures[0] and "not valid JSON" in res.records[4].failures[0]
    assert failing_checks(res.records[3]) == ["schema"]
    with pytest.raises(ValueError):
        parse_jsonl(b'{"a":1}\n{"a":2}\n', max_records=1)
    assert isinstance(parse_jsonl(b'{"a":1,"a":2}\n')[0], UnparseableLine)
    assert isinstance(parse_jsonl(b'{"a":NaN}\n')[0], UnparseableLine)
    assert not verify_records([], world["pem"]).valid
    assert "public key unusable" in verify_records(world["envs"], "garbage").errors[0]


def test_jsonl_round_trip_with_unicode_line_separators():
    key = SigningKey.generate()
    svc = ProvenanceService(key=key, persist=False)

    class Empty:
        def infer(self, im, cfg):
            return []

    info = {"model_id": "m", "name": "m", "sha256": "e" * 64, "format": "onnx"}
    img = np.zeros((8, 8, 3), np.uint8)
    svc.record_inference(Empty(), info, img, "camera\u2028A / \u0928\u093e\u0915\u093e", InferenceConfig())
    svc.record_inference(Empty(), info, img, "camera\u2029B", InferenceConfig())
    data = to_jsonl(svc.envelopes()).replace(b"\n", b"\r\n")  # CRLF as written by some Windows tools
    items = parse_jsonl(data)
    assert items == svc.envelopes()
    assert verify_records(items, key.public_key_pem).valid
    assert sv.verify_chain(sv.parse_jsonl(data.decode("utf-8")), raw_public_key_from_pem(key.public_key_pem))["valid"]


# ------------------------------------------------------------------------------------------ log mechanics


def test_log_persistence_resume_and_thread_safety(tmp_path, world):
    key = world["key"]
    log = InferenceLog(log_id="log-persist", directory=tmp_path)
    p = world["envs"][0]["payload"]
    parts = {"input": p["input"], "model": p["model"], "config": p["config"], "output": p["output"]}
    threads = [threading.Thread(target=lambda: [log.append(key, **parts) for _ in range(10)]) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(log) == 40
    lines = (tmp_path / "log-persist.jsonl").read_bytes()
    assert lines == log.to_jsonl()
    resumed = InferenceLog(log_id="log-persist", directory=tmp_path)
    assert resumed.head_hash() == log.head_hash() and len(resumed) == 40
    resumed.append(key, **parts)
    res = verify_records(parse_jsonl((tmp_path / "log-persist.jsonl").read_bytes()), key.public_key_pem)
    assert res.valid and res.n_records == 41
    with pytest.raises(ValueError):
        resumed.append(SigningKey.generate(), **parts)  # one log, one key
    with pytest.raises(ValueError):
        InferenceLog(log_id="../evil")
    env = log.envelopes()[0]
    env["payload"]["sequence"] = 99  # copies cannot mutate the stored log
    assert log.envelopes()[0]["payload"]["sequence"] == 0


def test_service_persists_under_data_dir():
    from cvia.config import get_settings

    svc = ProvenanceService()
    img = load_rgb((BATTERY / "ref-00.png").read_bytes())

    class Fixed:
        def infer(self, im, cfg):
            return [{"label": "vehicle", "score": 0.5, "bbox": [1, 2, 3, 4]}]

    info = {"model_id": "m", "name": "m", "sha256": "e" * 64, "format": "onnx"}
    env, dets = svc.record_inference(Fixed(), info, img, "battery:ref-00", InferenceConfig())
    assert dets[0]["score"] == 0.5 and env["payload"]["output"]["detections"][0]["score"] == "0.500000"
    path = get_settings().data_dir / "provenance" / f"{svc.log.log_id}.jsonl"
    assert path.is_file()
    assert svc.key.key_id == load_or_create_signing_key().key_id


# ------------------------------------------------------------------------------------------ keys


@pytest.fixture()
def local_mode(monkeypatch):
    """Key-file behaviour is specific to local mode (public mode never writes a key file)."""
    from cvia.config import reset_settings_cache

    monkeypatch.setenv("CVIA_MODE", "local")
    reset_settings_cache()


def test_local_key_persists_with_restricted_permissions(local_mode):
    k1 = load_or_create_signing_key()
    path = key_file_path()
    assert path.is_file() and k1.source == "generated_file"
    k2 = load_or_create_signing_key()
    assert k2.key_id == k1.key_id and k2.source == "file"
    assert k1.public_key_pem == k2.public_key_pem
    assert key_id_for_public_pem(k1.public_key_pem) == k1.key_id
    assert k1.key_id == hashlib.sha256(raw_public_key_from_pem(k1.public_key_pem)).hexdigest()[:16]
    assert (path.parent / "signing_key.pub.pem").read_text() == k1.public_key_pem
    if os.name == "posix":
        assert (path.stat().st_mode & 0o777) == 0o600
        assert (path.parent.stat().st_mode & 0o777) == 0o700
    assert "PRIVATE" not in repr(k1) and k1.key_id in repr(k1)
    with pytest.raises(TypeError):
        pickle.dumps(k1)


def test_corrupt_key_file_is_not_replaced(local_mode):
    path = key_file_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("not a key")
    with pytest.raises(KeyConfigurationError):
        load_or_create_signing_key()
    assert path.read_text() == "not a key"


@pytest.mark.parametrize("encoding", ["pem", "pem_escaped", "b64_der", "b64_seed"])
def test_env_key_takes_precedence(monkeypatch, encoding):
    from cvia.config import reset_settings_cache

    load_or_create_signing_key()  # a local key file exists…
    sk = Ed25519PrivateKey.generate()
    pem = sk.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                           serialization.NoEncryption()).decode()
    value = {
        "pem": pem,
        "pem_escaped": pem.replace("\n", "\\n"),
        "b64_der": base64.b64encode(sk.private_bytes(serialization.Encoding.DER, serialization.PrivateFormat.PKCS8,
                                                     serialization.NoEncryption())).decode(),
        "b64_seed": base64.b64encode(sk.private_bytes(serialization.Encoding.Raw, serialization.PrivateFormat.Raw,
                                                      serialization.NoEncryption())).decode(),
    }[encoding]
    monkeypatch.setenv("CVIA_SIGNING_KEY", value)
    reset_settings_cache()
    k = load_or_create_signing_key()
    raw = sk.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)
    assert k.source == "env" and k.key_id == hashlib.sha256(raw).hexdigest()[:16]  # …but env wins


def test_bad_env_key_error_does_not_echo_the_value(monkeypatch):
    from cvia.config import reset_settings_cache

    monkeypatch.setenv("CVIA_SIGNING_KEY", "c2VjcmV0LXZhbHVlLW5vdC1hLWtleQ==")
    reset_settings_cache()
    with pytest.raises(KeyConfigurationError) as ei:
        load_or_create_signing_key()
    assert "c2VjcmV0" not in str(ei.value)


def test_public_mode_uses_an_ephemeral_key(monkeypatch):
    from cvia.config import reset_settings_cache

    monkeypatch.setenv("CVIA_MODE", "public")
    reset_settings_cache()
    reset_ephemeral_keys()
    k1 = load_or_create_signing_key()
    k2 = load_or_create_signing_key()
    assert k1.source == "ephemeral" and k1.key_id == k2.key_id
    assert not key_file_path().exists()
    reset_ephemeral_keys()  # simulates a restart
    assert load_or_create_signing_key().key_id != k1.key_id


# ------------------------------------------------------------------------------------------ export bundle


def _bundle(world) -> tuple[bytes, dict[str, bytes]]:
    data = export_bundle(world["envs"], world["pem"], world["approved"], world["checkpoint"])
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        return data, {n: zf.read(n) for n in zf.namelist()}


def test_export_bundle_contents(world):
    data, files = _bundle(world)
    n = len(world["envs"])
    expected = {"records.jsonl", "public_key.pem", "approved_models.json", "checkpoint.json", "verify.py",
                "VERIFY.md", "SHA256SUMS", "checkpoint/payload.json", "checkpoint/checkpoint.sig"}
    expected |= {f"payloads/record-{i:06d}.json" for i in range(n)} | {f"sigs/record-{i:06d}.sig" for i in range(n)}
    assert set(files) == expected
    assert files["verify.py"] == (PROV_DIR / "standalone_verify.py").read_bytes()
    assert parse_jsonl(files["records.jsonl"]) == world["envs"]
    for i, env in enumerate(world["envs"]):
        assert files[f"payloads/record-{i:06d}.json"] == canonical_json(env["payload"])
        assert hashlib.sha256(files[f"payloads/record-{i:06d}.json"]).hexdigest() == env["record_hash"]
        assert files[f"sigs/record-{i:06d}.sig"] == base64.b64decode(env["signature"])
        assert len(files[f"sigs/record-{i:06d}.sig"]) == 64
    assert key_id_for_public_pem(files["public_key.pem"]) == world["key"].key_id
    assert world["info"].sha256 in json.loads(files["approved_models.json"])["models"]
    md = files["VERIFY.md"].decode()
    assert "python verify.py records.jsonl --pubkey public_key.pem --approved approved_models.json " \
           "--checkpoint checkpoint.json" in md
    assert "openssl pkeyutl -verify -pubin -inkey public_key.pem -rawin -in payloads/record-000000.json " \
           "-sigfile sigs/record-000000.sig" in md
    assert world["key"].fingerprint in md
    for line in files["SHA256SUMS"].decode().splitlines():
        digest, name = line.split("  ", 1)
        assert hashlib.sha256(files[name]).hexdigest() == digest
    # deterministic
    assert export_bundle(world["envs"], world["pem"], world["approved"], world["checkpoint"]) == data


def test_export_without_registry_or_checkpoint_documents_what_is_not_checked(world):
    data = export_bundle(world["envs"], world["pem"], None, None)
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        names = set(zf.namelist())
        md = zf.read("VERIFY.md").decode()
        approved = json.loads(zf.read("approved_models.json"))
    assert "checkpoint.json" not in names and not any(n.startswith("checkpoint/") for n in names)
    assert "python verify.py records.jsonl --pubkey public_key.pem\n" in md
    assert "deletion of the newest records cannot be detected" in md
    assert approved["models"] == {} and "No approved-model registry" in approved["note"]


def test_approved_registry_formats_are_normalised(world):
    from cvia.provenance.verify import normalize_approved

    d = world["info"].sha256
    as_registry = {d: {"model_id": "approved-v1", "name": "n", "version": "1"}}
    variants = [as_registry, {"schema": "cvia.approved-models/v1", "models": as_registry}, [d], [{"sha256": d.upper()}],
                {"approved-v1": {"sha256": d}}]
    for v in variants:
        assert set(normalize_approved(v)) == {d}
        assert verify_records(world["envs"], world["pem"], v).valid
    assert normalize_approved(None) is None


def test_export_contains_no_private_key_material(world):
    key = world["key"]
    raw_priv = key._sk.private_bytes(serialization.Encoding.Raw, serialization.PrivateFormat.Raw,
                                     serialization.NoEncryption())
    data, files = _bundle(world)
    for name, content in files.items():
        assert raw_priv not in content and base64.b64encode(raw_priv) not in content, name
        if name != "verify.py":
            assert b"PRIVATE KEY" not in content, name
    assert raw_priv not in data
    priv_pem = key._sk.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                     serialization.NoEncryption()).decode()
    with pytest.raises(ValueError):
        export_bundle(world["envs"], priv_pem, world["approved"], world["checkpoint"])


# ------------------------------------------------------------------------------------------ standalone verifier


@pytest.mark.parametrize("pub,msg,sig", RFC8032)
def test_pure_python_ed25519_rfc8032_vectors(pub, msg, sig):
    pk, m, s = bytes.fromhex(pub), bytes.fromhex(msg), bytes.fromhex(sig)
    assert sv.ed25519_verify_pure(pk, m, s)
    bad = bytearray(s)
    bad[5] ^= 1
    assert not sv.ed25519_verify_pure(pk, m, bytes(bad))
    assert not sv.ed25519_verify_pure(pk, m + b"x", s)
    # non-canonical S (S + L) must be rejected
    s_int = int.from_bytes(s[32:], "little") + sv._L
    assert not sv.ed25519_verify_pure(pk, m, s[:32] + s_int.to_bytes(32, "little"))


def test_pure_python_matches_cryptography_on_random_signatures():
    rng = np.random.default_rng(7)
    for _ in range(6):
        sk = Ed25519PrivateKey.generate()
        pk = sk.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)
        msg = rng.integers(0, 256, size=int(rng.integers(0, 300)), dtype=np.uint8).tobytes()
        sig = sk.sign(msg)
        assert sv.ed25519_verify_pure(pk, msg, sig)
        assert not sv.ed25519_verify_pure(pk, msg + b"\x00", sig)
    _crypto_fn, name = sv.get_verifier()
    assert name == "cryptography"
    assert sv.get_verifier(force_pure=True)[1].startswith("pure-python")


def _prod_view(res):
    return [(rv.valid, failing_checks(rv)) for rv in res.records], res.valid


def _standalone_view(res):
    rank = {c: i for i, c in enumerate(sv.PRIORITY)}
    view = [(r["valid"], sorted({f["check"] for f in r["failures"]}, key=rank.get)) for r in res["records"]]
    return view, res["valid"]


@pytest.mark.parametrize("pure", [False, True])
def test_standalone_agrees_with_verify_records(world, pure):
    raw = raw_public_key_from_pem(world["pem"])
    cases = [("valid", copy.deepcopy(world["envs"]), None)]
    for kind in TAMPER_KINDS:
        envs, _, _, _ = make_tampered(world["envs"], kind)
        cases.append((kind, envs, None))
    envs, *_ = make_tampered(world["envs"], "alter_output", recompute_digests=True)
    cases.append(("alter_output_recomputed", envs, None))
    reordered = copy.deepcopy(world["envs"])
    reordered[1], reordered[2] = reordered[2], reordered[1]
    cases.append(("reordered", reordered, None))
    cases.append(("truncated", world["envs"][:-1], world["checkpoint"]))
    for name, envs, cp in cases:
        prod = verify_records(envs, world["pem"], world["approved"], cp)
        alone = sv.verify_chain(json.loads(json.dumps(envs)), raw, sv.load_approved(world["approved"]), cp,
                                force_pure=pure)
        assert _standalone_view(alone) == _prod_view(prod), name
        assert alone["backend"].startswith("pure-python" if pure else "cryptography")
        assert bool(alone["errors"]) == bool(prod.errors), name


def _run_verify_py(cwd: Path, *args: str, block_cryptography: bool = False) -> subprocess.CompletedProcess:
    if block_cryptography:
        code = ("import sys, runpy; sys.modules['cryptography'] = None; "
                f"sys.argv = ['verify.py'] + {list(args)!r}; runpy.run_path('verify.py', run_name='__main__')")
        cmd = [sys.executable, "-I", "-c", code]
    else:
        cmd = [sys.executable, "verify.py", *args]
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=120, env=env, check=False)


def _extract(files: dict[str, bytes], dest: Path) -> None:
    for name, content in files.items():
        (dest / name).parent.mkdir(parents=True, exist_ok=True)
        (dest / name).write_bytes(content)


def test_standalone_cli_exit_codes_and_output(world, tmp_path, capsys, monkeypatch):
    _, files = _bundle(world)
    _extract(files, tmp_path)
    monkeypatch.chdir(tmp_path)
    args = ["records.jsonl", "--pubkey", "public_key.pem", "--approved", "approved_models.json",
            "--checkpoint", "checkpoint.json"]
    assert sv.main(args + ["--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["valid"] and out["n_valid"] == len(world["envs"]) and out["backend"] == "cryptography"
    assert out["key_id"] == world["key"].key_id and out["checkpoint"]["status"] == "pass"
    assert sv.main(args + ["--pure-python"]) == 0
    text = capsys.readouterr().out
    assert "RESULT: VALID" in text and "pure-python" in text and world["key"].fingerprint in text
    tampered, *_ = make_tampered(world["envs"], "alter_output")
    (tmp_path / "records.jsonl").write_bytes(to_jsonl(tampered))
    assert sv.main(args) == 1
    text = capsys.readouterr().out
    assert "output altered after signing" in text and "RESULT: INVALID" in text
    (tmp_path / "records.jsonl").write_bytes(to_jsonl(world["envs"][:-1]))
    assert sv.main(args) == 1
    assert "tail truncation" in capsys.readouterr().out
    assert sv.main(["records.jsonl", "--pubkey", "missing.pem"]) == 2
    (tmp_path / "priv.pem").write_text("-----BEGIN PRIVATE KEY-----\nAA==\n-----END PRIVATE KEY-----\n")
    assert sv.main(["records.jsonl", "--pubkey", "priv.pem"]) == 2


def test_bundled_verify_py_runs_standalone_without_cryptography(world, tmp_path):
    """End to end from the extracted bundle, in a separate isolated interpreter that cannot import cvia."""
    _, files = _bundle(world)
    _extract(files, tmp_path)
    args = ["records.jsonl", "--pubkey", "public_key.pem", "--approved", "approved_models.json",
            "--checkpoint", "checkpoint.json"]
    pure = _run_verify_py(tmp_path, *args, "--json", block_cryptography=True)
    assert pure.returncode == 0, pure.stderr
    out = json.loads(pure.stdout)
    assert out["valid"] and out["backend"].startswith("pure-python")
    tampered, *_ = make_tampered(world["envs"], "swap_model")
    (tmp_path / "records.jsonl").write_bytes(to_jsonl(tampered))
    bad = _run_verify_py(tmp_path, *args)
    assert bad.returncode == 1, bad.stderr
    assert "model digest not approved" in bad.stdout and "RESULT: INVALID" in bad.stdout


# ------------------------------------------------------------------------------------------ OpenSSL


def _openssl() -> str | None:
    candidates = [shutil.which("openssl"), r"C:\gcc-15.2.0\bin\openssl.exe"]
    for c in candidates:
        if not c or not Path(c).exists():
            continue
        try:
            v = subprocess.run([c, "version"], capture_output=True, text=True, timeout=30, check=False)
        except OSError:
            continue
        m = re.search(r"OpenSSL (\d+)\.", v.stdout)
        if v.returncode == 0 and m and int(m.group(1)) >= 3:
            return c
    return None


def test_openssl_verifies_exported_payload_signatures(world, tmp_path):
    exe = _openssl()
    if exe is None:
        pytest.skip("no OpenSSL >= 3.0 binary available (needed for pkeyutl -rawin with Ed25519)")
    _, files = _bundle(world)
    for name, content in files.items():
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_bytes(content)

    def check(payload: str, sig: str) -> subprocess.CompletedProcess:
        return subprocess.run([exe, "pkeyutl", "-verify", "-pubin", "-inkey", "public_key.pem", "-rawin",
                               "-in", payload, "-sigfile", sig], cwd=tmp_path, capture_output=True, text=True,
                              check=False, timeout=60)

    n = len(world["envs"])
    for i in sorted({0, n // 2, n - 1}):
        r = check(f"payloads/record-{i:06d}.json", f"sigs/record-{i:06d}.sig")
        assert r.returncode == 0 and "Signature Verified Successfully" in r.stdout, r.stdout + r.stderr
    r = check("checkpoint/payload.json", "checkpoint/checkpoint.sig")
    assert r.returncode == 0, r.stdout + r.stderr
    tampered = files["payloads/record-000002.json"].replace(b'"sequence":2', b'"sequence":7')
    (tmp_path / "payloads" / "record-000002.json").write_bytes(tampered)
    r = check("payloads/record-000002.json", "sigs/record-000002.sig")
    assert r.returncode != 0 and "Signature Verified Successfully" not in r.stdout


# ------------------------------------------------------------------------------------------ audit log


def test_audit_log_chain_and_tamper_detection(tmp_path):
    key = SigningKey.generate()
    log = AuditLog(key=key, path=tmp_path / "audit.jsonl")
    log.append("dataset.audit.completed", "audit-1", {"risk": 71.25, "flags": [0.5, 2], "n": 3})
    log.append("model.comparison.completed", "cmp-1", {"verdict": "substituted"})
    log.append("provenance.verified", "log-1", {"valid": True, "ratio": 1 / 3})
    ok, detail = log.verify()
    assert ok, detail
    entries = log.entries()
    assert entries[0].details["risk"] == "71.250000" and entries[0].details["flags"] == ["0.500000", 2]
    assert entries[0].prev_hash == GENESIS_HASH and entries[1].prev_hash == entries[0].entry_hash
    assert log.head() == entries[-1].entry_hash
    # JSONL round trip + reload from disk
    parsed = [json.loads(line) for line in log.to_jsonl().splitlines()]
    assert verify_audit_entries(parsed, key.public_key_pem) == (True, detail)
    assert AuditLog(key=key, path=tmp_path / "audit.jsonl").head() == log.head()
    # edited details
    edited = copy.deepcopy(parsed)
    edited[1]["details"]["verdict"] = "identical"
    ok, why = verify_audit_entries(edited, key.public_key_pem)
    assert not ok and "edited after signing" in why and "sequence 1" in why
    # edited and hash recomputed -> signature
    body = {k: edited[1][k] for k in ("sequence", "timestamp", "event", "subject", "details", "prev_hash", "key_id")}
    edited[1]["entry_hash"] = hashlib.sha256(canonical_json(body)).hexdigest()
    ok, why = verify_audit_entries(edited, key.public_key_pem)
    assert not ok and "signature invalid" in why
    # deletion / reordering
    ok, why = verify_audit_entries([parsed[0], parsed[2]], key.public_key_pem)
    assert not ok and ("deleted" in why or "broken chain" in why)
    ok, why = verify_audit_entries([parsed[1], parsed[0], parsed[2]], key.public_key_pem)
    assert not ok
    # tail truncation only against an expected head
    assert verify_audit_entries(parsed[:2], key.public_key_pem)[0]
    ok, why = verify_audit_entries(parsed[:2], key.public_key_pem, expected_head=log.head())
    assert not ok and "newest entries deleted" in why
    # wrong key
    assert not verify_audit_entries(parsed, SigningKey.generate().public_key_pem)[0]
    with pytest.raises(ValueError):
        log.append("", "x", {})


# ------------------------------------------------------------------------------------------ hostile input / edge cases


def _small_log(n: int = 5, key: SigningKey | None = None) -> tuple[SigningKey, InferenceLog]:
    key = key or SigningKey.generate()
    log = InferenceLog()
    img = np.zeros((16, 16, 3), np.uint8)
    parts = {"input": input_payload(img, "synthetic:zeros"),
                 "model": model_payload({"model_id": "m", "name": "m", "sha256": "a" * 64, "format": "onnx"}),
                 "config": config_payload(InferenceConfig())}
    for i in range(n):
        dets = [{"label": "vehicle", "score": 0.5 + i / 100, "bbox": [1.0, 2.0, 3.0, 4.0]}]
        log.append(key, output=output_payload(dets), **parts)
    return key, log


def _assert_agree(envs, pem, approved=None, cp=None):
    """verify_records and the standalone verifier give the same per-record verdicts and failing checks."""
    prod = verify_records(envs, pem, approved, cp)
    alone = sv.verify_chain(json.loads(json.dumps(envs)), raw_public_key_from_pem(pem),
                            sv.load_approved(approved) if approved is not None else None, cp)
    assert _standalone_view(alone) == _prod_view(prod)
    assert bool(alone["errors"]) == bool(prod.errors)
    return prod, alone


def test_hostile_records_are_reported_as_schema_failures_not_raised():
    key, log = _small_log(2)
    base = log.envelopes()

    def mutated(fn) -> str:
        e = copy.deepcopy(base[1])
        fn(e)
        return json.dumps(e, ensure_ascii=True)  # an unpaired surrogate travels as a "\ud800" JSON escape

    lines = [
        json.dumps(base[0]),
        json.dumps({"__line_error__": "ab"}),  # looked like the standalone verifier's internal marker
        "[" * 50_000 + "]" * 50_000,  # exhausts the JSON parser's recursion limit
        mutated(lambda e: e["payload"]["input"].__setitem__("source", "\ud800")),
        mutated(lambda e: e["payload"]["config"]["params"].__setitem__("resize", "\udfff")),
        mutated(lambda e: e.__setitem__("record_hash", e["record_hash"] + "\n")),
        mutated(lambda e: e["payload"].__setitem__("key_id", e["payload"]["key_id"] + "\n")),
        mutated(lambda e: e["payload"]["output"]["detections"][0].__setitem__("score", "٠.٥")),
        mutated(lambda e: e["payload"]["output"]["detections"][0].__setitem__("score", 0.5)),
    ]
    text = "\n".join(lines) + "\n"
    prod = verify_records(parse_jsonl(text.encode("ascii")), key.public_key_pem)
    alone = sv.verify_chain(sv.parse_jsonl(text), raw_public_key_from_pem(key.public_key_pem))
    assert prod.records[0].valid and not prod.valid and not alone["valid"]
    for rv in prod.records[1:]:
        assert failing_checks(rv) == ["schema"], rv.failures
    assert _standalone_view(alone) == _prod_view(prod)
    assert "nesting too deep" in prod.records[2].failures[0]
    assert "not valid Unicode" in prod.records[3].failures[0]
    assert "not float-free canonical JSON" in prod.records[4].failures[0]
    # checkpoints with the wrong types are malformed, not crashes
    cp = log.checkpoint(key)
    for broken in ({**cp, "signature": 5}, {**cp, "payload": {**cp["payload"], "log_id": 7}}, [], {"payload": None}):
        res = verify_records(base, key.public_key_pem, checkpoint=broken)
        assert not res.valid and "checkpoint malformed" in res.errors[0]
        assert "checkpoint malformed" in sv.verify_chain(base, raw_public_key_from_pem(key.public_key_pem),
                                                         None, broken)["errors"][0]
    # the audit log verifier treats the same content the same way
    audit = AuditLog(key=key)
    audit.append("provenance.verified", "log-1", {"valid": True})
    entries = [e.model_dump() for e in audit.entries()]
    entries[0]["details"]["valid"] = "\ud800"
    ok, why = verify_audit_entries(entries, key.public_key_pem)
    assert not ok and "not canonical" in why


def test_standalone_cli_survives_hostile_files_and_a_narrow_console(tmp_path):
    key, log = _small_log(3)
    envs = log.envelopes()
    envs[1]["payload"]["log_id"] = "log-नाका"  # non-ASCII text ends up in a failure reason
    text = "\n".join(json.dumps(e, ensure_ascii=True) for e in envs) + "\n" + "[" * 50_000 + "\n"
    (tmp_path / "records.jsonl").write_text(text, encoding="ascii")
    (tmp_path / "public_key.pem").write_text(key.public_key_pem, encoding="ascii")
    (tmp_path / "verify.py").write_bytes((PROV_DIR / "standalone_verify.py").read_bytes())
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env["PYTHONIOENCODING"] = "cp1252"  # a console that cannot print Devanagari
    r = subprocess.run([sys.executable, "verify.py", "records.jsonl", "--pubkey", "public_key.pem"], cwd=tmp_path,
                       capture_output=True, text=True, timeout=120, env=env, encoding="cp1252", check=False)
    assert r.returncode == 1, r.stderr
    assert "RESULT: INVALID" in r.stdout and "Traceback" not in r.stderr
    assert "\\u0928" in r.stdout  # escaped rather than crashing the report
    (tmp_path / "cp.json").write_text("[" * 50_000, encoding="ascii")
    r = subprocess.run([sys.executable, "verify.py", "records.jsonl", "--pubkey", "public_key.pem",
                        "--checkpoint", "cp.json"], cwd=tmp_path, capture_output=True, text=True, timeout=120,
                       env=env, check=False)
    assert r.returncode == 2 and "nesting too deep" in r.stderr


def test_foreign_records_are_attributed_once_and_do_not_break_the_genuine_chain():
    key, log_a = _small_log(5)
    _, log_b = _small_log(2, key=key)
    a, b = log_a.envelopes(), log_b.envelopes()
    pem = key.public_key_pem
    # (1) a record of another log prepended: only that record is flagged
    prod, _ = _assert_agree([b[0]] + a, pem)
    assert [rv.valid for rv in prod.records] == [False] + [True] * 5
    assert failing_checks(prod.records[0]) == ["chain_link"]
    assert "spliced in from another log" in prod.records[0].failures[0]
    # (2) record #2 replaced by a foreign record: the foreign record is flagged, the displaced one shows as deleted
    prod, _ = _assert_agree(a[:2] + [b[1]] + a[3:], pem)
    assert [rv.valid for rv in prod.records] == [True, True, False, False, True]
    assert "spliced in from another log" in prod.records[2].failures[0]
    assert "1 record(s) between sequence 1 and 3 are missing (record deleted)" in prod.records[3].failures[0]
    # (3) a valid checkpoint names the log being verified even when another log's records are the majority
    _, log_c = _small_log(1, key=key)
    c = log_c.envelopes()
    prod, _ = _assert_agree(c + b, pem)
    assert [rv.valid for rv in prod.records] == [False, True, True]
    prod, _ = _assert_agree(c + b, pem, cp=log_c.checkpoint(key))
    assert [rv.valid for rv in prod.records] == [True, False, False]
    assert prod.checkpoint["status"] == "pass"


def test_wrong_key_does_not_turn_a_deletion_into_an_alteration():
    _key, log = _small_log(5)
    envs = log.envelopes()
    del envs[2]
    prod, _ = _assert_agree(envs, SigningKey.generate().public_key_pem)
    link = next(c for c in prod.records[2].checks if c.check == "chain_link")
    assert link.status == "fail" and "record deleted" in link.detail
    assert not any("alteration" in f for rv in prod.records for f in rv.failures)


def test_huge_sequence_gaps_are_counted_exactly_without_scanning():
    """A crafted log with enormous sequence jumps must not cost work proportional to the gaps."""
    from cvia.provenance.records import seal

    key = SigningKey.generate()
    img = np.zeros((8, 8, 3), np.uint8)
    parts = {"input": input_payload(img, "synthetic:zeros"),
                 "model": model_payload({"model_id": "m", "name": "m", "sha256": "a" * 64, "format": "onnx"}),
                 "config": config_payload(InferenceConfig()), "output": output_payload([])}
    envs, prev = [], GENESIS_HASH
    step = 10**12
    for i in range(300):
        env = seal(build_payload(log_id="log-gaps", sequence=i * step, prev_record_hash=prev, key_id=key.key_id,
                                 **parts), key)
        envs.append(env)
        prev = env["record_hash"]
    t0 = time.perf_counter()
    prod = verify_records(envs, key.public_key_pem)
    alone = sv.verify_chain(envs, raw_public_key_from_pem(key.public_key_pem))
    elapsed = time.perf_counter() - t0
    assert _standalone_view(alone) == _prod_view(prod)
    assert prod.records[0].valid and not any(rv.valid for rv in prod.records[1:])
    assert f"({step - 1} record(s) missing" in prod.records[1].failures[0]
    assert elapsed < 10.0  # a per-gap scan would be ~3e14 iterations; the old 10 000-step cap was ~3e6


def test_reexecution_output_that_cannot_be_signed_is_skipped_not_raised(world):
    bad = [{"label": "vehicle", "score": float("nan"), "bbox": [0.0, 0.0, 1.0, 1.0]}]
    res = verify_records(world["envs"], world["pem"], reexecutor=lambda p: bad)
    assert res.valid
    for rv in res.records:
        chk = next(c for c in rv.checks if c.check == "reexecution")
        assert chk.status == "skipped" and "signed form" in chk.detail


def test_empty_and_single_record_logs():
    key = SigningKey.generate()
    pem, raw = key.public_key_pem, raw_public_key_from_pem(key.public_key_pem)
    assert run_tamper_suite([], pem) == []
    with pytest.raises(ValueError):
        make_tampered([], "replay")
    res = verify_records([], pem)
    assert not res.valid and primary_failure(res) == (None, "schema", "no records supplied")
    empty = InferenceLog()
    cp = empty.checkpoint(key)
    assert cp["payload"]["n_records"] == 0 and cp["payload"]["head_hash"] == GENESIS_HASH
    res = verify_records([], pem, checkpoint=cp)
    assert not res.valid and res.checkpoint["status"] == "pass"
    assert not sv.verify_chain([], raw, None, cp)["valid"]
    with zipfile.ZipFile(io.BytesIO(export_bundle([], pem, None, cp))) as zf:
        assert "records: 0" in zf.read("VERIFY.md").decode()
    # one record: every applicable tamper kind is detected; break_chain needs three records and is omitted
    _, log = _small_log(1, key=key)
    suite = run_tamper_suite(log.envelopes(), pem, {"a" * 64: {}})
    assert [d.kind for d in suite] == ["none", "alter_output", "alter_output", "swap_model", "alter_config", "replay"]
    assert suite[0].verification.valid and all(d.detected for d in suite[1:])


def test_checkpoint_is_bound_to_the_log_key_and_export_validates_inputs():
    key, log = _small_log(2)
    with pytest.raises(ValueError):
        log.checkpoint(SigningKey.generate())
    envs = log.envelopes()
    pem = key.public_key_pem
    cp = log.checkpoint(key)
    for broken in ({"signature": cp["signature"]}, {**cp, "signature": 5}, {**cp, "signature": "AAAA"}):
        with pytest.raises(ValueError):
            export_bundle(envs, pem, None, broken)
    with zipfile.ZipFile(io.BytesIO(export_bundle((e for e in envs), pem, None, cp))) as zf:  # any iterable
        assert {"payloads/record-000000.json", "payloads/record-000001.json"} <= set(zf.namelist())
    # an innocent mention of the words in a record field does not block the export; PEM armour does
    img = np.zeros((8, 8, 3), np.uint8)
    for source, allowed in (("upload:PRIVATE KEY inventory.png", True),
                            ("-----BEGIN PRIVATE KEY-----MC4CAQ", False)):
        lg = InferenceLog()
        lg.append(key, input=input_payload(img, source), model=envs[0]["payload"]["model"],
                  config=envs[0]["payload"]["config"], output=output_payload([]))
        if allowed:
            export_bundle(lg.envelopes(), pem, None, None)
        else:
            with pytest.raises(ValueError, match="private key"):
                export_bundle(lg.envelopes(), pem, None, None)


def test_standalone_verifier_parses_as_python_3_8():
    """VERIFY.md promises Python 3.8+; the verifier must not use newer syntax."""
    import ast

    ast.parse((PROV_DIR / "standalone_verify.py").read_text(encoding="utf-8"), feature_version=(3, 8))


# ------------------------------------------------------------------------------------------ hygiene / performance


def test_provenance_never_references_answer_keys_or_scenarios():
    for path in PROV_DIR.rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        assert "answer_key" not in text, path
        assert "cvia.scenarios" not in text, path


def test_standalone_verifier_is_stdlib_only():
    import ast

    tree = ast.parse((PROV_DIR / "standalone_verify.py").read_text(encoding="utf-8"))
    mods = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            mods.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            mods.add(node.module.split(".")[0])
    stdlib = set(sys.stdlib_module_names)
    assert mods - stdlib == {"cryptography"}  # optional, guarded import


def _cpu_calibration_s() -> float:
    """CPU time of a fixed pure-Python workload (~0.2 s on an unloaded 2020s x86 core)."""
    t = time.process_time()
    sum(range(10_000_000))
    return time.process_time() - t


@pytest.mark.slow
def test_verify_1000_records_performance():
    key = SigningKey.generate()
    log = InferenceLog()
    img = np.zeros((160, 160, 3), np.uint8)
    parts = {"input": input_payload(img, "synthetic:zeros"),
                 "model": model_payload({"model_id": "m", "name": "m", "sha256": "a" * 64, "format": "onnx"}),
                 "config": config_payload(InferenceConfig())}
    out = output_payload([{"label": "vehicle", "score": 0.9, "bbox": [1.0, 2.0, 30.0, 40.0]}] * 3)
    for _ in range(1000):
        log.append(key, output=out, **parts)
    envs = log.envelopes()
    cp = log.checkpoint(key)
    calib = _cpu_calibration_s()
    t0 = time.perf_counter()
    res = verify_records(envs, key.public_key_pem, {"a" * 64: {}}, cp)
    elapsed = time.perf_counter() - t0
    assert res.valid and res.n_valid == 1000
    # Budget: 2 s on an unloaded machine; scaled when the test host is slower/contended (CPU calibration).
    budget = 2.0 * max(1.0, calib / 0.25)
    print(f"verify 1000 records: {elapsed:.2f} s (calibration {calib:.2f} s, budget {budget:.2f} s)")
    assert elapsed < budget
