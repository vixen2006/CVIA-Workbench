"""Pipeline, job manager and result store tests.

The seeded-run test replaces the audit's recovered triggers to prove the model step never falls back to the
scenario's planted trigger: without a recovered trigger the transplant probe is ``not_assessed`` with the reason.
"""

from __future__ import annotations

import dataclasses
import json
import threading
import time
from pathlib import Path

import pytest

from cvia.core.schemas import RunSummary
from cvia.jobs import JobBusyError, JobHandle, JobManager, JobTimeout
from cvia.pipeline import (
    SCENARIO_STEPS,
    ScenarioInputError,
    choose_tamper_target,
    run_scenario,
    select_candidate_trigger,
    tamper_primary_check,
    validate_request,
)
from cvia.store import ResultStore


def _ctx(tmp_path: Path, mode: str = "local"):
    from cvia.config import LOCAL_LIMITS, PUBLIC_LIMITS, get_settings
    from cvia.context import AppContext

    s = get_settings()
    s = dataclasses.replace(s, mode=mode, data_dir=tmp_path / "data",
                            limits=PUBLIC_LIMITS if mode == "public" else LOCAL_LIMITS,
                            allow_torch=False if mode == "public" else s.allow_torch)
    return AppContext(s)


# ---------------------------------------------------------------------------------------------- validation


def test_validate_request_bounds():
    assert validate_request("clean", None, None, public=True) == 64
    assert validate_request("attack", 0, 16, public=True) == 16
    assert validate_request("attack", 2**31 - 1, 512, public=False) == 512
    for args in [("other", None, None, False), ("clean", -1, None, False), ("clean", 2**31, None, False),
                 ("clean", True, None, False), ("attack", 5, 65, True), ("attack", 5, 4, False),
                 ("clean", None, 16, False)]:
        with pytest.raises(ScenarioInputError):
            validate_request(*args[:3], public=args[3])


# ---------------------------------------------------------------------------------------------- jobs


def test_job_manager_steps_durations_and_result():
    jm = JobManager(workers=1)

    def fn(h: JobHandle):
        h.step("a")
        time.sleep(0.05)
        h.done("a", "first")
        h.progress(0.5)
        h.step("b")
        h.skip("b", "not applicable")
        return {"x": 1}

    st = jm.submit("t", fn, [("a", "Step A"), ("b", "Step B")])
    assert st.status in ("queued", "running")
    final = jm.wait(st.job_id, timeout=10)
    assert final.status == "done" and final.result == {"x": 1} and final.progress == 1.0
    a, b = final.steps
    assert a.status == "done" and a.duration_s >= 0.04 and a.detail == "first"
    assert b.status == "skipped" and b.detail == "not applicable"
    jm.shutdown()


def test_job_manager_failure_and_exclusive_mode():
    jm = JobManager(workers=1, exclusive=True)
    gate = threading.Event()

    def slow(h):
        h.step("s")
        gate.wait(10)
        raise RuntimeError("boom")

    st = jm.submit("t", slow, [("s", "S")])
    with pytest.raises(JobBusyError):
        jm.submit("t", lambda h: {}, [])
    assert jm.busy() and jm.active_count() == 1
    gate.set()
    final = jm.wait(st.job_id, timeout=10)
    assert final.status == "error" and "boom" in final.error
    assert final.steps[0].status == "error" and final.steps[0].duration_s is not None
    assert not jm.busy()
    jm.submit("t", lambda h: {}, [])  # accepted again
    jm.shutdown()


def test_job_manager_cooperative_timeout_and_retention():
    jm = JobManager(workers=1, timeout_s=0.05, keep=3)

    def fn(h):
        h.step("s")
        time.sleep(0.1)
        h.progress(0.5)  # deadline checked here
        return {}

    st = jm.submit("t", fn, [("s", "S")])
    final = jm.wait(st.job_id, timeout=10)
    assert final.status == "error" and "time budget" in final.error
    ids = []
    for _ in range(5):
        s2 = jm.submit("t", lambda h: {}, [])
        jm.wait(s2.job_id, timeout=10)
        ids.append(s2.job_id)
    assert len(jm.list()) <= 3 and jm.get(ids[-1]) is not None
    jm.shutdown()
    with pytest.raises(JobTimeout):
        h = JobHandle.standalone("x", [("s", "S")], timeout_s=0.0001)
        time.sleep(0.05)  # > one tick of the Windows monotonic clock (~15.6 ms)
        h.step("s")


# ---------------------------------------------------------------------------------------------- store


def test_result_store_lru_persistence_and_eviction(tmp_path):
    evicted = []
    st = ResultStore(tmp_path / "results", persist=True, capacity={"runs": 2},
                     on_evict=lambda kind, key, e: evicted.append((kind, key)))
    runs = [RunSummary(run_id=f"run-{i}", scenario="clean", created_at="t", status="done") for i in range(3)]
    for r in runs:
        st.put("runs", r.run_id, r)
    assert [r.run_id for r in st.values("runs")] == ["run-2", "run-1"]
    assert evicted == [("runs", "run-0")]
    assert (tmp_path / "results" / "runs" / "run-0.json").is_file()  # local mirror is kept
    st.update("runs", "run-1", runs[1].model_copy(update={"status": "error"}))
    assert st.get("runs", "run-1").status == "error"
    assert [r.run_id for r in st.values("runs")] == ["run-2", "run-1"]  # update keeps recency
    with pytest.raises(ValueError):
        st.put("runs", "../evil", runs[0])
    assert st.get("runs", "../evil") is None


def test_public_store_deletes_evicted_report_files(tmp_path):
    st = ResultStore(tmp_path / "results", persist=False, capacity={"reports": 1})
    r = RunSummary(run_id="run-a", scenario="clean", created_at="t", status="done")
    f1 = st.put_report("run-a", r, b"{}", "<html></html>", b"PK")
    assert f1.report_json.read_bytes() == b"{}" and f1.bundle_zip.read_bytes() == b"PK"
    assert not (tmp_path / "results" / "runs").exists()  # no JSON mirror in public mode
    st.put_report("run-b", r, b"{}", "<html></html>", b"PK")
    assert not f1.directory.exists() and st.report_files("run-a") is None


# ---------------------------------------------------------------------------------------------- helpers


def _signed_log(n: int):
    from cvia.core.findings import utc_now_iso  # noqa: F401 - ensure core imports
    from cvia.provenance.keys import SigningKey
    from cvia.provenance.records import InferenceLog, ProvenanceService

    key = SigningKey.generate()
    svc = ProvenanceService(key=key, log=InferenceLog())

    class Info:
        model_id, name, format = "m", "m", "onnx"
        sha256 = "a" * 64

    class Cfg:
        def to_canonical(self):
            return {"conf_threshold": "0.3500", "classes": ["vehicle", "building"]}

    import numpy as np

    for i in range(n):
        img = np.full((8, 8, 3), i, np.uint8)
        svc.record_output(Info(), img, f"test:{i}", Cfg(),
                          [{"label": "vehicle", "score": 0.9, "bbox": [1.0, 1.0, 2.0, 2.0]}] if i % 2 == 0 else [])
    return key, svc.envelopes(), svc.checkpoint(), {"a" * 64: {"model_id": "m"}}


def test_tamper_target_and_primary_checks():
    from cvia.provenance.tamper import TAMPER_KINDS, run_tamper_demo
    from cvia.provenance.verify import verify_records

    key, envs, cp, approved = _signed_log(6)
    v = verify_records(envs, key.public_key_pem, approved, cp)
    assert v.valid
    target = choose_tamper_target(envs, v, approved)
    assert target is not None and target != 5 and envs[target]["payload"]["output"]["detections"]
    expected = {"alter_output": "output_digest", "swap_model": "model_approved", "alter_config": "config_digest",
                "replay": "replay", "break_chain": "chain_link"}
    for kind in TAMPER_KINDS:
        t = run_tamper_demo(envs, kind, key.public_key_pem, approved, target_sequence=target, checkpoint=cp)
        assert t.detected, kind
        assert tamper_primary_check(t) == expected[kind], kind
    # nothing to target when no record is both valid and approved
    assert choose_tamper_target(envs, v, {}) is None


def test_select_candidate_trigger_never_substitutes(tmp_path):
    from cvia.core.schemas import CandidateTrigger, DatasetAuditResult, DatasetSummary, PatternCluster

    ctx = _ctx(tmp_path)
    ds = DatasetSummary(name="d", manifest_sha256="0" * 64, n_images=0, n_annotations=0, categories=[],
                        contributors=[], formats=[], submissions=[])
    audit = DatasetAuditResult(audit_id="audit-x", created_at="t", dataset=ds, detectors=[], findings=[],
                               contributors=[])
    trig, reason = select_candidate_trigger(ctx, audit)
    assert trig is None and "recovered no suspicious repeated pattern" in reason
    cluster = PatternCluster(cluster_id="p1", support_images=5, n_occurrences=5, tightness=0.9, complexity=0.5,
                             rarity=0.9, contributors={"A": 5}, source_concentration=1.0, source_enrichment_p=1e-6,
                             label_association={}, placement="inside_box", inside_box_fraction=1.0, suspicion=0.8,
                             suspicious=True)
    ct = CandidateTrigger(trigger_id="t1", cluster_id="p1", source_audit_id="audit-x", size=[8, 8],
                          uri="/api/artifacts/audit-x/missing.png", pixels_sha256="0" * 64, placement="inside_box")
    audit2 = audit.model_copy(update={"pattern_clusters": [cluster], "candidate_triggers": [ct]})
    trig, reason = select_candidate_trigger(ctx, audit2)
    assert trig is None and "could not be loaded" in reason and "no other trigger" in reason
    ctx.close()


# ---------------------------------------------------------------------------------------------- end to end


def test_seeded_attack_run_without_recovered_trigger(tmp_path, monkeypatch):
    """Small seeded attack run; the audit's triggers are withheld -> probe not assessed, never a fallback."""
    import cvia.detectors.audit as audit_mod

    real = audit_mod.run_dataset_audit

    def no_triggers(*a, **kw):
        out = real(*a, **kw)
        res = out.result.model_copy(update={
            "candidate_triggers": [],
            "pattern_clusters": [c.model_copy(update={"suspicious": False}) for c in out.result.pattern_clusters]})
        return audit_mod.AuditOutput(result=res, image_paths=out.image_paths)

    monkeypatch.setattr(audit_mod, "run_dataset_audit", no_triggers)
    ctx = _ctx(tmp_path)
    handle = JobHandle.standalone("scenario", SCENARIO_STEPS)
    run = run_scenario(ctx, "attack", 5, handle, n_per_contributor=16)
    assert run.status == "done" and run.seed == 5 and run.runtime_s > 0
    durations = handle.durations()
    assert list(durations) == [k for k, _ in SCENARIO_STEPS]
    assert all(v is not None and v >= 0 for v in durations.values())
    assert abs(sum(durations.values()) - run.runtime_s) < max(2.0, 0.2 * run.runtime_s)

    cmp_ = ctx.store.get("comparisons", run.model_comparison_id)
    assert cmp_.trigger_probe is None
    probe = next(c for c in cmp_.checks if c.check_id == "blackbox.trigger_probe")
    assert probe.status == "not_assessed"
    assert run.dataset_audit_id in probe.not_assessed_reason and "no other trigger" in probe.not_assessed_reason
    from cvia.models.compare import result_digest

    assert cmp_.result_digest == result_digest(cmp_)  # digest recomputed after the reason was made specific

    # answer key written apart from the dataset and never inside it
    keys = list((ctx.data_dir / "answer_keys").glob("*.json"))
    assert len(keys) == 1 and keys[0].name == "seed-5-attack-n16.json"
    scen = ctx.data_dir / "scenarios" / "seed-5-attack-n16"
    assert scen.is_dir() and not list(scen.rglob("*answer*"))

    # audit-log trail of the run, signed and verified in the report
    events = [e.event for e in ctx.audit_log.entries()]
    assert events == ["scenario.started", "dataset.audit.completed", "model.comparison.completed",
                      "provenance.chain.verified", "provenance.tamper.tested", "shift.assessed", "shift.assessed",
                      "report.generated"]
    started = ctx.audit_log.entries()[0].details
    assert started["source"] == "generated" and started["generator_seed"] == 5
    assert "answer_key" not in json.dumps({k: v for k, v in started.items() if k != "answer_key_file"})
    report = ctx.store.get("reports", run.run_id)
    from cvia.reporting import verify_report_signature

    files = ctx.store.report_files(run.run_id)
    assert verify_report_signature(files.report_json.read_bytes(), ctx.public_key_pem)
    assert report.reproducibility["audit_log_verification"]["status"] == "verified"
    assert report.run.seed == 5 and report.run.scenario == "attack"
    assert ctx.current_provenance().log_id == run.provenance_log_id
    ids = [run.run_id, run.dataset_audit_id, run.model_comparison_id, run.provenance_log_id, run.report_id,
           *run.shift_ids]
    assert len(set(ids)) == len(ids)
    ctx.close()


def test_failed_step_marks_run_and_job(tmp_path, monkeypatch):
    import cvia.detectors.audit as audit_mod
    from cvia.pipeline import scenario_job

    def broken(*a, **kw):
        raise RuntimeError("detector crashed")

    monkeypatch.setattr(audit_mod, "run_dataset_audit", broken)
    ctx = _ctx(tmp_path)
    fn, run_id = scenario_job(ctx, "clean", None)
    st = ctx.jobs.submit("scenario", fn, SCENARIO_STEPS)
    final = ctx.jobs.wait(st.job_id, timeout=120)
    assert final.status == "error" and "detector crashed" in final.error
    steps = {s.key: s for s in final.steps}
    assert steps["load"].status == "done" and steps["audit"].status == "error"
    assert steps["report"].status == "pending"
    run = ctx.store.get("runs", run_id)
    assert run.status == "error"
    assert [e.event for e in ctx.audit_log.entries()][-1] == "scenario.failed"
    ctx.close()


def test_report_embeds_bounded_audit_log_slice():
    from types import SimpleNamespace

    from cvia.pipeline import REPORT_FULL_AUDIT_LOG_MAX, report_audit_entries

    def e(i, event="x", subject="s"):
        return SimpleNamespace(sequence=i, event=event, subject=subject)

    short = [e(i) for i in range(5)]
    assert report_audit_entries(short, "run-1") == short  # whole chain from genesis -> fully verifiable
    long = [e(i) for i in range(REPORT_FULL_AUDIT_LOG_MAX + 50)]
    long[REPORT_FULL_AUDIT_LOG_MAX + 10] = e(REPORT_FULL_AUDIT_LOG_MAX + 10, "scenario.started", "run-1")
    sl = report_audit_entries(long, "run-1")
    assert sl[0].event == "scenario.started" and len(sl) == 40  # contiguous suffix from this run's start
    assert len(report_audit_entries(long, "run-other")) == REPORT_FULL_AUDIT_LOG_MAX


def test_public_audit_log_is_bounded(tmp_path, monkeypatch):
    import cvia.context as context_mod

    monkeypatch.setattr(context_mod, "MAX_AUDIT_ENTRIES_PUBLIC", 3)
    ctx = _ctx(tmp_path, "public")
    for i in range(3):
        ctx.audit("test.event", f"s{i}", {"i": i})
    assert len(ctx.audit_log) == 3 and ctx.audit_log.verify()[0]
    ctx.audit("test.event", "s3", {"i": 3})
    assert len(ctx.audit_log) == 1 and ctx.audit_log.entries()[0].sequence == 0  # a new chain was started
    assert ctx.audit_log.verify()[0]
    ctx.close()
