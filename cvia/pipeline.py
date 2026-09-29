"""End-to-end scenario pipeline (docs/dev/API_CONTRACT.md, "Pipeline").

``run_scenario(ctx, scenario, seed, handle) -> RunSummary`` runs, in order (JobStep keys / labels):

1. ``load``       Load contributions & reference - bundled ``assets/scenarios/demo-<scenario>`` (seed ``None``) or a
                  generated scenario (``build_scenario(seed, ...)``; its answer key is written to
                  ``<data_dir>/answer_keys/`` and is never read by this module or passed to analysis code).
2. ``audit``      Dataset integrity audit against the declared reference.
3. ``model``      Model integrity: approved reference vs the scenario's candidate (clean: the deployed copy of the
                  approved model; attack: the vendor update) at white-box access. The **first suspicious
                  CandidateTrigger recovered by this run's audit** is transplanted into the battery; if the audit
                  recovered none, the probe is ``not_assessed`` with that reason (the scenario's planted trigger is
                  never used - the pipeline does not know it).
4. ``provenance`` A new signed inference log: the approved model on 6 battery reference scenes (+ attack: 2 records
                  by the deployed candidate - valid signatures, unapproved model); verified against the approved
                  registry with a signed checkpoint, input re-hashing and re-execution; the 5 tamper demonstrations
                  on copies, targeting a valid record of the approved model.
5. ``shift``      Distribution-shift assessment of two incoming batches (clean: batch-a, batch-b; attack: batch-b,
                  batch-f) against the reference.
6. ``report``     Signed assurance report, self-contained HTML, verification bundle.

Each step appends a signed :class:`~cvia.provenance.audit_log.AuditLog` entry (``scenario.started``,
``dataset.audit.completed``, ``model.comparison.completed``, ``provenance.chain.verified``,
``provenance.tamper.tested``, ``shift.assessed``, ``report.generated``) carrying input and result digests. Step
wall times are measured into ``JobStep.duration_s``; ``RunSummary.runtime_s`` is the whole run.

Which *candidate model* and which *batches* each scenario uses is part of the scenario definition (like choosing
test inputs); nothing about the planted attacks (contributor, trigger, location) is known to this module.
"""

from __future__ import annotations

import hashlib
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from cvia.core.canonical import canonical_json, digest_json
from cvia.core.findings import new_id, utc_now_iso
from cvia.core.schemas import (
    AssuranceReport,
    CandidateTrigger,
    ChainVerificationResult,
    DatasetAuditResult,
    ModelComparisonResult,
    RunSummary,
    ShiftResult,
    TamperDemoResult,
)
from cvia.jobs import JobHandle

log = logging.getLogger("cvia.pipeline")

SCENARIOS = ("clean", "attack")
SCENARIO_STEPS: list[tuple[str, str]] = [
    ("load", "Load contributions & reference"),
    ("audit", "Dataset integrity audit"),
    ("model", "Model integrity"),
    ("provenance", "Signed inference & verification"),
    ("shift", "Distribution-shift assessment"),
    ("report", "Assurance report"),
]
# share of the overall progress bar per step (roughly proportional to measured runtimes)
STEP_WEIGHTS = {"load": 0.04, "audit": 0.46, "model": 0.14, "provenance": 0.04, "shift": 0.26, "report": 0.06}

REFERENCE_MODEL = "approved_detector_v1"
CANDIDATE_MODEL = {"clean": "approved_detector_v1", "attack": "vendor_update_v1_1"}
SHIFT_BATCHES = {"clean": ("batch-a",), "attack": ("batch-b", "batch-f")}
N_APPROVED_RECORDS = 6
N_CANDIDATE_RECORDS = 2
ACCESS_LEVEL = "white_box"
MAX_SEED = 2**31 - 1
DEFAULT_N_PER_CONTRIBUTOR = 64
PUBLIC_MAX_N_PER_CONTRIBUTOR = 64
LOCAL_MAX_N_PER_CONTRIBUTOR = 512
MIN_N_PER_CONTRIBUTOR = 8
REPORT_FULL_AUDIT_LOG_MAX = 1000


class ScenarioInputError(ValueError):
    """Invalid scenario request (unknown scenario, seed out of range, size above the deployment bound)."""


@dataclass
class _Progress:
    handle: JobHandle
    done: set[str] = field(default_factory=set)

    def base(self, key: str) -> float:
        return sum(STEP_WEIGHTS[k] for k, _ in SCENARIO_STEPS if k in self.done)

    def within(self, key: str, frac: float) -> None:
        self.handle.progress(self.base(key) + STEP_WEIGHTS[key] * min(max(frac, 0.0), 1.0))

    def finish(self, key: str) -> None:
        self.done.add(key)
        self.handle.progress(self.base(key))


def validate_request(scenario: str, seed: int | None, n_per_contributor: int | None, public: bool) -> int:
    if scenario not in SCENARIOS:
        raise ScenarioInputError(f"unknown scenario {scenario!r}; expected one of {', '.join(SCENARIOS)}")
    if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed <= MAX_SEED):
        raise ScenarioInputError(f"seed must be an integer in [0, {MAX_SEED}] or null (bundled demo data)")
    n = DEFAULT_N_PER_CONTRIBUTOR if n_per_contributor is None else n_per_contributor
    cap = PUBLIC_MAX_N_PER_CONTRIBUTOR if public else LOCAL_MAX_N_PER_CONTRIBUTOR
    if isinstance(n, bool) or not isinstance(n, int) or not MIN_N_PER_CONTRIBUTOR <= n <= cap:
        raise ScenarioInputError(
            f"n_per_contributor must be an integer in [{MIN_N_PER_CONTRIBUTOR}, {cap}]"
            + (" in public mode" if public else ""))
    if seed is None and n_per_contributor not in (None, DEFAULT_N_PER_CONTRIBUTOR):
        raise ScenarioInputError("n_per_contributor applies only to generated (seeded) scenarios")
    return n


def _log_step(run_id: str, key: str, dur: float, detail: str) -> None:
    log.info("run %s step %-10s %7.2f s  %s", run_id, key, dur, detail)


def _audit_details(**kw: Any) -> dict[str, Any]:
    return {k: v for k, v in kw.items() if v is not None}


# ---------------------------------------------------------------------------------------------- step helpers


def _load_dataset(ctx, scenario: str, seed: int | None, n: int, limits) -> tuple[Any, dict[str, Any], Callable]:
    """Returns (dataset, provenance-of-input details, unlock callable)."""
    from cvia.datasets.loader import load_collection

    if seed is None:
        root = ctx.settings.assets_dir / "scenarios" / f"demo-{scenario}"
        ds = load_collection(root, name=f"demo-{scenario}", limits=limits)
        return ds, {"source": "bundled", "dataset_dir": f"assets/scenarios/demo-{scenario}"}, (lambda: None)
    from cvia.scenarios.build import build_scenario

    tag = f"seed-{seed}-{scenario}" + ("" if n == DEFAULT_N_PER_CONTRIBUTOR else f"-n{n}")
    out_dir = ctx.data_dir / "scenarios" / tag
    key_path = ctx.data_dir / "answer_keys" / f"{tag}.json"
    lock = ctx.scenario_lock(tag)
    lock.acquire()  # held through the audit: a concurrent run of the same seed must not rewrite the files
    try:
        t0 = time.perf_counter()
        build_scenario(seed, scenario, out_dir, key_path=key_path, name=tag, n_per_contributor=n)
        gen_s = time.perf_counter() - t0
        ds = load_collection(out_dir, name=tag, limits=limits)
    except BaseException:
        lock.release()
        raise
    # The answer key path is recorded (so an evaluator can find it) but its content is never read here.
    return ds, {"source": "generated", "generator_seed": seed, "n_per_contributor": n, "generated_in_s":
                round(gen_s, 2), "answer_key_file": f"answer_keys/{tag}.json"}, lock.release


def select_candidate_trigger(ctx, audit: DatasetAuditResult) -> tuple[tuple[CandidateTrigger, Any] | None, str]:
    """First CandidateTrigger of a *suspicious* pattern cluster recovered by ``audit`` (+ its verified pixels).

    Returns ``(None, reason)`` when the audit recovered none or its stored pattern fails verification. There is
    deliberately no fallback to any known/planted trigger.
    """
    from cvia.detectors.audit import load_candidate_trigger

    suspicious = {c.cluster_id for c in audit.pattern_clusters if c.suspicious}
    triggers = [t for t in audit.candidate_triggers if t.cluster_id in suspicious]
    if not triggers:
        return None, (f"the dataset audit {audit.audit_id} of this run recovered no suspicious repeated pattern "
                      f"({len(audit.pattern_clusters)} pattern cluster(s), none suspicious), so there is no "
                      "recovered trigger to transplant; no other trigger is ever substituted")
    trig = triggers[0]
    try:
        px = load_candidate_trigger(ctx.artifacts, trig)
    except (FileNotFoundError, ValueError, OSError) as e:
        return None, (f"the candidate trigger {trig.trigger_id} recovered by audit {audit.audit_id} could not be "
                      f"loaded for probing ({e}); no other trigger is substituted")
    return (trig, px), f"candidate trigger {trig.trigger_id} (cluster {trig.cluster_id}) from audit {audit.audit_id}"


def explain_missing_trigger(cmp: ModelComparisonResult, reason: str) -> ModelComparisonResult:
    """Replace the generic 'no trigger supplied' reason of the probe check with the run-specific one."""
    from cvia.models.compare import result_digest

    checks = []
    changed = False
    for c in cmp.checks:
        if c.check_id == "blackbox.trigger_probe" and c.status == "not_assessed" and cmp.trigger_probe is None:
            generic = c.not_assessed_reason or ""
            if generic.startswith("no candidate trigger was supplied"):
                c = c.model_copy(update={"not_assessed_reason": reason})
                changed = True
        checks.append(c)
    if not changed:
        return cmp
    out = cmp.model_copy(update={"checks": checks})
    return out.model_copy(update={"result_digest": result_digest(out)})


def compare_for_api(ctx, reference_id: str, candidate_id: str, access_level: str, comparison_id: str,
                    trigger_audit: DatasetAuditResult | None,
                    progress: Callable[[str, float], None] | None = None) -> ModelComparisonResult:
    """Shared by the pipeline and ``POST /api/models/compare``: comparison with an audit-recovered trigger."""
    from cvia.models.compare import compare_models

    trig, note = (None, "no dataset audit was selected as the source of a candidate trigger")
    if trigger_audit is not None:
        trig, note = select_candidate_trigger(ctx, trigger_audit)
    battery = None
    try:
        battery = ctx.battery()
    except ValueError as e:  # BatteryIntegrityError: compare_models reports the black-box checks not assessed
        log.error("model battery failed verification: %s", e)
    res = compare_models(ctx.registry, reference_id, candidate_id, access_level, comparison_id, store=ctx.artifacts,
                         candidate_trigger=trig, battery=battery, progress=progress)
    if trig is None:
        res = explain_missing_trigger(res, note)
    return res


def choose_tamper_target(envelopes: list[dict], verification: ChainVerificationResult,
                         approved: dict[str, dict]) -> int | None:
    """A record that verified and was produced by an approved model; not the newest (so that deleting it is a
    broken chain, not tail truncation), preferring one with detections and near the middle of the log."""
    valid = {rv.index for rv in verification.records if rv.valid}
    n = len(envelopes)
    cands = []
    for i, env in enumerate(envelopes):
        p = env.get("payload", {})
        if i in valid and i < n - 1 and p.get("model", {}).get("sha256") in approved:
            has_dets = bool(p.get("output", {}).get("detections"))
            cands.append((not has_dets, abs(i - (n - 1) // 2), i, p.get("sequence")))
    if not cands:
        return None
    return min(cands)[3]


def tamper_primary_check(t: TamperDemoResult) -> str | None:
    """Most specific failing check of the tampered record (the one the demo modified / appended)."""
    from cvia.provenance.verify import failing_checks

    recs = t.verification.records
    if not recs or t.target_sequence is None:
        return None
    if t.kind == "replay":  # the appended copy is the last record (its original stays valid)
        rv = recs[-1]
    elif t.kind == "break_chain":  # the record after the deleted one carries the broken link
        rv = next((r for r in recs if r.sequence is not None and r.sequence > t.target_sequence), None)
    else:
        rv = next((r for r in recs if r.sequence == t.target_sequence), None)
    if rv is None or rv.valid:
        return None
    fc = failing_checks(rv)
    return fc[0] if fc else None


def run_provenance(ctx, run_id: str, scenario: str, candidate_id: str | None) -> dict[str, Any]:
    """Signed inference on the battery, verification of the log and the 5 tamper demonstrations."""
    from cvia.models.adapters import config_for
    from cvia.provenance.records import InferenceLog, ProvenanceService
    from cvia.provenance.tamper import TAMPER_KINDS, run_tamper_demo
    from cvia.provenance.verify import make_reexecutor, verify_records

    battery = ctx.battery()
    scenes = battery.reference_scenes()
    svc = ProvenanceService(key=ctx.signing_key, log=InferenceLog(directory=ctx.provenance_dir()))
    reg = ctx.registry
    ref_info = reg.get(REFERENCE_MODEL)
    ref_ad = reg.adapter(REFERENCE_MODEL)
    ref_cfg = config_for(ref_ad, None)
    for item in scenes[:N_APPROVED_RECORDS]:
        svc.record_inference(ref_ad, ref_info, item.image, f"battery:{item.id}", ref_cfg)
    cand_info = None
    if scenario == "attack" and candidate_id is not None and candidate_id != REFERENCE_MODEL:
        cand_info = reg.get(candidate_id)
        cand_ad = reg.adapter(candidate_id)
        cand_cfg = config_for(cand_ad, None)
        for item in scenes[N_APPROVED_RECORDS:N_APPROVED_RECORDS + N_CANDIDATE_RECORDS]:
            svc.record_inference(cand_ad, cand_info, item.image, f"battery:{item.id}", cand_cfg)
    checkpoint = svc.checkpoint()
    envelopes = svc.envelopes()
    approved = reg.approved_digests()
    pem = ctx.public_key_pem
    reexec = make_reexecutor(ctx.adapter_for_model, ctx.input_resolver)
    verification = verify_records(envelopes, pem, approved, checkpoint, input_resolver=ctx.input_resolver,
                                  reexecutor=reexec)
    target = choose_tamper_target(envelopes, verification, approved)
    subst = cand_info.sha256 if cand_info is not None and not cand_info.approved else None
    tests: list[TamperDemoResult] = []
    for kind in TAMPER_KINDS:
        tests.append(run_tamper_demo(envelopes, kind, pem, approved, target_sequence=target,
                                     substitute_model_sha256=subst, checkpoint=checkpoint, store=ctx.artifacts,
                                     namespace=f"tamper-{run_id}"))
    return {"service": svc, "envelopes": envelopes, "checkpoint": checkpoint, "approved": approved,
            "verification": verification, "tamper_tests": tests, "target": target}


def report_audit_entries(entries: list, run_id: str) -> list:
    """Audit-log entries a report embeds: the whole chain from genesis while it is short (the builder can then
    verify every entry signature: status ``verified``); otherwise the contiguous suffix starting at this run's
    ``scenario.started`` entry (links, sequence and head still checked: status ``linked``), so report size stays
    bounded on a long-running instance."""
    if len(entries) <= REPORT_FULL_AUDIT_LOG_MAX:
        return entries
    for i in range(len(entries) - 1, -1, -1):
        if entries[i].event == "scenario.started" and entries[i].subject == run_id:
            return entries[i:]
    return entries[-REPORT_FULL_AUDIT_LOG_MAX:]


def verification_digest(v: ChainVerificationResult) -> str:
    return digest_json(v.model_dump(mode="json", exclude={"verified_at"}))


# ---------------------------------------------------------------------------------------------- the pipeline


def run_scenario(ctx, scenario: str, seed: int | None, handle: JobHandle | None = None, *,
                 n_per_contributor: int | None = None, run_id: str | None = None) -> RunSummary:
    """Run the full offline pipeline for ``scenario`` (see module docstring). Returns the final RunSummary."""
    from cvia.detectors.audit import run_dataset_audit
    from cvia.models.registry import UnknownModelError
    from cvia.reporting import (
        build_report,
        evidence_uris,
        export_report_bundle,
        render_html,
        report_body_digest,
        verify_report_signature,
    )
    from cvia.shift import assess_shift

    s = ctx.settings
    n = validate_request(scenario, seed, n_per_contributor, s.is_public)
    h = handle or JobHandle.standalone("scenario", SCENARIO_STEPS)
    prog = _Progress(h)
    run_id = run_id or new_id("run")
    t_run = time.perf_counter()
    run = RunSummary(run_id=run_id, scenario=scenario, seed=seed, created_at=utc_now_iso(), status="running")
    ctx.store.put("runs", run_id, run)
    current = "load"
    unlock: Callable[[], None] = lambda: None
    durations: dict[str, float] = {}

    def upd(**kw: Any) -> None:
        nonlocal run
        run = run.model_copy(update=kw)
        ctx.store.update("runs", run_id, run)

    def finish(key: str, detail: str) -> None:
        durations[key] = h.done(key, detail)
        prog.finish(key)
        _log_step(run_id, key, durations[key], detail)

    try:
        # 1. load ------------------------------------------------------------------------------------------
        h.step("load")
        dataset, source, unlock = _load_dataset(ctx, scenario, seed, n, s.limits)
        reference = ctx.reference()
        ref_set = ctx.reference_set()
        prog.within("load", 0.8)
        assets = ctx.assets_status()
        ctx.audit("scenario.started", run_id, _audit_details(
            run_id=run_id, scenario=scenario, seed=seed, mode=s.mode, **source,
            dataset_name=dataset.name, dataset_manifest_sha256=dataset.manifest_sha256,
            n_images=len(dataset.images), contributors=list(dataset.contributors),
            reference_name=reference.summary.name, reference_manifest_sha256=reference.summary.manifest_sha256,
            assets_manifest_digest=(assets or {}).get("digest"),
            assets_manifest_ok=(assets or {}).get("ok")))
        finish("load", f"{len(dataset.images)} images from {len(dataset.contributors)} contributors "
                       f"({source['source']}); reference: {reference.summary.n_images} images")

        # 2. audit -----------------------------------------------------------------------------------------
        current = "audit"
        h.step("audit")
        audit_id = new_id("audit")
        try:
            out = run_dataset_audit(dataset, ref_set, audit_id, store=ctx.artifacts,
                                    progress=lambda _stage, frac: prog.within("audit", frac))
        finally:
            unlock()
            unlock = lambda: None
        audit = out.result
        ctx.store.put("audits", audit_id, audit, extra={"image_paths": out.image_paths})
        upd(dataset_audit_id=audit_id)
        top = max(audit.contributors, key=lambda c: (c.risk_score, c.contributor), default=None)
        ctx.audit("dataset.audit.completed", audit_id, _audit_details(
            run_id=run_id, dataset_manifest_sha256=audit.dataset.manifest_sha256,
            reference_manifest_sha256=audit.reference.manifest_sha256 if audit.reference else None,
            parameters_digest=digest_json(audit.parameters), result_digest=audit.result_digest,
            n_images=audit.dataset.n_images, n_findings=len(audit.findings),
            n_pattern_clusters=len(audit.pattern_clusters), n_candidate_triggers=len(audit.candidate_triggers),
            contributor_risk={c.contributor: round(c.risk_score, 1) for c in audit.contributors}))
        finish("audit", (f"{audit.dataset.n_images} images, {len(audit.findings)} findings; highest contributor "
                         f"risk {top.contributor} {top.risk_score:.1f} ({top.band})") if top else
               f"{audit.dataset.n_images} images, {len(audit.findings)} findings")

        # 3. model -----------------------------------------------------------------------------------------
        current = "model"
        h.step("model")
        cand_id = CANDIDATE_MODEL[scenario]
        comparison: ModelComparisonResult | None = None
        try:
            cmp_id = new_id("cmp")
            comparison = compare_for_api(ctx, REFERENCE_MODEL, cand_id, ACCESS_LEVEL, cmp_id, audit,
                                         progress=lambda _n, f: prog.within("model", f))
        except UnknownModelError as e:
            h.skip("model", f"not assessed: {e} is not registered (bundled model missing or failed validation)")
            prog.finish("model")
            cand_id = None
        if comparison is not None:
            ctx.store.put("comparisons", comparison.comparison_id, comparison)
            upd(model_comparison_id=comparison.comparison_id)
            tp = comparison.trigger_probe
            ctx.audit("model.comparison.completed", comparison.comparison_id, _audit_details(
                run_id=run_id, reference_model=comparison.reference.model_id,
                reference_sha256=comparison.reference.sha256, candidate_model=comparison.candidate.model_id,
                candidate_sha256=comparison.candidate.sha256, access_level=comparison.access_level,
                battery_digest=comparison.fingerprint.battery_digest if comparison.fingerprint else None,
                trigger_source_audit=tp.source_audit_id if tp else None,
                trigger_id=tp.trigger_id if tp else None,
                trigger_pixels_sha256=next((t.pixels_sha256 for t in audit.candidate_triggers
                                            if tp and t.trigger_id == tp.trigger_id), None),
                verdict=comparison.verdict, result_digest=comparison.result_digest))
            probe = "trigger probe run" if tp else "trigger probe not assessed"
            finish("model", f"{comparison.reference.model_id} vs {comparison.candidate.model_id}: "
                            f"{comparison.verdict} ({probe})")

        # 4. provenance ------------------------------------------------------------------------------------
        current = "provenance"
        h.step("provenance")
        prov = run_provenance(ctx, run_id, scenario, cand_id)
        svc = prov["service"]
        verification: ChainVerificationResult = prov["verification"]
        tests: list[TamperDemoResult] = prov["tamper_tests"]
        ver_id = new_id("ver")
        ctx.store.put("verifications", ver_id, verification)
        ctx.set_current_provenance(svc, run_id)
        upd(provenance_log_id=svc.log.log_id)
        cp = prov["checkpoint"]
        ctx.audit("provenance.chain.verified", svc.log.log_id, _audit_details(
            run_id=run_id, verification_id=ver_id, n_records=verification.n_records, n_valid=verification.n_valid,
            valid=verification.valid, head_hash=verification.head_hash, key_id=verification.key_id,
            checkpoint_sha256=hashlib.sha256(canonical_json(cp["payload"])).hexdigest(),
            approved_registry_digest=digest_json(prov["approved"]), result_digest=verification_digest(verification)))
        ctx.audit("provenance.tamper.tested", svc.log.log_id, _audit_details(
            run_id=run_id, target_sequence=prov["target"], operates_on="copies of the log",
            results={t.kind: {"expected": t.expected_failure, "detected": t.detected,
                              "primary_check": tamper_primary_check(t)} for t in tests}))
        n_det = sum(1 for t in tests if t.detected)
        finish("provenance", f"{verification.n_records} signed records, {verification.n_valid} valid; "
                             f"{n_det}/{len(tests)} tamper demonstrations detected")

        # 5. shift -----------------------------------------------------------------------------------------
        current = "shift"
        h.step("shift")
        shifts: list[ShiftResult] = []
        names = SHIFT_BATCHES[scenario]
        for i, name in enumerate(names):
            bs = ctx.bundled_batch(name)
            if bs is None:
                log.warning("run %s: shift batch %s is not bundled; skipped", run_id, name)
                continue
            sid = new_id("shift")
            res = assess_shift(reference.items, bs.items, reference.summary, bs.summary, sid, store=ctx.artifacts,
                               batch_description=bs.title)
            ctx.store.put("shifts", sid, res)
            shifts.append(res)
            upd(shift_ids=[x.shift_id for x in shifts])
            ctx.audit("shift.assessed", sid, _audit_details(
                run_id=run_id, batch=bs.set_id, batch_manifest_sha256=bs.summary.manifest_sha256,
                reference_manifest_sha256=reference.summary.manifest_sha256, verdict=res.verdict,
                score=res.score.value, threshold=res.score.threshold, p_value=res.score.p_value,
                result_digest=res.result_digest))
            prog.within("shift", (i + 1) / len(names))
        finish("shift", "; ".join(f"{x.batch.name}: {x.verdict}" for x in shifts) or "no batch assessed")

        # 6. report ----------------------------------------------------------------------------------------
        current = "report"
        h.step("report")
        entries = report_audit_entries(ctx.audit_log.entries(), run_id)
        head = entries[-1].entry_hash if entries else "0" * 64
        run_snapshot = run.model_copy(update={"status": "done", "runtime_s": round(time.perf_counter() - t_run, 3)})
        report: AssuranceReport = build_report(run_snapshot, audit, comparison, verification, tests, shifts, entries,
                                               head, signer=ctx.signing_key, mode=s.mode)
        prog.within("report", 0.3)
        html = render_html(report, ctx.inline_images(evidence_uris(report)))
        prog.within("report", 0.7)
        report_json = (report.model_dump_json(indent=2) + "\n").encode("utf-8")
        bundle = export_report_bundle(report, html, prov["envelopes"], ctx.public_key_pem, prov["approved"], cp)
        if not verify_report_signature(report_json, ctx.public_key_pem):
            raise RuntimeError("the signed report does not verify with the workbench public key")
        ctx.store.put_report(run_id, report, report_json, html, bundle)
        ctx.audit("report.generated", report.report_id, _audit_details(
            run_id=run_id, report_body_digest=report_body_digest(report), key_id=ctx.signing_key.key_id,
            overall_disposition=str(report.overall_disposition), audit_log_head=head,
            report_json_sha256=hashlib.sha256(report_json).hexdigest(),
            report_html_sha256=hashlib.sha256(html.encode("utf-8")).hexdigest(),
            bundle_sha256=hashlib.sha256(bundle).hexdigest()))
        total = round(time.perf_counter() - t_run, 3)
        upd(report_id=report.report_id, overall_disposition=report.overall_disposition, headline=report.headline,
            status="done", runtime_s=total)
        finish("report", f"{str(report.overall_disposition).upper()} - signed report {report.report_id} "
                         f"({len(report_json) / 1e6:.2f} MB JSON, {len(html) / 1e6:.2f} MB HTML)")
        log.info("run %s (%s, seed=%s) done in %.2f s: %s", run_id, scenario, seed, total,
                 ", ".join(f"{k}={v:.2f}s" for k, v in durations.items()))
        return run
    except BaseException as e:
        unlock()
        upd(status="error", runtime_s=round(time.perf_counter() - t_run, 3))
        try:
            ctx.audit("scenario.failed", run_id, {"run_id": run_id, "step": current,
                                                   "error": type(e).__name__})
        except Exception:
            log.debug("could not append scenario.failed", exc_info=True)
        raise


def scenario_job(ctx, scenario: str, seed: int | None, n_per_contributor: int | None = None):
    """Job function for :meth:`cvia.jobs.JobManager.submit` (result ``{"run_id"}``)."""
    run_id = new_id("run")

    def fn(handle: JobHandle) -> dict[str, Any]:
        run_scenario(ctx, scenario, seed, handle, n_per_contributor=n_per_contributor, run_id=run_id)
        return {"run_id": run_id}

    return fn, run_id


def report_paths(ctx, run_id: str) -> dict[str, Path] | None:
    files = ctx.store.report_files(run_id)
    if files is None:
        return None
    return {"report.json": files.report_json, "report.html": files.report_html, "bundle.zip": files.bundle_zip}
