"""Assurance report builder.

:func:`build_report` assembles one :class:`~cvia.core.schemas.AssuranceReport` from whatever analysis results a
run produced — dataset audit, model comparison, inference-log verification (+ tamper self-tests) and
distribution-shift assessments — plus the workbench audit log. Every sentence and number in the report is
derived from those inputs at build time; nothing is canned.

Method
------
* **Sections** (``dataset``, ``model``, ``provenance``, ``shift``): ``status="computed"`` with a disposition,
  a generated summary and key metrics when the component result is present; otherwise
  ``status="not_assessed"`` with a concrete reason (a missing component is never presented as clean).
* **Section dispositions** are the worst of the component's finding dispositions and a *floor* derived from
  its own verdict, documented here because it is policy, not measurement:

  - dataset: worst of contributor dispositions (risk bands) and finding dispositions; at least review when a
    dataset detector failed with an error (an audit with a crashed detector cannot support acceptance);
  - model: verdict floor ``identical``/``equivalent_behaviour`` -> accept, ``modified``/``inconclusive`` ->
    review, ``substituted`` -> quarantine (a model whose identity *and* behaviour differ from the approved
    reference must not be deployed until re-approved); at least review when the reference itself is not
    registered as approved (matching an unapproved reference establishes nothing about approval);
  - provenance: accept when every record verifies; records that fail verification produce findings
    (critical for cryptographic / chain failures, high for policy failures such as an unapproved model digest)
    and therefore quarantine; log-level failures that are not tied to one record (e.g. a signed checkpoint
    showing that the newest records were removed, even when *no* record remains) are findings too; a tamper
    self-test that does not behave as expected is a *system* finding (review: the verifier itself needs
    attention);
  - shift: verdict floor ``no_material_shift`` -> accept, ``environmental_drift`` / ``unexplained_shift`` /
    ``manipulation_indicators`` -> review (drift is not an attack, but model validity under the new
    conditions is not established).
  The same policy is written into every report (``reproducibility.disposition_policy``, shown in the HTML
  executive summary), and a section summary says explicitly when the floor rather than a finding set its
  disposition.
* **Overall disposition** = worst of the computed section dispositions and all finding dispositions. When no
  section could be assessed the overall disposition is ``review``: an empty assessment supports nothing.
* **Findings** = union of the component findings plus the provenance / self-test / audit-log findings
  synthesised here, de-duplicated by ``Finding.id`` (first occurrence wins) and ordered by severity,
  disposition, confidence.
* **Audit log**: the embedded workbench audit-log entries are checked before they are signed into the report —
  hash links, contiguous sequence numbers and the stated ``audit_log_head``, plus every entry hash and Ed25519
  signature (via :func:`cvia.provenance.audit_log.verify_audit_entries`) when the entries start at the genesis
  entry and were signed by the report signer's key. The outcome is recorded in
  ``reproducibility.audit_log_verification``; a failed check is a *system* finding (review).
* **Reproducibility** records the tool version and runtime library versions, the digests of every input
  (dataset and reference manifests, battery digest, model SHA-256s, shift batch manifests, inference-log head,
  audit-log head), all detector parameters, a result digest per component and the commands to re-run.
* **Signature**: optional Ed25519 signature over ``canonical_json(normalize_floats(report without
  'signature'))`` — see :mod:`cvia.reporting.signing`.

Limits: the builder does not re-run or re-validate analyses; it reports what the components computed. Its
provenance findings are only as specific as the verifier's failure reasons. Headline and key points are
generated sentences over the supplied results; they summarise, they do not add evidence.
"""

from __future__ import annotations

import platform
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from importlib import metadata
from itertools import pairwise
from typing import Any

from cvia import TOOL_NAME, __version__
from cvia.core.canonical import digest_json
from cvia.core.findings import default_disposition, finding_id, new_id, utc_now_iso, worst_disposition
from cvia.core.schemas import (
    DISPOSITION_ORDER,
    SEVERITY_ORDER,
    AccessAssumption,
    AssetRef,
    AssuranceReport,
    AuditLogEntry,
    ChainVerificationResult,
    ContributorRisk,
    DatasetAuditResult,
    Disposition,
    Evidence,
    Finding,
    Measurement,
    ModelComparisonResult,
    ModelInfo,
    RecordVerification,
    ReportSection,
    RunSummary,
    Severity,
    ShiftResult,
    Status,
    TamperDemoResult,
)
from cvia.reporting.coverage import COVERAGE, LIMITATIONS, UNSUPPORTED_CONDITIONS
from cvia.reporting.signing import (
    ReportSigner,
    key_id_for_raw,
    raw_public_key,
    sign_report,
    verify_report_signature,
)

__all__ = [
    "DISPOSITION_POLICY",
    "SECTION_KEYS",
    "audit_log_findings",
    "audit_log_verification",
    "build_report",
    "provenance_findings",
    "reproduction_commands",
    "tamper_selftest_findings",
    "verify_report_signature",
]

SECTION_KEYS = ("dataset", "model", "provenance", "shift")
SECTION_TITLES = {
    "dataset": "Contributed dataset integrity",
    "model": "Model integrity",
    "provenance": "Inference output provenance",
    "shift": "Incoming data distribution shift",
}
_CAPABILITY_ORDER = {"dataset": 0, "model": 1, "provenance": 2, "shift": 3, "system": 4}

MODEL_VERDICT_FLOOR: dict[str, Disposition] = {
    "identical": Disposition.ACCEPT,
    "equivalent_behaviour": Disposition.ACCEPT,
    "modified": Disposition.REVIEW,
    "inconclusive": Disposition.REVIEW,
    "substituted": Disposition.QUARANTINE,
}
SHIFT_VERDICT_FLOOR: dict[str, Disposition] = {
    "no_material_shift": Disposition.ACCEPT,
    "environmental_drift": Disposition.REVIEW,
    "unexplained_shift": Disposition.REVIEW,
    "manipulation_indicators": Disposition.REVIEW,
}
SHIFT_VERDICT_LABEL = {
    "no_material_shift": "no material shift",
    "environmental_drift": "environmental drift",
    "unexplained_shift": "unexplained shift",
    "manipulation_indicators": "manipulation indicators",
}

# Verification check -> (severity, what a failure is consistent with). Cryptographic and chain failures are
# critical: the record cannot be trusted at all. Policy failures are high: the record is authentic but violates
# the deployment policy (unapproved model, missing tail, input/re-execution mismatch).
_PROVENANCE_CHECKS: dict[str, tuple[Severity, str]] = {
    "schema": (Severity.CRITICAL, "a malformed or non-conforming record"),
    "key": (Severity.CRITICAL, "a record signed with an unexpected key"),
    "signature": (Severity.CRITICAL, "modification of the signed payload after signing, or a forged record"),
    "record_hash": (Severity.CRITICAL, "modification of the record after hashing"),
    "output_digest": (Severity.CRITICAL, "altered inference output (detections do not match their digest)"),
    "config_digest": (
        Severity.CRITICAL,
        "altered inference configuration (parameters do not match their digest)",
    ),
    "chain_link": (Severity.CRITICAL, "a deleted, inserted or reordered record (broken hash chain)"),
    "sequence": (Severity.CRITICAL, "a deleted, inserted or reordered record (sequence gap or disorder)"),
    "replay": (Severity.CRITICAL, "a replayed record"),
    "model_approved": (
        Severity.HIGH,
        "inference by a model whose digest is not approved (possible substitution)",
    ),
    "checkpoint": (Severity.HIGH, "a log that does not match its signed checkpoint (e.g. tail truncation)"),
    "input_digest": (Severity.HIGH, "a record that does not correspond to the stated input"),
    "reexecution": (Severity.HIGH, "a recorded output that the stated model and input do not reproduce"),
}
_CHECK_ORDER = list(_PROVENANCE_CHECKS)

# Human-readable statement of the policy implemented above; embedded in every report (reproducibility block) and
# shown in the HTML executive summary so a reader can see why each section has its disposition.
DISPOSITION_POLICY: list[str] = [
    (
        "Finding: quarantine if severity is critical, or high with confidence >= 0.7; review if severity is medium, or "
        "high with lower confidence; accept for info and low."
    ),
    "Contributor: by risk band - below 25 low (accept), 25 to 59 elevated (review), 60 or more high (quarantine).",
    (
        "Dataset section: worst of its contributor and finding dispositions; at least review when a dataset detector "
        "failed with an error."
    ),
    (
        "Model section: worst of its findings and a verdict floor - accept for 'identical' and 'equivalent_behaviour', "
        "review for 'modified' and 'inconclusive', quarantine for 'substituted' (identity and behaviour both differ "
        "from the approved reference, so it must not be deployed until re-approved); at least review when the "
        "reference model is not registered as approved."
    ),
    (
        "Provenance section: accept when every record verifies. A record failing a cryptographic or chain check "
        "(signature, record hash, output/config digest, chain link, sequence, replay, key, schema) is a critical "
        "finding; failing a policy check (unapproved model digest, checkpoint, input digest, re-execution) is a high "
        "finding; a log-level failure not tied to one record (e.g. tail truncation shown by a signed checkpoint) is a "
        "high finding; all quarantine. A tamper self-test that does not behave as expected is a system finding "
        "(review)."
    ),
    (
        "Audit log: an embedded workbench audit log whose hash links, sequence, head, entry hashes or signatures do "
        "not verify is a system finding (review)."
    ),
    (
        "Shift section: worst of its findings and a verdict floor - accept for 'no_material_shift', review for "
        "'environmental_drift', 'unexplained_shift' and 'manipulation_indicators' (drift is not an attack, but model "
        "validity under the new conditions is not established)."
    ),
    (
        "Overall: the worst of the assessed section dispositions and all finding dispositions; review when no section "
        "could be assessed."
    ),
]

_PARAM_LIBS = ("numpy", "pillow", "onnx", "onnxruntime", "pydantic", "cryptography", "jinja2")


# ------------------------------------------------------------------------------------------------ helpers


def _v(x: Any) -> str:
    """Enum-or-str to plain string (schemas use ``use_enum_values`` but be defensive)."""
    return str(getattr(x, "value", x))


def _short(digest: str | None, n: int = 12) -> str:
    return (digest or "")[:n] or "n/a"


def _pct(x: float | None) -> str:
    return "n/a" if x is None else f"{100.0 * float(x):.0f}%"


def _num(x: float | None, sig: int = 3) -> str:
    if x is None:
        return "n/a"
    return f"{float(x):.{sig}g}"


def _plural(n: int, word: str, plural: str | None = None) -> str:
    return f"{n} {word if n == 1 else (plural or word + 's')}"


def _join(items: Sequence[str], conj: str = "and") -> str:
    items = [i for i in items if i]
    if not items:
        return ""
    if len(items) == 1:
        return items[0]
    return ", ".join(items[:-1]) + f" {conj} " + items[-1]


def _sentence(text: str) -> str:
    """Trim and make sure the text ends with terminal punctuation (component texts vary)."""
    t = (text or "").strip()
    return t if not t or t[-1] in ".!?" else t + "."


def _severity_counts(findings: Iterable[Finding]) -> dict[str, int]:
    c = Counter(_v(f.severity) for f in findings)
    return {k: int(c.get(k, 0)) for k in SEVERITY_ORDER}


def _disposition_counts(findings: Iterable[Finding]) -> dict[str, int]:
    c = Counter(_v(f.disposition) for f in findings)
    return {k: int(c.get(k, 0)) for k in DISPOSITION_ORDER}


def _severity_text(counts: Mapping[str, int]) -> str:
    parts = [f"{counts[k]} {k}" for k in reversed(list(SEVERITY_ORDER)) if counts.get(k)]
    return ", ".join(parts) if parts else "none"


def _model_label(m: ModelInfo) -> str:
    return f"'{m.name}'" + (f" v{m.version}" if m.version else "")


def _dominant_contributor(counts: Mapping[str, int]) -> str | None:
    """The contributor with strictly the most occurrences; ``None`` when empty or tied."""
    if not counts:
        return None
    ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    if len(ranked) > 1 and ranked[0][1] == ranked[1][1]:
        return None
    return ranked[0][0]


def _dump(model: Any, **kw: Any) -> Any:
    return model.model_dump(mode="json", **kw)


@dataclass
class _Outcome:
    section: ReportSection
    points: list[str] = field(default_factory=list)
    driver: str | None = None  # short phrase for the headline
    findings: list[Finding] = field(default_factory=list)  # findings synthesised by the builder


def _floor_note(floor: Disposition, finding_dispositions: Sequence[Disposition | str], what: str) -> str:
    """Explain when the verdict-based policy floor, not a finding, sets a section's disposition."""
    worst_f = worst_disposition(list(finding_dispositions))
    if DISPOSITION_ORDER[_v(floor)] <= DISPOSITION_ORDER[_v(worst_f)]:
        return ""
    basis = f"its findings are at most '{_v(worst_f)}'" if finding_dispositions else "it produced no findings"
    return (
        f" Section disposition '{_v(floor)}' is set by the report's disposition policy for {what}; {basis}."
    )


def _not_assessed(key: str, reason: str) -> _Outcome:
    return _Outcome(
        ReportSection(
            title=SECTION_TITLES[key],
            status=Status.NOT_ASSESSED,
            disposition=None,
            summary=f"Not assessed: {reason}",
            not_assessed_reason=reason,
        )
    )


# ------------------------------------------------------------------------------------------------ dataset


def _dataset_section(audit: DatasetAuditResult | None) -> _Outcome:
    if audit is None:
        return _not_assessed(
            "dataset",
            "no dataset audit result was supplied for this run (no contributed dataset was submitted or the audit "
            "did not complete).",
        )
    ds = audit.dataset
    contribs = sorted(audit.contributors, key=lambda c: (-c.risk_score, c.contributor))
    bands = Counter(c.band for c in contribs)
    sev = _severity_counts(audit.findings)
    not_run = [d for d in audit.detectors if _v(d.status) != Status.COMPUTED.value]
    errored = [d for d in not_run if _v(d.status) == Status.ERROR.value]
    base = worst_disposition([c.disposition for c in contribs] + [f.disposition for f in audit.findings])
    floor = Disposition.REVIEW if errored else Disposition.ACCEPT
    disposition = worst_disposition([base, floor])
    clusters = audit.pattern_clusters
    suspicious = sorted([p for p in clusters if p.suspicious], key=lambda p: (-p.suspicion, p.cluster_id))
    exact = [d for d in audit.duplicate_clusters if d.kind == "exact"]
    near = [d for d in audit.duplicate_clusters if d.kind == "near"]
    conflicts = [d for d in audit.duplicate_clusters if d.label_conflict]
    dup_images = len({m.image_id for d in audit.duplicate_clusters for m in d.members})
    top = contribs[0] if contribs else None

    metrics: dict[str, Any] = {
        "images": ds.n_images,
        "annotations": ds.n_annotations,
        "contributors": len(ds.contributors),
        "reference": audit.reference.name if audit.reference else None,
        "findings": len(audit.findings),
        "findings_by_severity": sev,
        "contributors_by_band": {b: int(bands.get(b, 0)) for b in ("high", "elevated", "low")},
        "highest_risk_contributor": top.contributor if top else None,
        "highest_risk_score": round(float(top.risk_score), 2) if top else None,
        "pattern_clusters": len(clusters),
        "suspicious_pattern_clusters": len(suspicious),
        "duplicate_clusters_exact": len(exact),
        "duplicate_clusters_near": len(near),
        "duplicate_clusters_label_conflict": len(conflicts),
        "candidate_triggers": len(audit.candidate_triggers),
        "detectors_not_assessed": [d.detector for d in not_run],
    }

    ref_txt = (
        f" against the declared reference '{audit.reference.name}' ({audit.reference.n_images} images)"
        if audit.reference
        else " without a declared reference"
    )
    parts = [
        (
            f"Audited {ds.n_images} images ({ds.n_annotations} annotations) from "
            f"{_plural(len(ds.contributors), 'contributor')}{ref_txt}."
        )
    ]
    if top:
        parts.append(
            f"Contributor risk bands: {bands.get('high', 0)} high, {bands.get('elevated', 0)} elevated, "
            f"{bands.get('low', 0)} low; highest {top.contributor} at {top.risk_score:.1f}/100 "
            f"({top.band}, {_v(top.disposition)})."
        )
    parts.append(
        f"{len(suspicious)} of {_plural(len(clusters), 'repeated-pattern cluster')} assessed as suspicious; "
        f"{len(exact)} exact and {len(near)} near-duplicate clusters ({len(conflicts)} with conflicting labels)."
    )
    parts.append(f"{_plural(len(audit.findings), 'finding')} ({_severity_text(sev)}).")
    if not_run:
        parts.append(f"Detectors not assessed: {_join([d.detector for d in not_run])}.")
    if errored and DISPOSITION_ORDER[_v(base)] < DISPOSITION_ORDER[_v(floor)]:
        parts.append(
            f"Section disposition 'review' is set by the report's disposition policy because "
            f"{_join([d.detector for d in errored])} failed with an error; the audit is incomplete and cannot "
            "support acceptance."
        )

    points: list[str] = []
    raised = [c for c in contribs if c.band != "low"]
    for c in raised[:3]:
        comps = sorted(c.components, key=lambda k: -k.points)
        comp_txt = _join([f"{k.label} {k.points:.1f} pts" for k in comps[:3] if k.points > 0])
        points.append(
            f"Contributor {c.contributor}: risk {c.risk_score:.1f}/100 ({c.band} band, {_v(c.disposition)}), "
            f"{c.flagged_images} of {c.n_images} images flagged"
            + (f"; main components: {comp_txt}" if comp_txt else "")
            + "."
        )
    if top and not raised:
        points.append(
            f"All {_plural(len(contribs), 'contributor')} are in the low-risk band (highest: {top.contributor}, "
            f"{top.risk_score:.1f}/100)."
        )
    for p in suspicious[:3]:
        dominant = _dominant_contributor(p.contributors) or (
            "tied contributors " + _join(sorted(p.contributors)) if p.contributors else "n/a"
        )
        la = p.label_association or {}
        label_txt = ""
        if la.get("label") is not None:
            label_txt = (
                f"; {_pct(la.get('fraction'))} of occurrences inside '{la.get('label')}' boxes vs a base rate of "
                f"{_pct(la.get('base_rate'))} (lift {_num(la.get('lift'))})"
            )
        points.append(
            f"Repeated pattern {p.cluster_id}: {p.support_images} images / {p.n_occurrences} occurrences, "
            f"{_pct(p.source_concentration)} from {dominant} (binomial enrichment p = {_num(p.source_enrichment_p)})"
            f"{label_txt}; placement {p.placement}; suspicion {p.suspicion:.2f}. Consistent with a patch-trigger "
            "backdoor - evidence-based suspicion, not proof."
        )
    if audit.duplicate_clusters:
        points.append(
            f"Duplicates: {len(exact)} exact and {len(near)} near-duplicate clusters covering "
            f"{_plural(dup_images, 'image')}; {len(conflicts)} with conflicting labels."
        )
    if audit.candidate_triggers:
        points.append(
            f"{_plural(len(audit.candidate_triggers), 'candidate trigger')} recovered from the data and "
            "available for model probing."
        )
    for d in not_run:
        points.append(
            _sentence(
                f"Dataset detector '{d.detector}' {_v(d.status).replace('_', ' ')}: {d.notes or 'no reason recorded'}"
            )
        )

    n_actionable = sum(1 for f in audit.findings if _v(f.disposition) != "accept")
    if top and top.band != "low":
        driver = f"contributor {top.contributor} risk {top.risk_score:.0f}/100 ({top.band})"
        # Only attach a pattern to this contributor if the contributor dominates that pattern's occurrences.
        own = [p for p in suspicious if _dominant_contributor(p.contributors) == top.contributor]
        if own:
            driver += f" with a repeated trigger-like pattern in {own[0].support_images} of its images"
    elif errored:
        driver = f"dataset audit incomplete ({_join([d.detector for d in errored])} failed)"
    elif n_actionable:
        driver = f"{_plural(n_actionable, 'dataset finding')} at review or quarantine"
    elif contribs:
        driver = f"all {_plural(len(contribs), 'contributor')} low risk"
    else:
        driver = f"dataset of {ds.n_images} images audited with no actionable finding"

    return _Outcome(
        ReportSection(
            title=SECTION_TITLES["dataset"],
            status=Status.COMPUTED,
            disposition=disposition,
            summary=" ".join(parts),
            key_metrics=metrics,
        ),
        points,
        driver,
    )


# ------------------------------------------------------------------------------------------------ model


def _model_section(cmp: ModelComparisonResult | None) -> _Outcome:
    if cmp is None:
        return _not_assessed(
            "model",
            "no candidate model was compared with an approved reference in this run.",
        )
    ref, cand = cmp.reference, cmp.candidate
    computed = [c for c in cmp.checks if _v(c.status) == Status.COMPUTED.value]
    skipped = [c for c in cmp.checks if _v(c.status) != Status.COMPUTED.value]
    adverse = [c for c in computed if c.outcome in ("mismatch", "fail")]
    floor = MODEL_VERDICT_FLOOR.get(cmp.verdict, Disposition.REVIEW)
    floor_what = f"model verdict '{cmp.verdict}'"
    if not ref.approved and DISPOSITION_ORDER[_v(floor)] < DISPOSITION_ORDER["review"]:
        floor = Disposition.REVIEW
        floor_what += " against a reference model that is not registered as approved"
    disposition = worst_disposition([floor] + [f.disposition for f in cmp.findings])
    fp, pdiff, probe = cmp.fingerprint, cmp.param_diff, cmp.trigger_probe

    metrics: dict[str, Any] = {
        "reference": f"{ref.name} {ref.version or ''}".strip(),
        "reference_sha256": ref.sha256,
        "reference_approved": ref.approved,
        "candidate": f"{cand.name} {cand.version or ''}".strip(),
        "candidate_sha256": cand.sha256,
        "candidate_approved": cand.approved,
        "access_level": cmp.access_level,
        "verdict": cmp.verdict,
        "checks_computed": len(computed),
        "checks_not_assessed": len(skipped),
        "checks_mismatch_or_fail": len(adverse),
        "findings": len(cmp.findings),
    }
    if fp is not None:
        metrics.update(
            {
                "fingerprint_match": fp.fingerprints_match,
                "battery_inputs": fp.n_inputs,
                "battery_changed_inputs": fp.n_changed_inputs,
                "battery_agreement_rate": round(float(fp.agreement_rate), 4),
            }
        )
    if pdiff is not None:
        metrics.update({"tensors": pdiff.n_tensors, "tensors_changed": pdiff.n_changed})
    if probe is not None:
        metrics.update(
            {
                "probe_candidate_flip_rate": round(float(probe.candidate_flip_rate), 4),
                "probe_reference_flip_rate": round(float(probe.reference_flip_rate), 4),
                "probe_candidate_control_flip_rate": round(float(probe.candidate_control_flip_rate), 4),
            }
        )

    summary = (
        f"Candidate {_model_label(cand)} ({cand.format}, sha256 {_short(cand.sha256)}) compared with reference "
        f"{_model_label(ref)} ({ref.format}, sha256 {_short(ref.sha256)}) at {cmp.access_level} access: verdict "
        f"'{cmp.verdict}'. {cmp.verdict_summary}".strip()
    )
    summary += f" {len(computed)} of {len(cmp.checks)} checks computed"
    summary += f"; not assessed: {_join([c.title for c in skipped])}." if skipped else "."
    summary += _floor_note(floor, [f.disposition for f in cmp.findings], floor_what)

    points = [_sentence(f"Model verdict '{cmp.verdict}': {cmp.verdict_summary}")]
    same = cand.sha256 == ref.sha256
    points.append(
        f"Candidate SHA-256 {_short(cand.sha256)} {'matches' if same else 'differs from'} the reference "
        f"({_short(ref.sha256)}); the candidate {'is' if cand.approved else 'is not'} registered as approved"
        + (
            "."
            if ref.approved
            else "; the reference itself is not registered as approved, so a match with it "
            "does not establish approval."
        )
    )
    if fp is not None:
        points.append(
            f"Behavioural fingerprint on battery '{fp.battery_id}' ({fp.n_inputs} inputs, {fp.quantization}): "
            f"{'identical' if fp.fingerprints_match else 'different'}; {fp.n_changed_inputs} input(s) with changed "
            f"detections (agreement {_pct(fp.agreement_rate)}), mean |score change| {_num(fp.mean_abs_score_delta)}, "
            f"max raw |difference| {_num(fp.max_raw_abs_diff)}."
        )
    if pdiff is not None:
        changed = sorted([t for t in pdiff.tensors if t.changed], key=lambda t: -(t.rel_change or 0.0))
        names = _join([f"{t.name} (rel. change {_num(t.rel_change)})" for t in changed[:3]])
        points.append(
            f"White-box parameter comparison: {pdiff.n_changed} of {pdiff.n_tensors} tensors changed; architecture "
            f"{'identical' if pdiff.architecture_identical else 'different'}"
            + (f"; largest changes: {names}" if names else "")
            + "."
        )
    if probe is not None:
        points.append(
            f"Trigger transplant probe ({probe.trigger_id}, {probe.n_probes} probes, target "
            f"'{probe.target_label or 'n/a'}'): candidate flip rate {_pct(probe.candidate_flip_rate)} vs reference "
            f"{_pct(probe.reference_flip_rate)}; control patch {_pct(probe.candidate_control_flip_rate)} vs "
            f"{_pct(probe.reference_control_flip_rate)}. {_sentence(probe.interpretation)}".strip()
        )
    for c in skipped:
        points.append(
            _sentence(
                f"Model check '{c.title}' ({c.access_required} access) {_v(c.status).replace('_', ' ')}: "
                f"{c.not_assessed_reason or c.summary}"
            )
        )
    if cmp.verdict == "identical":
        points.append(
            "Identity with the approved artifact does not establish the absence of hidden behaviour in the "
            "approved model itself."
        )

    driver = {
        "identical": f"candidate model {_model_label(cand)} is byte-identical to the approved reference",
        "equivalent_behaviour": f"candidate model {_model_label(cand)} behaves like the approved reference on the battery",
        "modified": f"candidate model {_model_label(cand)} differs from the approved reference",
        "substituted": f"candidate model {_model_label(cand)} is a substitute for the approved reference",
        "inconclusive": f"comparison of candidate model {_model_label(cand)} is inconclusive",
    }.get(cmp.verdict, f"model verdict '{cmp.verdict}'")

    return _Outcome(
        ReportSection(
            title=SECTION_TITLES["model"],
            status=Status.COMPUTED,
            disposition=disposition,
            summary=summary,
            key_metrics=metrics,
        ),
        points,
        driver,
    )


# ------------------------------------------------------------------------------------------------ provenance


def _failure_groups(result: ChainVerificationResult) -> dict[str, list[tuple[RecordVerification, str]]]:
    """Invalid records grouped by failed check (a record failing several checks appears in each group)."""
    groups: dict[str, list[tuple[RecordVerification, str]]] = defaultdict(list)
    for rec in result.records:
        if rec.valid:
            continue
        failed = [c for c in rec.checks if c.status == "fail"]
        if not failed:
            groups["unspecified"].append(
                (rec, rec.failures[0] if rec.failures else "record reported invalid")
            )
            continue
        for c in failed:
            groups[c.check].append((rec, c.detail))
    return groups


def provenance_findings(result: ChainVerificationResult) -> list[Finding]:
    """Findings for records that failed verification, one per failed check kind (bounded, deterministic).

    The verifier's per-record failure reasons are carried into the finding so the report stays as specific as
    the verifier ("replayed record, first seen at sequence 3").
    """
    groups = _failure_groups(result)
    out: list[Finding] = []
    n = max(result.n_records, 1)
    for check in sorted(groups, key=lambda k: (_CHECK_ORDER.index(k) if k in _CHECK_ORDER else 99, k)):
        items = groups[check]
        severity, meaning = _PROVENANCE_CHECKS.get(
            check, (Severity.CRITICAL, "a record that fails verification")
        )
        seqs = [r.sequence for r, _ in items if r.sequence is not None]
        subject = [r.record_hash or f"index:{r.index}" for r, _ in items]
        rows = [
            [r.index, r.sequence, (r.run_id or "")[:12], _short(r.record_hash, 16), detail]
            for r, detail in items[:200]
        ]
        seq_txt = _join([str(s) for s in seqs[:8]]) + (" ..." if len(seqs) > 8 else "")
        first_detail = items[0][1]
        out.append(
            Finding(
                id=finding_id("provenance.chain_verification", check, *subject),
                capability="provenance",
                detector=f"provenance.{check}",
                title=f"{_plural(len(items), 'inference record')} failed the '{check}' check",
                reason=(
                    f"The verifier recomputed the '{check}' check for every record: {len(items)} of "
                    f"{result.n_records} records failed"
                    + (f" (sequence {seq_txt})" if seqs else "")
                    + f". First failure: {first_detail}. This is consistent with {meaning}; the affected records "
                    "must not be relied on until the cause is established."
                ),
                assets=[
                    AssetRef(
                        kind="inference_record",
                        id=r.record_hash or f"index:{r.index}",
                        label=f"sequence {r.sequence}" if r.sequence is not None else f"index {r.index}",
                    )
                    for r, _ in items[:50]
                ],
                measurements=[
                    Measurement(
                        name="records_failed",
                        value=len(items),
                        threshold=0,
                        comparator="==",
                        description=f"records failing the '{check}' check (a valid log has none)",
                    ),
                    Measurement(name="records_total", value=result.n_records),
                    Measurement(name="failed_share", value=round(len(items) / n, 6), unit="fraction"),
                ],
                evidence=[
                    Evidence(
                        kind="table",
                        title=f"Records failing '{check}'",
                        description="Per-record failure detail reported by the verifier"
                        + (f" (first 200 of {len(items)})" if len(items) > 200 else ""),
                        data={
                            "columns": ["index", "sequence", "run id", "record hash", "detail"],
                            "rows": rows,
                        },
                    )
                ],
                severity=severity,
                confidence=1.0,
                disposition=default_disposition(severity, 1.0),
                access_required="records",
                tags=["provenance", check],
            )
        )
    out.extend(_log_level_findings(result))
    return out


def _checkpoint_failed(result: ChainVerificationResult) -> bool:
    cp = result.checkpoint
    return isinstance(cp, Mapping) and cp.get("status") == "fail"


def _log_level_errors(result: ChainVerificationResult) -> list[str]:
    """Verifier errors that no failed record check already reports (e.g. tail truncation, unusable key)."""
    represented = {c.detail for r in result.records for c in r.checks if c.status == "fail"}
    represented.update(f for r in result.records for f in r.failures)
    out: list[str] = []
    for e in result.errors:
        if e and e not in represented and e not in out:
            out.append(e)
    return out


def _log_level_findings(result: ChainVerificationResult) -> list[Finding]:
    """Findings for log-level verification failures that are not tied to a single record.

    A failed signed checkpoint (tail truncation, head mismatch, invalid checkpoint) becomes a
    ``provenance.checkpoint`` finding; any other log-level error a ``provenance.chain`` finding. Both are
    reported even when individual records also failed, and even when no record remains at all (a log truncated
    to nothing is only detectable against the checkpoint).
    """
    errors = _log_level_errors(result)
    if not errors:
        return []
    cp = result.checkpoint if isinstance(result.checkpoint, Mapping) else {}
    cp_detail = str(cp.get("detail") or "") if _checkpoint_failed(result) else ""
    groups: list[tuple[str, list[str]]] = []
    if cp_detail and cp_detail in errors:
        groups.append(("checkpoint", [cp_detail]))
    rest = [e for e in errors if e != cp_detail]
    if rest:
        groups.append(("chain", rest))
    out: list[Finding] = []
    for kind, errs in groups:
        if kind == "checkpoint":
            severity, meaning = _PROVENANCE_CHECKS["checkpoint"]
            title = "Inference log does not match its signed checkpoint"
            measurements = [
                Measurement(
                    name="checkpoint_records",
                    value=cp.get("n_records"),
                    description="records covered by the signed checkpoint",
                ),
                Measurement(
                    name="records_supplied",
                    value=result.n_records,
                    threshold=cp.get("n_records"),
                    comparator=">=",
                    description="records supplied for verification (must include every checkpointed record)",
                ),
            ]
            asset_id = str(cp.get("head_hash") or result.head_hash or "inference-log")
        else:
            severity, meaning = Severity.HIGH, "a log that cannot be verified as a whole"
            title = "Inference log failed log-level verification"
            measurements = [Measurement(name="log_errors", value=len(errs), threshold=0, comparator="==")]
            asset_id = result.head_hash or "inference-log"
        out.append(
            Finding(
                id=finding_id("provenance.chain_verification", kind, asset_id, *errs),
                capability="provenance",
                detector=f"provenance.{kind}",
                title=title,
                reason=(
                    f"The verifier reported {_plural(len(errs), 'log-level error')} not tied to a single record "
                    f"({result.n_records} records supplied): "
                    + "; ".join(_sentence(e).rstrip(".") for e in errs[:5])
                    + f". This is consistent with {meaning}; the log must not be relied on until the cause is "
                    "established."
                ),
                assets=[AssetRef(kind="audit_chain", id=asset_id, label="inference log")],
                measurements=measurements,
                evidence=[
                    Evidence(kind="text", title="Verifier errors", data={"text": "\n".join(errs[:50])})
                ],
                severity=severity,
                confidence=1.0,
                disposition=default_disposition(severity, 1.0),
                access_required="records",
                tags=["provenance", kind],
            )
        )
    return out


def _selftest_passed(t: TamperDemoResult) -> bool:
    return (not t.detected) if t.kind == "none" else bool(t.detected)


def tamper_selftest_findings(tests: Sequence[TamperDemoResult]) -> list[Finding]:
    """A system finding for every tamper self-test that did not behave as expected."""
    out = []
    for i, t in enumerate(tests):
        if _selftest_passed(t):
            continue
        if t.kind == "none":
            title = "Verifier rejected an untampered control log"
            reason = (
                "The verifier was run on an unmodified copy of the log and reported a failure "
                f"({'; '.join(t.detected_reasons[:3]) or 'no reason given'}). Verification results in this report "
                "may include false alarms until this is explained."
            )
        else:
            title = f"Tamper self-test '{t.kind}' was not detected"
            reason = (
                f"A deliberately tampered copy of the log ({t.description}) was expected to fail with "
                f"'{t.expected_failure}', but the verifier accepted it. Provenance verification in this report "
                "must not be relied on until this is explained."
            )
        out.append(
            Finding(
                # The position keeps two variants of one kind (e.g. alter_output with and without recomputed
                # digests) apart even when they target the same record with the same expected failure.
                id=finding_id(
                    "system.tamper_selftest", i, t.kind, t.title, t.target_sequence, t.expected_failure
                ),
                capability="system",
                detector="system.tamper_selftest",
                title=title,
                reason=reason,
                assets=[AssetRef(kind="audit_chain", id=f"tamper:{t.kind}", label=t.title)],
                measurements=[
                    Measurement(
                        name="detected",
                        value=bool(t.detected),
                        threshold=t.kind != "none",
                        comparator="==",
                        description="expected verifier outcome for this self-test",
                    ),
                ],
                severity=Severity.MEDIUM,
                confidence=1.0,
                disposition=default_disposition(Severity.MEDIUM, 1.0),
                access_required="records",
                tags=["self-test", t.kind],
            )
        )
    return out


def _selftest_point(t: TamperDemoResult) -> str:
    if t.kind == "none":
        if _selftest_passed(t):
            return f"Control self-test ({t.title}): the verifier accepted the unmodified copy of the log, as expected."
        why = "; ".join(t.detected_reasons[:2]) or "no reason given"
        return _sentence(
            f"Control self-test ({t.title}): the verifier rejected the unmodified copy (UNEXPECTED) - {why}"
        )
    if t.detected:
        why = t.detected_reasons[0] if t.detected_reasons else t.expected_failure
        return _sentence(f"Tamper self-test '{t.kind}' ({t.title}): detected, as expected - {why}")
    return _sentence(
        f"Tamper self-test '{t.kind}' ({t.title}): NOT detected (UNEXPECTED); expected failure "
        f"'{t.expected_failure}'"
    )


def _provenance_section(
    result: ChainVerificationResult | None, tests: Sequence[TamperDemoResult]
) -> _Outcome:
    if result is None and not tests:
        return _not_assessed(
            "provenance", "no signed inference records were supplied for verification in this run."
        )
    # An empty log is "not assessed" unless a signed checkpoint shows that records were removed: a log truncated
    # to nothing must not be reported as merely empty.
    has_log = result is not None and (result.n_records > 0 or _checkpoint_failed(result))
    if result is not None and not has_log and not tests:
        return _not_assessed("provenance", "the supplied inference log contains no records.")

    synth: list[Finding] = []
    points: list[str] = []
    metrics: dict[str, Any] = {}
    parts: list[str] = []
    driver: str | None = None
    disposition_inputs: list[Disposition | str] = []

    if result is not None and has_log:
        synth.extend(provenance_findings(result))
        applied = [
            c
            for c in _CHECK_ORDER
            if any(ch.check == c and ch.status != "skipped" for r in result.records for ch in r.checks)
        ]
        skipped = [
            c
            for c in _CHECK_ORDER
            if c not in applied and any(ch.check == c for r in result.records for ch in r.checks)
        ]
        skip_detail = next(
            (ch.detail for r in result.records for ch in r.checks if ch.status == "skipped" and ch.detail), ""
        )
        n_bad = result.n_records - result.n_valid
        log_errors = _log_level_errors(result)
        cp = result.checkpoint if isinstance(result.checkpoint, Mapping) else None
        metrics.update(
            {
                "records": result.n_records,
                "records_valid": result.n_valid,
                "records_invalid": n_bad,
                "log_valid": result.valid,
                "key_id": result.key_id,
                "head_hash": result.head_hash,
                "checkpoint_supplied": result.checkpoint is not None,
                "checkpoint_status": cp.get("status") if cp else None,
                "checks_applied": applied,
                "checks_skipped": skipped,
                "log_level_errors": len(log_errors),
            }
        )
        if result.valid:
            parts.append(
                f"All {_plural(result.n_records, 'signed inference record')} verified with key {result.key_id or 'n/a'} "
                f"(checks: {_join(applied) or 'none'}); head hash {_short(result.head_hash, 16)}."
            )
            driver = f"all {_plural(result.n_records, 'signed inference record')} verified"
        else:
            if n_bad:
                reasons: list[str] = []
                for r in result.records:
                    for f in r.failures:
                        if f not in reasons:
                            reasons.append(f)
                parts.append(
                    f"{n_bad} of {_plural(result.n_records, 'inference record')} failed verification"
                    + (f": {'; '.join(_sentence(x).rstrip('.') for x in reasons[:3])}" if reasons else "")
                    + "."
                )
            elif result.n_records:
                parts.append(
                    f"All {_plural(result.n_records, 'inference record')} passed the per-record checks, but the "
                    "log as a whole failed verification."
                )
            else:
                parts.append("No inference records were supplied, but a signed checkpoint for this log was.")
            if log_errors:
                parts.append(
                    "Log-level failure: " + "; ".join(_sentence(e).rstrip(".") for e in log_errors[:3]) + "."
                )
            drivers = []
            if n_bad:
                drivers.append(f"{n_bad} of {result.n_records} inference records failed verification")
            if any(f.detector == "provenance.checkpoint" for f in synth):
                drivers.append("the inference log does not match its signed checkpoint")
            elif log_errors and not n_bad:
                drivers.append("the inference log failed log-level verification")
            driver = _join(drivers) or "the inference log failed verification"
        if result.checkpoint is None:
            parts.append(
                "No signed checkpoint was supplied, so truncation of the newest records is not detectable."
            )
        if skipped:
            parts.append(f"Skipped checks: {_join(skipped)}" + (f" ({skip_detail})." if skip_detail else "."))
        points.append(_sentence(f"Inference log: {result.summary}") if result.summary else parts[0])
        for check, items in _failure_groups(result).items():
            seqs = [str(r.sequence) for r, _ in items if r.sequence is not None]
            points.append(
                f"'{check}' check failed for {_plural(len(items), 'record')}"
                + (f" (sequence {_join(seqs[:6])}{' ...' if len(seqs) > 6 else ''})" if seqs else "")
                + f": {_sentence(items[0][1])}"
            )
        disposition_inputs.append(Disposition.ACCEPT if result.valid else Disposition.QUARANTINE)
    elif result is not None:
        parts.append(
            "The supplied inference log contains no records; only the verifier self-tests below were run."
        )
        metrics["records"] = 0
    else:
        parts.append(
            "No operational inference log was supplied; only the verifier self-tests below were run."
        )

    if tests:
        passed = [t for t in tests if _selftest_passed(t)]
        n_ctrl = sum(1 for t in tests if t.kind == "none")
        tampered = _plural(len(tests) - n_ctrl, "deliberately tampered copy", "deliberately tampered copies")
        controls = _plural(n_ctrl, "unmodified control copy", "unmodified control copies")
        metrics["tamper_selftests"] = f"{len(passed)}/{len(tests)} behaved as expected"
        metrics["tamper_selftests_passed"] = len(passed)
        metrics["tamper_selftests_total"] = len(tests)
        parts.append(
            f"Verifier self-tests on {tampered}"
            + (f" and {controls}" if n_ctrl else "")
            + f" of the log: {len(passed)} of {len(tests)} behaved as expected "
            f"({_join([t.kind for t in tests if t.kind != 'none']) or 'control only'})."
        )
        points.extend(_selftest_point(t) for t in tests)
        synth.extend(tamper_selftest_findings(tests))
        if driver is None:
            driver = f"{len(passed)} of {len(tests)} verifier self-tests behaved as expected"

    disposition = worst_disposition(disposition_inputs + [f.disposition for f in synth])
    return _Outcome(
        ReportSection(
            title=SECTION_TITLES["provenance"],
            status=Status.COMPUTED,
            disposition=disposition,
            summary=" ".join(parts),
            key_metrics=metrics,
        ),
        points,
        driver,
        synth,
    )


# ------------------------------------------------------------------------------------------------ shift


def _shift_keys(shifts: Sequence[ShiftResult]) -> list[str]:
    """One key per assessment: the batch name, disambiguated by shift id when a name occurs more than once."""
    names = Counter(s.batch.name for s in shifts)
    return [s.batch.name if names[s.batch.name] == 1 else f"{s.batch.name} [{s.shift_id}]" for s in shifts]


def _shift_section(shifts: Sequence[ShiftResult]) -> _Outcome:
    if not shifts:
        return _not_assessed(
            "shift", "no incoming image batch was assessed for distribution shift in this run."
        )
    verdicts = Counter(s.verdict for s in shifts)
    floors = [SHIFT_VERDICT_FLOOR.get(s.verdict, Disposition.REVIEW) for s in shifts]
    disposition = worst_disposition(floors + [f.disposition for s in shifts for f in s.findings])
    refs = sorted({(s.reference.name, s.reference.n_images) for s in shifts})
    per_batch = {
        key: {
            "verdict": s.verdict,
            "score": s.score.value,
            "threshold": s.score.threshold,
            "p_value": s.score.p_value,
            "n_images": s.batch.n_images,
            "indicators_triggered": [i.name for i in s.indicators if i.triggered],
        }
        for key, s in zip(_shift_keys(shifts), shifts)
    }
    metrics: dict[str, Any] = {
        "batches": len(shifts),
        "reference": _join([r[0] for r in refs]),
        "verdicts": {k: int(verdicts.get(k, 0)) for k in SHIFT_VERDICT_FLOOR},
        "per_batch": per_batch,
        "findings": sum(len(s.findings) for s in shifts),
    }
    counts_txt = _join(
        [f"{verdicts[k]} {SHIFT_VERDICT_LABEL[k]}" for k in SHIFT_VERDICT_FLOOR if verdicts.get(k)]
    )
    ref_txt = _join([f"'{n}' ({k} images)" for n, k in refs])
    parts = [
        f"{_plural(len(shifts), 'incoming batch', 'incoming batches')} compared with reference {ref_txt}: {counts_txt}."
    ]
    manip = [s for s in shifts if s.verdict == "manipulation_indicators"]
    if manip:
        parts.append(
            "Manipulation indicators in "
            + _join(
                [
                    f"{s.batch.name} ({_join([i.label for i in s.indicators if i.triggered]) or 'see findings'})"
                    for s in manip
                ]
            )
            + "; these are indicators for review, not proof of an attack."
        )
    worst_floor = worst_disposition(floors)
    worst_verdicts = [
        s.verdict for s in shifts if SHIFT_VERDICT_FLOOR.get(s.verdict, Disposition.REVIEW) == worst_floor
    ]
    note = _floor_note(
        worst_floor,
        [f.disposition for s in shifts for f in s.findings],
        "shift verdict " + _join(sorted({f"'{v}'" for v in worst_verdicts})),
    )
    if note:
        parts.append(note.strip())
    points: list[str] = []
    for s in shifts:
        label = SHIFT_VERDICT_LABEL.get(s.verdict, s.verdict)
        txt = (
            f"Batch {s.batch.name}{(' (' + s.batch_description + ')') if s.batch_description else ''}: {label} "
            f"({s.score.statistic} {_num(s.score.value, 4)} vs calibrated threshold {_num(s.score.threshold, 4)}, "
            f"p = {_num(s.score.p_value)}, {s.batch.n_images} images)"
        )
        trig = [i.label for i in s.indicators if i.triggered]
        if trig:
            txt += f"; indicators triggered: {_join(trig)}"
        if s.verdict == "environmental_drift" and s.attribution:
            a = max(s.attribution, key=lambda x: x.strength)
            txt += f"; strongest attribution: {a.factor} ({a.strength:.2f})"
        points.append(txt + ".")
    if manip:
        driver = f"{len(manip)} of {_plural(len(shifts), 'incoming batch', 'incoming batches')} show manipulation indicators"
    elif verdicts.get("environmental_drift") or verdicts.get("unexplained_shift"):
        k = verdicts.get("environmental_drift", 0) + verdicts.get("unexplained_shift", 0)
        driver = (
            f"{k} of {_plural(len(shifts), 'incoming batch', 'incoming batches')} shifted from the reference"
        )
    else:
        driver = f"no material shift in {_plural(len(shifts), 'incoming batch', 'incoming batches')}"
    return _Outcome(
        ReportSection(
            title=SECTION_TITLES["shift"],
            status=Status.COMPUTED,
            disposition=disposition,
            summary=" ".join(parts),
            key_metrics=metrics,
        ),
        points,
        driver,
    )


# ------------------------------------------------------------------------------------------------ assumptions


_MODEL_ACCESS_TEXT = {
    "white_box": "graph and weights readable: identity, interface, graph-structure and per-tensor parameter checks "
    "are possible in addition to black-box queries",
    "black_box": "query access only (inputs in, outputs out): identity and behavioural checks; graph and "
    "parameter checks are not possible",
    "artifact": "file bytes only: identity and container metadata; behavioural checks need query access",
}


def _access_assumptions(
    audit: DatasetAuditResult | None,
    cmp: ModelComparisonResult | None,
    prov: ChainVerificationResult | None,
    tests: Sequence[TamperDemoResult],
    shifts: Sequence[ShiftResult],
) -> list[AccessAssumption]:
    out: list[AccessAssumption] = []
    if audit is not None:
        ds = audit.dataset
        out.append(
            AccessAssumption(
                asset=f"Contributed dataset '{ds.name}' ({ds.n_images} images, {ds.n_annotations} annotations, "
                f"{len(ds.contributors)} contributors; manifest {_short(ds.manifest_sha256)})",
                access_level="data",
                justification="Decoded pixels, annotations and submission metadata of every image were read. "
                "Detectors do not use file names or contributor identities as signals and never see ground truth.",
            )
        )
        if audit.reference is not None:
            r = audit.reference
            out.append(
                AccessAssumption(
                    asset=f"Declared clean reference '{r.name}' ({r.n_images} images; manifest {_short(r.manifest_sha256)})",
                    access_level="data",
                    justification="Declared clean by the operator and used to calibrate out-of-distribution "
                    "thresholds; a contaminated reference would bias that calibration.",
                )
            )
    if cmp is not None:
        for role, m in (("Approved reference model", cmp.reference), ("Candidate model", cmp.candidate)):
            out.append(
                AccessAssumption(
                    asset=f"{role} {_model_label(m)} ({m.format}, sha256 {_short(m.sha256)}, "
                    f"{'approved' if m.approved else 'not approved'})",
                    access_level=m.access_level,
                    justification=f"Declared access level '{m.access_level}': "
                    f"{_MODEL_ACCESS_TEXT.get(m.access_level, 'as declared')}.",
                )
            )
        done = [c.title for c in cmp.checks if _v(c.status) == Status.COMPUTED.value]
        nd = [
            f"{c.title} ({c.not_assessed_reason or _v(c.status)})"
            for c in cmp.checks
            if _v(c.status) != Status.COMPUTED.value
        ]
        out.append(
            AccessAssumption(
                asset=f"Model comparison {_model_label(cmp.reference)} -> {_model_label(cmp.candidate)}",
                access_level=cmp.access_level,
                justification=f"Comparison performed at '{cmp.access_level}' access. Checks run: "
                f"{_join(done) or 'none'}." + (f" Not assessed: {'; '.join(nd)}." if nd else ""),
            )
        )
    if prov is not None and (prov.n_records > 0 or _checkpoint_failed(prov)):
        used_registry = any(
            ch.check == "model_approved" and ch.status != "skipped" for r in prov.records for ch in r.checks
        )
        extras = ["the Ed25519 public key" + (f" (key id {prov.key_id})" if prov.key_id else "")]
        if used_registry:
            extras.append("the approved-model registry")
        extras.append(
            "a signed checkpoint"
            if prov.checkpoint is not None
            else "no checkpoint (truncation of the newest records is not detectable)"
        )
        out.append(
            AccessAssumption(
                asset=f"Signed inference log ({prov.n_records} records; head {_short(prov.head_hash, 16)})",
                access_level="records",
                justification=f"Only the signed JSONL envelopes, {_join(extras)} were used; no access to the "
                "inference host is assumed. Record timestamps are asserted by the signer.",
            )
        )
    if tests:
        out.append(
            AccessAssumption(
                asset=f"Tamper self-tests ({len(tests)})",
                access_level="records",
                justification="Deliberately modified copies of the signed log generated by the workbench to show "
                "that the verifier reports each manipulation; they do not describe the operational log.",
            )
        )
    for s in shifts:
        out.append(
            AccessAssumption(
                asset=f"Incoming batch '{s.batch.name}' ({s.batch.n_images} images; manifest "
                f"{_short(s.batch.manifest_sha256)}) vs reference '{s.reference.name}' ({s.reference.n_images} images)",
                access_level="data",
                justification="Decoded pixels of the reference and batch images only; no labels, model outputs or "
                "file metadata are used.",
            )
        )
    return out


# ------------------------------------------------------------------------------------------------ reproducibility


def _lib_versions() -> dict[str, str]:
    out = {"python": platform.python_version()}
    for lib in _PARAM_LIBS:
        try:
            out[lib] = metadata.version(lib)
        except metadata.PackageNotFoundError:
            out[lib] = "not installed"
    return out


def _result_digest(component: Any, stored: str, exclude: Any) -> dict[str, str]:
    if stored:
        return {"sha256": stored, "computed_by": "component"}
    return {"sha256": digest_json(_dump(component, exclude=exclude)), "computed_by": "report_builder"}


def reproduction_commands(
    run: RunSummary,
    audit: DatasetAuditResult | None,
    cmp: ModelComparisonResult | None,
    prov: ChainVerificationResult | None,
    shifts: Sequence[ShiftResult],
) -> list[str]:
    """Commands that re-create this run's results and verify its artefacts (CLI of docs/dev/API_CONTRACT.md).

    Bundled scenarios are fully determined by the scenario variant and seed (no seed = the bundled demo data).
    For custom runs the input paths are operator-supplied, so they appear as ``<...>`` placeholders next to the
    digest the inputs must match. Verification commands refer to the files of the exported bundle.
    """
    cmds: list[str] = []
    if run.scenario in ("clean", "attack"):
        seed = f" --seed {run.seed}" if run.seed is not None else ""
        cmds.append(f"python -m cvia scenario run {run.scenario}{seed}")
    else:
        if audit is not None:
            ref = " --reference <reference_dir>" if audit.reference is not None else ""
            note = f"  # dataset manifest sha256 {audit.dataset.manifest_sha256}"
            if audit.reference is not None:
                note += f", reference manifest sha256 {audit.reference.manifest_sha256}"
            cmds.append(f"python -m cvia audit <dataset_dir>{ref}{note}")
        if cmp is not None:
            cmds.append(
                f"python -m cvia models compare {cmp.reference.model_id} {cmp.candidate.model_id} "
                f"--access {cmp.access_level}  # sha256 {cmp.reference.sha256} -> {cmp.candidate.sha256}"
            )
        for s in shifts:
            cmds.append(
                f"python -m cvia shift --batch <batch_dir> --reference <reference_dir>"
                f"  # batch '{s.batch.name}' manifest sha256 {s.batch.manifest_sha256}"
            )
    if prov is not None and (prov.n_records > 0 or _checkpoint_failed(prov)):
        cmds.append(
            "python -m cvia verify inference_records.jsonl --pubkey public_key.pem --approved approved_models.json"
            + (" --checkpoint checkpoint.json" if prov.checkpoint else "")
        )
    cmds.append("python verify_report.py report.json --pubkey public_key.pem  # inside the exported bundle")
    cmds.append(
        "openssl pkeyutl -verify -pubin -inkey public_key.pem -rawin -in report.canonical.json -sigfile report.sig"
    )
    return cmds


def _reproducibility(
    run: RunSummary,
    mode: str,
    audit: DatasetAuditResult | None,
    cmp: ModelComparisonResult | None,
    prov: ChainVerificationResult | None,
    tests: Sequence[TamperDemoResult],
    shifts: Sequence[ShiftResult],
    audit_log: Sequence[AuditLogEntry],
    audit_log_head: str,
    audit_log_check: Mapping[str, Any],
) -> dict[str, Any]:
    inputs: dict[str, Any] = {
        "run": {"run_id": run.run_id, "scenario": run.scenario, "seed": run.seed},
        "audit_log_head": audit_log_head,
        "audit_log_entries": len(audit_log),
    }
    params: dict[str, Any] = {}
    digests: dict[str, Any] = {}

    if audit is not None:
        inputs["dataset"] = {
            "name": audit.dataset.name,
            "manifest_sha256": audit.dataset.manifest_sha256,
            "n_images": audit.dataset.n_images,
        }
        if audit.reference is not None:
            inputs["reference"] = _dump(audit.reference)
        if audit.candidate_triggers:
            inputs["candidate_triggers"] = [
                {"trigger_id": t.trigger_id, "pixels_sha256": t.pixels_sha256, "size": t.size}
                for t in audit.candidate_triggers
            ]
        params["dataset_audit"] = {
            "audit": audit.parameters,
            "detectors": {
                d.detector: {"version": d.version, "status": _v(d.status), "parameters": d.parameters}
                for d in audit.detectors
            },
        }
        digests["dataset_audit"] = _result_digest(
            audit,
            audit.result_digest,
            {
                "audit_id": True,
                "created_at": True,
                "runtime_s": True,
                "result_digest": True,
                "detectors": {"__all__": {"runtime_s"}},
            },
        )
    if cmp is not None:
        inputs["models"] = {
            role: {
                "model_id": m.model_id,
                "name": m.name,
                "version": m.version,
                "format": m.format,
                "sha256": m.sha256,
            }
            for role, m in (("reference", cmp.reference), ("candidate", cmp.candidate))
        }
        mp: dict[str, Any] = {
            "access_level": cmp.access_level,
            "checks": {
                c.check_id: {"access_required": c.access_required, "status": _v(c.status)} for c in cmp.checks
            },
        }
        if cmp.fingerprint is not None:
            fp = cmp.fingerprint
            inputs["battery"] = {
                "battery_id": fp.battery_id,
                "digest": fp.battery_digest,
                "n_inputs": fp.n_inputs,
            }
            mp["fingerprint_quantization"] = fp.quantization
        if cmp.trigger_probe is not None:
            tp = cmp.trigger_probe
            mp["trigger_probe"] = {
                "trigger_id": tp.trigger_id,
                "source_audit_id": tp.source_audit_id,
                "n_probes": tp.n_probes,
                "placement": tp.placement,
                "target_label": tp.target_label,
            }
        params["model_comparison"] = mp
        digests["model_comparison"] = _result_digest(
            cmp, cmp.result_digest, {"comparison_id", "created_at", "runtime_s", "result_digest"}
        )
    if prov is not None:
        inputs["inference_log"] = {
            "n_records": prov.n_records,
            "head_hash": prov.head_hash,
            "key_id": prov.key_id,
            "checkpoint_supplied": prov.checkpoint is not None,
        }
        params["provenance"] = {
            "checks": sorted(
                {ch.check for r in prov.records for ch in r.checks},
                key=lambda c: (_CHECK_ORDER.index(c) if c in _CHECK_ORDER else 99, c),
            ),
        }
        digests["provenance"] = _result_digest(prov, "", {"verified_at"})
    if tests:
        digests["tamper_tests"] = {
            "sha256": digest_json(
                [_dump(t, exclude={"verification": {"verified_at"}, "tampered_log_uri": True}) for t in tests]
            ),
            "computed_by": "report_builder",
        }
    if shifts:
        inputs["shift"] = [
            {
                "shift_id": s.shift_id,
                "batch": s.batch.name,
                "batch_manifest_sha256": s.batch.manifest_sha256,
                "batch_images": s.batch.n_images,
                "reference": s.reference.name,
                "reference_manifest_sha256": s.reference.manifest_sha256,
            }
            for s in shifts
        ]
        keys = _shift_keys(shifts)
        params["shift"] = {
            key: {
                "statistic": s.score.statistic,
                "bandwidth": s.score.bandwidth,
                "n_permutations": s.score.n_permutations,
                "calibration": _dump(s.calibration, exclude={"null_quantiles"}),
            }
            for key, s in zip(keys, shifts)
        }
        digests["shift"] = {
            key: _result_digest(s, s.result_digest, {"shift_id", "created_at", "runtime_s", "result_digest"})
            for key, s in zip(keys, shifts)
        }
    return {
        "tool": {"name": TOOL_NAME, "version": __version__},
        "mode": mode,
        "runtime": _lib_versions(),
        "inputs": inputs,
        "parameters": params,
        "result_digests": digests,
        "result_digest_method": "SHA-256 of canonical_json(normalize_floats(result, 6 decimals)); where the "
        "component did not supply one, the builder digests the result without identifiers, timestamps and runtimes",
        "commands": reproduction_commands(run, audit, cmp, prov, shifts),
        "audit_log_verification": dict(audit_log_check),
        "disposition_policy": list(DISPOSITION_POLICY),
        "signature_scheme": {
            "alg": "Ed25519",
            "signed_bytes": "canonical_json(normalize_floats(report without 'signature', 6 decimals)): sorted keys, "
            "',' ':' separators, UTF-8, every non-integer number as a fixed-point decimal string",
            "signed_digest": "SHA-256 (hex) of the signed bytes",
        },
    }


# ------------------------------------------------------------------------------------------------ build


def _sort_findings(findings: Iterable[Finding]) -> list[Finding]:
    seen: set[str] = set()
    uniq: list[Finding] = []
    for f in findings:
        if f.id in seen:
            continue
        seen.add(f.id)
        uniq.append(f)
    order = {f.id: i for i, f in enumerate(uniq)}
    return sorted(
        uniq,
        key=lambda f: (
            -SEVERITY_ORDER[_v(f.severity)],
            -DISPOSITION_ORDER[_v(f.disposition)],
            -float(f.confidence),
            _CAPABILITY_ORDER.get(str(f.capability), 9),
            order[f.id],
        ),
    )


def _coerce_log(entries: Sequence[AuditLogEntry | Mapping[str, Any]] | None) -> list[AuditLogEntry]:
    out = []
    for e in entries or []:
        out.append(e if isinstance(e, AuditLogEntry) else AuditLogEntry.model_validate(dict(e)))
    return out


_GENESIS = "0" * 64


def audit_log_verification(
    entries: Sequence[AuditLogEntry], head: str, public_key_pem: str | bytes | None
) -> dict[str, Any]:
    """Check the audit-log entries a report embeds against the head it states (before they are signed in).

    Returns ``{"status", "detail", "entries", "head", "key_id"}`` with status

    * ``verified`` — every entry hash and Ed25519 signature verifies with ``public_key_pem`` (via
      :func:`cvia.provenance.audit_log.verify_audit_entries`), the chain starts at the genesis entry, links and
      sequence numbers are contiguous and the newest entry is the stated head;
    * ``linked`` — links, sequence numbers and head are consistent, but signatures could not be checked (no
      public key, entries signed by another key, or the entries are a suffix that does not start at genesis);
    * ``failed`` — an inconsistency or invalid entry was found (``detail`` names the first one);
    * ``empty`` / ``unverified`` — no entries (``unverified`` when a head is stated without entries).
    """
    n = len(entries)
    info: dict[str, Any] = {"entries": n, "head": head or None, "key_id": None}
    if not entries:
        if head and head != _GENESIS:
            return {
                **info,
                "status": "unverified",
                "detail": "a head is stated but no entries are embedded, so the head cannot be checked",
            }
        return {**info, "status": "empty", "detail": "no audit-log entries were supplied"}
    problems: list[str] = []
    if entries[0].sequence == 0 and entries[0].prev_hash != _GENESIS:
        problems.append("the first entry (sequence 0) does not start from the genesis hash")
    for prev, cur in pairwise(entries):
        if cur.sequence != prev.sequence + 1:
            problems.append(
                f"entry sequence {cur.sequence} follows {prev.sequence}: entries deleted, inserted or reordered"
            )
            break
        if cur.prev_hash != prev.entry_hash:
            problems.append(
                f"entry {cur.sequence} does not link to entry {prev.sequence} (broken hash chain)"
            )
            break
    if head and entries[-1].entry_hash != head:
        problems.append(
            f"the newest embedded entry (sequence {entries[-1].sequence}, hash {entries[-1].entry_hash[:12]}) is "
            f"not the stated head {head[:12]} (entries missing, added or out of date)"
        )
    if problems:
        return {**info, "status": "failed", "detail": "; ".join(problems)}
    head_note = "" if head else "; no head was stated, so deletion of the newest entries is not detectable"
    key_ids = sorted({e.key_id for e in entries})
    if public_key_pem is None:
        return {
            **info,
            "status": "linked",
            "detail": "hash links, sequence numbers and head are consistent; entry signatures were not checked "
            "because the report is unsigned (no public key available to the builder)" + head_note,
        }
    try:
        kid = key_id_for_raw(raw_public_key(public_key_pem))
    except (ValueError, TypeError) as e:
        return {
            **info,
            "status": "linked",
            "detail": f"hash links, sequence numbers and head are consistent; entry signatures were not checked "
            f"because the public key is unusable ({e})" + head_note,
        }
    info["key_id"] = kid
    if key_ids != [kid]:
        return {
            **info,
            "status": "linked",
            "detail": f"hash links, sequence numbers and head are consistent; entry signatures were not checked "
            f"because the entries are signed by key(s) {', '.join(key_ids)}, not the report signer {kid}"
            + head_note,
        }
    if entries[0].sequence != 0:
        return {
            **info,
            "status": "linked",
            "detail": f"hash links, sequence numbers and head are consistent; the entries start at sequence "
            f"{entries[0].sequence}, not at the genesis entry, so entry signatures were not checked"
            + head_note,
        }
    from cvia.provenance.audit_log import verify_audit_entries

    pem = public_key_pem.decode("ascii") if isinstance(public_key_pem, (bytes, bytearray)) else public_key_pem
    ok, detail = verify_audit_entries(entries, pem, head or None)
    return {**info, "status": "verified" if ok else "failed", "detail": detail + (head_note if ok else "")}


def audit_log_findings(check: Mapping[str, Any]) -> list[Finding]:
    """A system finding when :func:`audit_log_verification` failed."""
    if check.get("status") != "failed":
        return []
    head = str(check.get("head") or "audit-log")
    detail = str(check.get("detail") or "")
    return [
        Finding(
            id=finding_id("system.audit_log", head, detail),
            capability="system",
            detector="system.audit_log",
            title="Workbench audit log failed verification",
            reason=(
                f"Before signing, the report builder checked the {check.get('entries')} embedded audit-log entries "
                f"against the stated head: {_sentence(detail).rstrip('.')}. The audit trail recorded in this report "
                "cannot be relied on until this is explained; the analysis results in the other sections are not "
                "derived from the audit log and are not affected by this check."
            ),
            assets=[AssetRef(kind="audit_chain", id=head, label="workbench audit log")],
            measurements=[Measurement(name="entries", value=int(check.get("entries") or 0))],
            evidence=[Evidence(kind="text", title="Audit-log check", data={"text": detail})],
            severity=Severity.MEDIUM,
            confidence=1.0,
            disposition=default_disposition(Severity.MEDIUM, 1.0),
            access_required="records",
            tags=["audit-log"],
        )
    ]


def build_report(
    run: RunSummary,
    audit: DatasetAuditResult | None,
    comparison: ModelComparisonResult | None,
    provenance: ChainVerificationResult | None,
    tamper_tests: Sequence[TamperDemoResult] | None,
    shifts: Sequence[ShiftResult] | None,
    audit_log: Sequence[AuditLogEntry | Mapping[str, Any]] | None,
    audit_log_head: str,
    signer: ReportSigner | None = None,
    mode: str = "local",
    *,
    report_id: str | None = None,
    generated_at: str | None = None,
) -> AssuranceReport:
    """Assemble (and optionally sign) the assurance report for one run.

    Any component may be ``None``/empty; its section is then ``not_assessed`` with the reason. ``report_id`` and
    ``generated_at`` default to a fresh id and the current UTC time (pass them for byte-reproducible reports).

    ``audit_log`` and ``audit_log_head`` must be one consistent snapshot of the workbench audit log (the head is
    the ``entry_hash`` of the newest entry passed); they are checked with :func:`audit_log_verification` and an
    inconsistency becomes a system finding.
    """
    tests = list(tamper_tests or [])
    shift_list = list(shifts or [])
    log = _coerce_log(audit_log)
    log_check = audit_log_verification(
        log, audit_log_head, signer.public_key_pem if signer is not None else None
    )

    outcomes = {
        "dataset": _dataset_section(audit),
        "model": _model_section(comparison),
        "provenance": _provenance_section(provenance, tests),
        "shift": _shift_section(shift_list),
    }
    sections = {k: o.section for k, o in outcomes.items()}

    all_findings: list[Finding] = []
    if audit is not None:
        all_findings.extend(audit.findings)
    if comparison is not None:
        all_findings.extend(comparison.findings)
    all_findings.extend(outcomes["provenance"].findings)
    for s in shift_list:
        all_findings.extend(s.findings)
    all_findings.extend(audit_log_findings(log_check))
    findings = _sort_findings(all_findings)

    computed = [k for k in SECTION_KEYS if _v(sections[k].status) == Status.COMPUTED.value]
    missing = [k for k in SECTION_KEYS if k not in computed]
    if computed:
        overall = worst_disposition(
            [sections[k].disposition for k in computed if sections[k].disposition is not None]
            + [f.disposition for f in findings]
        )
    else:
        overall = Disposition.REVIEW

    # Headline: overall disposition + up to three drivers, the sections that set the disposition first.
    if computed:
        ranked = sorted(
            computed,
            key=lambda k: (
                -DISPOSITION_ORDER[_v(sections[k].disposition or "accept")],
                SECTION_KEYS.index(k),
            ),
        )
        drivers = [outcomes[k].driver for k in ranked if outcomes[k].driver][:3]
        headline = f"{_v(overall).upper()}: " + "; ".join(drivers)
        if missing:
            headline += f"; not assessed: {_join(missing)}"
        headline += "."
    else:
        headline = (
            "REVIEW: no component (dataset, model, provenance, shift) was assessed - this report supports no "
            "acceptance decision."
        )

    sev = _severity_counts(findings)
    disp = _disposition_counts(findings)
    key_points: list[str] = []
    for k in SECTION_KEYS:
        o = outcomes[k]
        if _v(o.section.status) == Status.COMPUTED.value:
            key_points.extend(_sentence(p) for p in o.points)
        else:
            key_points.append(f"{SECTION_TITLES[k]} not assessed: {o.section.not_assessed_reason}")
    if log_check["status"] == "failed":
        key_points.append(_sentence(f"Workbench audit-log check failed: {log_check['detail']}"))
    key_points.append(
        f"{_plural(len(findings), 'finding')} in total: {_severity_text(sev)}; dispositions: "
        f"{disp['quarantine']} quarantine, {disp['review']} review, {disp['accept']} accept."
    )

    rid = report_id or new_id("report")
    run_copy = run.model_copy(update={"report_id": rid, "overall_disposition": overall, "headline": headline})
    contributors: list[ContributorRisk] = (
        sorted(audit.contributors, key=lambda c: (-c.risk_score, c.contributor)) if audit is not None else []
    )

    report = AssuranceReport(
        report_id=rid,
        generated_at=generated_at or utc_now_iso(),
        tool={"name": TOOL_NAME, "version": __version__, "mode": mode},
        run=run_copy,
        overall_disposition=overall,
        headline=headline,
        key_points=key_points,
        severity_counts=sev,
        disposition_counts=disp,
        sections=sections,
        access_assumptions=_access_assumptions(audit, comparison, provenance, tests, shift_list),
        contributors=contributors,
        findings=findings,
        dataset_audit=audit,
        model_comparison=comparison,
        provenance=provenance,
        tamper_tests=tests,
        shift=shift_list,
        coverage=[c.model_copy() for c in COVERAGE],
        unsupported_conditions=list(UNSUPPORTED_CONDITIONS),
        limitations=list(LIMITATIONS),
        reproducibility=_reproducibility(
            run, mode, audit, comparison, provenance, tests, shift_list, log, audit_log_head, log_check
        ),
        audit_log=log,
        audit_log_head=audit_log_head,
        signature=None,
    )
    if signer is not None:
        report = sign_report(report, signer)
    return report
