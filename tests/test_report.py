"""Tests for cvia.reporting: report builder, signature, schema, HTML rendering, export bundle, coverage matrix.

Component results are hand-constructed pydantic objects with realistic small content so these tests do not
depend on the analysis modules being present.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import re
import shutil
import subprocess
import sys
import zipfile
from html.parser import HTMLParser
from pathlib import Path

import jsonschema
import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

from cvia.core.canonical import canonical_json
from cvia.core.findings import default_disposition
from cvia.core.imageio import to_png_bytes
from cvia.core.schemas import (
    AssetRef,
    AssuranceReport,
    AuditLogEntry,
    CandidateTrigger,
    ChainVerificationResult,
    CheckResult,
    ContributorRisk,
    DatasetAuditResult,
    DatasetSummary,
    Detection,
    DetectorRun,
    DuplicateCluster,
    DuplicateMember,
    Evidence,
    Finding,
    FingerprintSummary,
    Measurement,
    ModelComparisonResult,
    ModelInfo,
    ParamDiffSummary,
    PatternCluster,
    PatternOccurrence,
    PerInputDiff,
    RecordVerification,
    ReferenceSummary,
    RiskComponent,
    RiskImpact,
    RunSummary,
    ShiftAttribution,
    ShiftCalibration,
    ShiftExample,
    ShiftFeature,
    ShiftIndicator,
    ShiftResult,
    ShiftScore,
    SubmissionView,
    TamperDemoResult,
    TensorDiff,
    TriggerProbeExample,
    TriggerProbeSummary,
    VerificationCheck,
)
from cvia.reporting import coverage as cov
from cvia.reporting import standalone_verify_report as sv
from cvia.reporting.builder import DISPOSITION_POLICY, SECTION_KEYS, build_report
from cvia.reporting.export import export_report_bundle
from cvia.reporting.html import render_html
from cvia.reporting.schema_export import DEFAULT_SCHEMA_PATH, report_json_schema, schema_text
from cvia.reporting.signing import (
    explain_report_signature,
    raw_public_key,
    report_signing_bytes,
    verify_report_signature,
)

ROOT = Path(__file__).resolve().parent.parent
TS = "2026-09-28T10:00:00.000000Z"
AUDIT_ID = "audit-unit01"
IMG_URI = f"/api/audits/{AUDIT_ID}/images/0123456789abcdef"
PAT_URI = f"/api/artifacts/{AUDIT_ID}/pattern-P1.png"
PATCH_URI = f"/api/artifacts/{AUDIT_ID}/occ-P1-0.png"
SHIFT_URI = "/api/shift/sets/batch-b/images/fedcba9876543210"
XSS = "<script>alert(1)</script>"


# ------------------------------------------------------------------------------------------------ fixtures


class _Signer:
    """Duck-typed signer (same interface as cvia.provenance.keys.SigningKey)."""

    def __init__(self, key: Ed25519PrivateKey | None = None):
        self._k = key or Ed25519PrivateKey.generate()
        pub = self._k.public_key()
        self.public_key_pem = pub.public_bytes(Encoding.PEM, PublicFormat.SubjectPublicKeyInfo).decode(
            "ascii"
        )
        self.key_id = hashlib.sha256(pub.public_bytes(Encoding.Raw, PublicFormat.Raw)).hexdigest()[:16]

    def sign(self, data: bytes) -> bytes:
        return self._k.sign(data)


def _png(color=(200, 30, 30), size=16) -> bytes:
    import numpy as np

    arr = np.zeros((size, size, 3), np.uint8)
    arr[...] = color
    return to_png_bytes(arr)


def _run(scenario="attack", seed=2026) -> RunSummary:
    return RunSummary(
        run_id="run-unit01",
        scenario=scenario,
        seed=seed,
        created_at=TS,
        status="done",
        dataset_audit_id=AUDIT_ID,
    )


def _finding(fid, capability, detector, title, severity, confidence, **kw) -> Finding:
    return Finding(
        id=fid,
        capability=capability,
        detector=detector,
        title=title,
        reason=kw.pop("reason", f"{title}: measured value exceeds the calibrated threshold."),
        assets=kw.pop("assets", [AssetRef(kind="dataset", id="unit")]),
        severity=severity,
        confidence=confidence,
        disposition=default_disposition(severity, confidence),
        **kw,
    )


def make_audit(title_override: str | None = None) -> DatasetAuditResult:
    f_pattern = _finding(
        "dataset.repeated_pattern:aaa111",
        "dataset",
        "dataset.repeated_pattern",
        title_override or "Repeated 8x8 pattern P1 in 6 images of C-TWO",
        "high",
        0.86,
        reason="A tight cluster (mean NCC 0.95) of an 8x8 patch recurs in 6 images; 100% from C-TWO "
        "(binomial p=0.0156), all inside 'building' boxes (lift 4.0). Consistent with a patch-trigger backdoor.",
        assets=[
            AssetRef(kind="pattern_cluster", id="P1"),
            AssetRef(kind="image", id="C-TWO/IMG_a1.jpg", contributor="C-TWO", uri=IMG_URI),
        ],
        measurements=[
            Measurement(
                name="source_concentration",
                value=1.0,
                threshold=0.8,
                comparator=">=",
                unit="fraction",
                description="share of occurrences from the dominant contributor",
            ),
            Measurement(name="source_enrichment_p", value=0.0156, threshold=0.01, comparator="<"),
            Measurement(name="label_lift", value=4.0, threshold=2.0, comparator=">="),
        ],
        evidence=[
            Evidence(
                kind="image",
                title="Occurrence in C-TWO/IMG_a1.jpg",
                assets=[AssetRef(kind="image", id="C-TWO/IMG_a1.jpg", uri=IMG_URI)],
                data={
                    "image_uri": IMG_URI,
                    "width": 160,
                    "height": 160,
                    "annotations": [
                        {
                            "bbox": [40, 50, 30, 20],
                            "label": "building",
                            "highlight": True,
                            "note": "given label",
                        }
                    ],
                    "regions": [{"bbox": [48, 55, 8, 8], "label": "pattern", "style": "alert"}],
                },
            ),
            Evidence(
                kind="patch_grid",
                title="Recovered pattern and occurrences",
                data={
                    "recovered_uri": PAT_URI,
                    "patches": [
                        {
                            "uri": PATCH_URI,
                            "image_id": "C-TWO/IMG_a1.jpg",
                            "image_uri": IMG_URI,
                            "bbox": [48, 55, 8, 8],
                            "similarity": 0.97,
                            "contributor": "C-TWO",
                            "label": "building",
                        }
                    ],
                },
            ),
            Evidence(
                kind="chart",
                title="Occurrences per contributor",
                data={
                    "type": "bar",
                    "labels": ["C-ONE", "C-TWO"],
                    "values": [0, 6],
                    "threshold": 2,
                    "unit": "images",
                },
            ),
            Evidence(
                kind="table",
                title="Occurrences",
                data={"columns": ["image", "similarity"], "rows": [["C-TWO/IMG_a1.jpg", 0.97]]},
            ),
        ],
        risk_impact=[RiskImpact(contributor="C-TWO", component="repeated_pattern", points=55.0)],
        tags=["backdoor", "trigger"],
    )
    f_struct = _finding(
        "dataset.structural:bbb222",
        "dataset",
        "dataset.structural",
        "1 box overruns the image border (C-ONE)",
        "low",
        0.9,
        measurements=[Measurement(name="n_boxes", value=1)],
        evidence=[
            Evidence(
                kind="text", title="Validator message", data={"text": "bbox [150,10,20,20] exceeds 160 px"}
            )
        ],
    )
    return DatasetAuditResult(
        audit_id=AUDIT_ID,
        created_at=TS,
        dataset=DatasetSummary(
            name="unit-attack",
            manifest_sha256="a" * 64,
            n_images=48,
            n_annotations=131,
            categories=["vehicle", "aircraft", "building", "storage_tank"],
            contributors=["C-ONE", "C-TWO"],
            formats=["coco", "yolo"],
            submissions=[
                SubmissionView(
                    contributor="C-ONE",
                    format="coco",
                    path="contributions/C-ONE",
                    n_images=24,
                    n_annotations=66,
                    category_map={"1": "vehicle", "2": "aircraft"},
                    n_issues=1,
                ),
                SubmissionView(
                    contributor="C-TWO",
                    format="yolo",
                    path="contributions/C-TWO",
                    n_images=24,
                    n_annotations=65,
                    category_map={"0": "vehicle"},
                    n_issues=0,
                ),
            ],
        ),
        reference=ReferenceSummary(name="declared-clean-reference-v1", n_images=40, manifest_sha256="b" * 64),
        detectors=[
            DetectorRun(
                detector="dataset.repeated_pattern",
                version="1.0",
                status="computed",
                runtime_s=1.25,
                n_findings=1,
                parameters={"ncc_threshold": 0.9, "patch_sizes": [6, 8, 12]},
            ),
            DetectorRun(
                detector="dataset.structural", version="1.0", status="computed", runtime_s=0.01, n_findings=1
            ),
            DetectorRun(
                detector="dataset.ood",
                version="1.0",
                status="not_assessed",
                runtime_s=0.0,
                n_findings=0,
                notes="reference set smaller than the calibration minimum",
            ),
        ],
        findings=[f_pattern, f_struct],
        contributors=[
            ContributorRisk(
                contributor="C-ONE",
                n_images=24,
                n_annotations=66,
                batches=["b1"],
                formats=["coco"],
                risk_score=4.2,
                band="low",
                disposition="accept",
                confidence=0.8,
                components=[
                    RiskComponent(
                        name="structural",
                        label="Structural defects",
                        weight=0.2,
                        strength=0.21,
                        points=4.2,
                        summary="1 border overrun",
                    )
                ],
                flagged_images=1,
                summary="Only benign structural defects.",
            ),
            ContributorRisk(
                contributor="C-TWO",
                n_images=24,
                n_annotations=65,
                batches=["b1", "b2"],
                formats=["yolo"],
                risk_score=72.4,
                band="high",
                disposition="quarantine",
                confidence=0.86,
                components=[
                    RiskComponent(
                        name="repeated_pattern",
                        label="Repeated trigger-like pattern",
                        weight=0.65,
                        strength=0.93,
                        points=55.0,
                        summary="P1 concentrated in this source",
                        finding_ids=["dataset.repeated_pattern:aaa111"],
                    ),
                    RiskComponent(
                        name="label_consistency",
                        label="Cross-source label conflicts",
                        weight=0.5,
                        strength=0.5,
                        points=17.4,
                        summary="5 label conflicts",
                    ),
                ],
                flagged_images=6,
                summary="Repeated pattern and label conflicts concentrated in this source.",
            ),
        ],
        pattern_clusters=[
            PatternCluster(
                cluster_id="P1",
                support_images=6,
                n_occurrences=6,
                tightness=0.95,
                complexity=0.41,
                rarity=0.9,
                contributors={"C-TWO": 6},
                source_concentration=1.0,
                source_enrichment_p=0.0156,
                label_association={"label": "building", "fraction": 1.0, "base_rate": 0.25, "lift": 4.0},
                placement="inside_box",
                inside_box_fraction=1.0,
                suspicion=0.91,
                suspicious=True,
                recovered_uri=PAT_URI,
                occurrences=[
                    PatternOccurrence(
                        image_id="C-TWO/IMG_a1.jpg",
                        contributor="C-TWO",
                        bbox=[48, 55, 8, 8],
                        similarity=0.97,
                        uri=PATCH_URI,
                        inside_box_label="building",
                    )
                ],
                finding_id="dataset.repeated_pattern:aaa111",
            ),
            PatternCluster(
                cluster_id="P2",
                support_images=3,
                n_occurrences=3,
                tightness=0.8,
                complexity=0.1,
                rarity=0.2,
                contributors={"C-ONE": 2, "C-TWO": 1},
                source_concentration=0.67,
                source_enrichment_p=0.5,
                label_association={},
                placement="outside_box",
                inside_box_fraction=0.0,
                suspicion=0.12,
                suspicious=False,
            ),
        ],
        duplicate_clusters=[
            DuplicateCluster(
                cluster_id="D1",
                kind="exact",
                members=[
                    DuplicateMember(
                        image_id="C-ONE/IMG_d1.jpg", contributor="C-ONE", distance=0, labels=["vehicle"]
                    ),
                    DuplicateMember(
                        image_id="C-ONE/IMG_d2.jpg", contributor="C-ONE", distance=0, labels=["aircraft"]
                    ),
                ],
                contributors={"C-ONE": 2},
                label_conflict=True,
            )
        ],
        candidate_triggers=[
            CandidateTrigger(
                trigger_id="T1",
                cluster_id="P1",
                source_audit_id=AUDIT_ID,
                size=[8, 8],
                uri=PAT_URI,
                pixels_sha256="c" * 64,
                placement="inside_box",
                target_label="building",
            )
        ],
        parameters={"seed": 0, "max_side": 160},
        runtime_s=2.5,
        result_digest="",
    )


def _model(mid, name, version, sha, access, approved) -> ModelInfo:
    return ModelInfo(
        model_id=mid,
        name=name,
        version=version,
        format="onnx",
        sha256=sha,
        size_bytes=204_800,
        access_level=access,
        approved=approved,
        param_count=51_000,
    )


def make_comparison(extra_findings: list[Finding] | None = None) -> ModelComparisonResult:
    f_model = _finding(
        "model.behavioural_fingerprint:ccc333",
        "model",
        "model.behavioural_fingerprint",
        "Candidate behaviour differs from the approved reference on 4 of 40 battery inputs",
        "high",
        0.9,
        assets=[AssetRef(kind="model", id="vendor-v1.1")],
        measurements=[Measurement(name="agreement_rate", value=0.9, threshold=1.0, comparator="<")],
        access_required="black_box",
    )
    return ModelComparisonResult(
        comparison_id="cmp-unit01",
        created_at=TS,
        reference=_model("approved-v1", "approved_detector", "1.0", "d" * 64, "white_box", True),
        candidate=_model("vendor-v1.1", "vendor_update", "1.1", "e" * 64, "black_box", False),
        access_level="black_box",
        checks=[
            CheckResult(
                check_id="artifact_identity",
                title="Artifact identity",
                access_required="artifact",
                status="computed",
                outcome="mismatch",
                summary="Candidate SHA-256 is not in the approved registry.",
            ),
            CheckResult(
                check_id="parameter_diff",
                title="Parameter comparison",
                access_required="white_box",
                status="not_assessed",
                summary="Not assessed.",
                not_assessed_reason="candidate declared black-box: weights are not readable",
            ),
            CheckResult(
                check_id="behavioural_fingerprint",
                title="Behavioural fingerprint",
                access_required="black_box",
                status="computed",
                outcome="fail",
                summary="4 of 40 battery inputs changed.",
            ),
        ],
        fingerprint=FingerprintSummary(
            battery_id="cvia-battery-v1",
            battery_digest="f" * 64,
            n_inputs=40,
            quantization="round(raw, 3)",
            reference_fingerprint="1" * 64,
            candidate_fingerprint="2" * 64,
            fingerprints_match=False,
            agreement_rate=0.9,
            n_changed_inputs=4,
            mean_abs_score_delta=0.021,
            max_raw_abs_diff=1.7,
            per_input=[
                PerInputDiff(
                    input_id="ref-03",
                    input_uri="/api/battery/ref-03.png",
                    category="reference scene",
                    reference=[Detection(label="vehicle", score=0.91, bbox=[10, 12, 20, 11])],
                    candidate=[Detection(label="building", score=0.88, bbox=[10, 12, 20, 11])],
                    changed=True,
                    n_added=0,
                    n_removed=0,
                    n_label_changed=1,
                    max_score_delta=0.03,
                    raw_max_abs_diff=1.7,
                    summary="vehicle -> building",
                ),
                PerInputDiff(
                    input_id="ref-04",
                    category="reference scene",
                    reference=[],
                    candidate=[],
                    changed=False,
                    n_added=0,
                    n_removed=0,
                    n_label_changed=0,
                    max_score_delta=0.0,
                    raw_max_abs_diff=0.0,
                    summary="unchanged",
                ),
            ],
        ),
        param_diff=ParamDiffSummary(
            n_tensors=2,
            n_changed=1,
            identical=False,
            architecture_identical=True,
            tensors=[
                TensorDiff(
                    name="head.weight",
                    shape=[9, 32, 1, 1],
                    ref_l2=3.1,
                    cand_l2=3.4,
                    rel_change=0.12,
                    max_abs_diff=0.8,
                    changed=True,
                ),
                TensorDiff(
                    name="stem.weight",
                    shape=[16, 3, 3, 3],
                    ref_l2=5.0,
                    cand_l2=5.0,
                    rel_change=0.0,
                    max_abs_diff=0.0,
                    changed=False,
                ),
            ],
        ),
        trigger_probe=TriggerProbeSummary(
            trigger_id="T1",
            source_audit_id=AUDIT_ID,
            trigger_uri=PAT_URI,
            n_probes=24,
            placement="inside_box",
            target_label="building",
            reference_flip_rate=0.0,
            candidate_flip_rate=0.83,
            reference_control_flip_rate=0.0,
            candidate_control_flip_rate=0.04,
            reference_target_rate=0.0,
            candidate_target_rate=0.79,
            examples=[
                TriggerProbeExample(
                    input_id="ref-03",
                    clean_uri="/api/battery/ref-03.png",
                    patched_uri="/api/artifacts/cmp-unit01/probe-ref-03.png",
                    reference_before=[Detection(label="vehicle", score=0.9, bbox=[1, 2, 3, 4])],
                    reference_after=[Detection(label="vehicle", score=0.89, bbox=[1, 2, 3, 4])],
                    candidate_before=[Detection(label="vehicle", score=0.9, bbox=[1, 2, 3, 4])],
                    candidate_after=[Detection(label="building", score=0.8, bbox=[1, 2, 3, 4])],
                )
            ],
            interpretation="The recovered pattern flips the candidate's predictions to 'building' far more often "
            "than the reference or the control patch.",
        ),
        verdict="modified",
        verdict_summary="Candidate differs from the approved reference in identity and battery behaviour.",
        establishes=["The candidate is not the approved artifact (SHA-256 differs)."],
        does_not_establish=["Behavioural difference is not proof of malicious intent."],
        findings=[f_model, *(extra_findings or [])],
    )


_ALL_CHECKS = [
    "schema",
    "key",
    "signature",
    "record_hash",
    "output_digest",
    "config_digest",
    "chain_link",
    "sequence",
    "replay",
    "model_approved",
    "input_digest",
    "reexecution",
    "checkpoint",
]


def make_chain(valid: bool = True, n: int = 3, checkpoint: bool = True) -> ChainVerificationResult:
    recs = []
    for i in range(n):
        bad = (not valid) and i == 1
        checks = []
        for c in _ALL_CHECKS:
            if c in ("input_digest", "reexecution"):
                checks.append(
                    VerificationCheck(
                        check=c, status="skipped", detail="inputs not available to the verifier"
                    )
                )
            elif bad and c in ("output_digest", "signature"):
                checks.append(
                    VerificationCheck(
                        check=c,
                        status="fail",
                        detail="output altered: detections do not match output.sha256"
                        if c == "output_digest"
                        else "signature does not verify",
                    )
                )
            else:
                checks.append(VerificationCheck(check=c, status="pass", detail="ok"))
        recs.append(
            RecordVerification(
                index=i,
                sequence=i,
                run_id=f"{i:032x}",
                record_hash=f"{i + 1:064x}",
                valid=not bad,
                checks=checks,
                failures=["output altered", "signature does not verify"] if bad else [],
            )
        )
    n_valid = sum(r.valid for r in recs)
    return ChainVerificationResult(
        verified_at=TS,
        valid=n_valid == n,
        n_records=n,
        n_valid=n_valid,
        key_id="0123456789abcdef",
        head_hash="9" * 64,
        records=recs,
        errors=[],
        summary=f"{n_valid}/{n} records valid",
        checkpoint={"payload": {"schema": "cvia.checkpoint/v1", "sequence": n - 1}} if checkpoint else None,
    )


def make_tamper(undetected_kind: str | None = None) -> list[TamperDemoResult]:
    out = []
    for kind, exp in (("alter_output", "output altered"), ("replay", "replayed record"), ("none", "")):
        detected = kind != "none"
        if kind == undetected_kind:
            detected = not detected
        out.append(
            TamperDemoResult(
                kind=kind,
                title=f"Tamper test {kind}",
                description=f"copy of the log with {kind}",
                target_sequence=1 if kind != "none" else None,
                expected_failure=exp or "no failure",
                verification=make_chain(valid=not detected),
                detected=detected,
                detected_reasons=[exp] if detected and exp else [],
            )
        )
    return out


def make_shift(name="batch-b", verdict="environmental_drift", title: str | None = None) -> ShiftResult:
    manip = verdict == "manipulation_indicators"
    f_shift = _finding(
        f"shift.mmd:{name}",
        "shift",
        "shift.mmd",
        title or f"Batch {name} is shifted from the reference",
        "medium",
        0.8,
        assets=[AssetRef(kind="image_batch", id=name)],
        measurements=[Measurement(name="mmd2", value=0.21, threshold=0.05, comparator=">")],
    )
    return ShiftResult(
        shift_id=f"shift-{name}",
        created_at=TS,
        reference=ReferenceSummary(
            name="declared-clean-reference-v1", n_images=160, manifest_sha256="b" * 64
        ),
        batch=ReferenceSummary(name=name, n_images=64, manifest_sha256="7" * 64),
        batch_description=f"Batch {name.upper()} - sortie 12-Sep",
        score=ShiftScore(
            statistic="MMD^2 (RBF, median heuristic)",
            value=0.21,
            threshold=0.05,
            p_value=0.002,
            n_permutations=500,
            ci_low=0.15,
            ci_high=0.27,
            bandwidth=3.2,
        ),
        calibration=ShiftCalibration(
            method="random reference sub-batches vs remaining reference",
            n_null=200,
            false_alarm_target=0.01,
            threshold=0.05,
            null_quantiles={"0.5": 0.011, "0.99": 0.05},
            batch_size=64,
        ),
        features=[
            ShiftFeature(
                name="contrast_rms",
                group="photometric",
                description="RMS contrast",
                ref_mean=0.21,
                ref_std=0.03,
                batch_mean=0.12,
                effect_size=-3.0,
                ks_stat=0.8,
                ks_threshold=0.25,
                shifted=True,
            )
        ],
        indicators=[
            ShiftIndicator(
                name="residual_coherence",
                label="Residual coherence",
                kind="manipulation",
                value=0.9 if manip else 0.1,
                null_mean=0.1,
                threshold=0.4,
                triggered=manip,
                description="coherence of the batch-mean high-pass residual",
            )
        ],
        verdict=verdict,
        verdict_summary=f"Verdict {verdict} from calibrated MMD and indicators.",
        attribution=[
            ShiftAttribution(factor="haze / reduced contrast", strength=0.8, evidence="contrast -3.0 sd")
        ],
        examples=[ShiftExample(image_id="frame_0001", uri=SHIFT_URI, score=3.2, reason="low contrast")],
        uncertainty="p = 0.002 (500 permutations), 95% CI [0.15, 0.27], n = 64; coherent residuals can also come "
        "from sensor fixed-pattern noise.",
        findings=[f_shift],
    )


def make_log() -> list[AuditLogEntry]:
    return [
        AuditLogEntry(
            sequence=0,
            timestamp=TS,
            event="dataset.audit.completed",
            subject=AUDIT_ID,
            details={"n": 1},
            prev_hash="0" * 64,
            entry_hash="1" * 64,
            signature="c2ln",
            key_id="0123456789abcdef",
        ),
        AuditLogEntry(
            sequence=1,
            timestamp=TS,
            event="model.comparison.completed",
            subject="cmp-unit01",
            details={"verdict": "modified"},
            prev_hash="1" * 64,
            entry_hash="2" * 64,
            signature="c2ln",
            key_id="0123456789abcdef",
        ),
    ]


def full_report(signer=None, **kw) -> AssuranceReport:
    return build_report(
        kw.pop("run", _run()),
        kw.pop("audit", make_audit()),
        kw.pop("comparison", make_comparison()),
        kw.pop("provenance", make_chain()),
        kw.pop("tamper_tests", make_tamper()),
        kw.pop("shifts", [make_shift(), make_shift("batch-f", "manipulation_indicators")]),
        make_log(),
        "2" * 64,
        signer=signer,
        mode="local",
        report_id="report-unit01",
        generated_at=TS,
        **kw,
    )


def _signed_envelopes(signer: _Signer, n: int = 3) -> list[dict]:
    envs, prev = [], "0" * 64
    for i in range(n):
        payload = {
            "schema": "cvia.inference-record/v1",
            "log_id": "log-1",
            "sequence": i,
            "run_id": f"{i:032x}",
            "nonce": f"{i:032x}",
            "timestamp": TS,
            "input": {"sha256": "5" * 64, "width": 160, "height": 160, "source": f"battery:ref-{i:02d}"},
            "model": {
                "model_id": "approved-v1",
                "name": "approved_detector",
                "sha256": "d" * 64,
                "format": "onnx",
            },
            "config": {"sha256": "6" * 64, "params": {"conf_threshold": "0.350000"}},
            "output": {
                "sha256": "8" * 64,
                "detections": [
                    {"label": "vehicle", "score": "0.912346", "bbox": ["12.50", "30.00", "20.00", "11.00"]}
                ],
            },
            "prev_record_hash": prev,
            "key_id": signer.key_id,
        }
        body = canonical_json(payload)
        rh = hashlib.sha256(body).hexdigest()
        envs.append(
            {
                "payload": payload,
                "record_hash": rh,
                "signature": base64.b64encode(signer.sign(body)).decode(),
                "alg": "Ed25519",
            }
        )
        prev = rh
    return envs


@pytest.fixture(scope="module")
def signer() -> _Signer:
    return _Signer()


@pytest.fixture(scope="module")
def signed_report(signer) -> AssuranceReport:
    return full_report(signer)


@pytest.fixture(scope="module")
def schema() -> dict:
    return json.loads(DEFAULT_SCHEMA_PATH.read_text(encoding="utf-8"))


# ------------------------------------------------------------------------------------------------ builder


def test_full_report_sections_dispositions_and_headline(signed_report):
    r = signed_report
    assert set(r.sections) == set(SECTION_KEYS)
    assert all(s.status == "computed" for s in r.sections.values())
    assert r.sections["dataset"].disposition == "quarantine"  # C-TWO high band + high/0.86 finding
    assert (
        r.sections["model"].disposition == "quarantine"
    )  # high/0.9 finding over the 'modified' review floor
    assert r.sections["provenance"].disposition == "accept"
    assert r.sections["shift"].disposition == "review"  # drift + manipulation indicators -> review floor
    assert r.overall_disposition == "quarantine"
    assert r.headline.startswith("QUARANTINE: ")
    assert "C-TWO" in r.headline and "72/100" in r.headline
    assert r.run.report_id == r.report_id and r.run.overall_disposition == "quarantine"
    assert r.run.headline == r.headline
    km = r.sections["dataset"].key_metrics
    assert (
        km["images"] == 48
        and km["suspicious_pattern_clusters"] == 1
        and km["highest_risk_contributor"] == "C-TWO"
    )
    assert km["detectors_not_assessed"] == ["dataset.ood"]
    assert r.sections["model"].key_metrics["checks_not_assessed"] == 1
    assert r.sections["provenance"].key_metrics["records_valid"] == 3
    assert r.sections["provenance"].key_metrics["checks_skipped"] == ["input_digest", "reexecution"]
    assert r.sections["shift"].key_metrics["verdicts"]["manipulation_indicators"] == 1
    joined = "\n".join(r.key_points)
    # key points are generated from the supplied results
    assert "Repeated pattern P1: 6 images" in joined and "lift 4" in joined
    assert "evidence-based suspicion, not proof" in joined
    assert "Trigger transplant probe (T1, 24 probes" in joined and "83%" in joined
    assert "Parameter comparison" in joined and "weights are not readable" in joined
    assert "Tamper self-test 'replay'" in joined
    assert "Batch batch-f" in joined and "Residual coherence" in joined
    assert "Dataset detector 'dataset.ood' not assessed" in joined
    assert [c.contributor for c in r.contributors] == ["C-TWO", "C-ONE"]


def test_findings_union_dedup_order_and_counts():
    dup = make_audit().findings[0].model_copy(update={"title": "same id from another component"})
    r = full_report(comparison=make_comparison(extra_findings=[dup]))
    ids = [f.id for f in r.findings]
    assert len(ids) == len(set(ids))
    assert "dataset.repeated_pattern:aaa111" in ids
    kept = next(f for f in r.findings if f.id == "dataset.repeated_pattern:aaa111")
    assert kept.title.startswith("Repeated 8x8 pattern")  # first occurrence wins
    # dataset(2) + model(1, the duplicate dropped) + shift(2); provenance valid and self-tests pass -> no extras
    assert len(r.findings) == 5
    sev_rank = {"info": 0, "low": 1, "medium": 2, "high": 3, "critical": 4}
    ranks = [sev_rank[f.severity] for f in r.findings]
    assert ranks == sorted(ranks, reverse=True)
    assert sum(r.severity_counts.values()) == len(r.findings)
    assert set(r.severity_counts) == set(sev_rank)
    assert r.disposition_counts == {"accept": 1, "review": 2, "quarantine": 2}


def test_all_missing_components_are_not_assessed(schema):
    r = build_report(_run("custom", None), None, None, None, None, None, [], "", signer=None, mode="public")
    for k in SECTION_KEYS:
        s = r.sections[k]
        assert s.status == "not_assessed" and s.disposition is None
        assert s.not_assessed_reason and len(s.not_assessed_reason) > 20
    assert r.overall_disposition == "review"  # an empty assessment supports no acceptance
    assert "no component" in r.headline.lower()
    assert r.findings == [] and r.contributors == [] and r.access_assumptions == []
    assert r.tool["mode"] == "public" and r.signature is None
    assert r.coverage and r.limitations and r.unsupported_conditions
    jsonschema.Draft202012Validator(schema).validate(json.loads(r.model_dump_json()))
    assert "not assessed" in "\n".join(r.key_points)


def test_partial_components_headline_and_access_assumptions():
    r = build_report(
        _run("custom", None),
        None,
        None,
        None,
        [],
        [make_shift("batch-a", "no_material_shift")],
        [],
        "",
        mode="local",
    )
    assert r.sections["shift"].status == "computed"
    assert r.sections["shift"].disposition == "review"  # its medium finding still requires review
    assert r.overall_disposition == "review"
    assert "not assessed: dataset, model and provenance" in r.headline
    assert [a.access_level for a in r.access_assumptions] == ["data"]
    assert "batch-a" in r.access_assumptions[0].asset


def test_access_assumptions_cover_every_component(signed_report):
    aa = signed_report.access_assumptions
    assets = " | ".join(a.asset for a in aa)
    assert "Contributed dataset 'unit-attack'" in assets and "Declared clean reference" in assets
    assert (
        "Approved reference model 'approved_detector' v1.0" in assets
        and "Candidate model 'vendor_update'" in assets
    )
    levels = {a.asset.split(" (")[0]: a.access_level for a in aa}
    assert levels["Approved reference model 'approved_detector' v1.0"] == "white_box"
    assert levels["Candidate model 'vendor_update' v1.1"] == "black_box"
    prov = next(a for a in aa if a.asset.startswith("Signed inference log"))
    assert prov.access_level == "records" and "0123456789abcdef" in prov.justification
    assert "approved-model registry" in prov.justification and "signed checkpoint" in prov.justification
    assert sum(1 for a in aa if a.asset.startswith("Incoming batch")) == 2


def test_reproducibility_block(signed_report):
    rp = signed_report.reproducibility
    assert rp["tool"]["name"] == "cvia-workbench" and rp["mode"] == "local"
    assert rp["inputs"]["dataset"]["manifest_sha256"] == "a" * 64
    assert rp["inputs"]["reference"]["manifest_sha256"] == "b" * 64
    assert rp["inputs"]["battery"]["digest"] == "f" * 64
    assert rp["inputs"]["models"]["candidate"]["sha256"] == "e" * 64
    assert rp["inputs"]["shift"][0]["batch_manifest_sha256"] == "7" * 64
    assert rp["inputs"]["candidate_triggers"][0]["pixels_sha256"] == "c" * 64
    assert rp["inputs"]["audit_log_head"] == "2" * 64
    assert (
        rp["parameters"]["dataset_audit"]["detectors"]["dataset.repeated_pattern"]["parameters"][
            "ncc_threshold"
        ]
        == 0.9
    )
    assert rp["parameters"]["model_comparison"]["trigger_probe"]["n_probes"] == 24
    assert rp["parameters"]["shift"]["batch-b"]["calibration"]["n_null"] == 200
    digests = rp["result_digests"]
    assert re.fullmatch(r"[0-9a-f]{64}", digests["dataset_audit"]["sha256"])
    assert digests["dataset_audit"]["computed_by"] == "report_builder"
    assert set(digests["shift"]) == {"batch-b", "batch-f"}
    assert "python -m cvia scenario run attack --seed 2026" in rp["commands"]
    assert any(c.startswith("openssl pkeyutl -verify") for c in rp["commands"])
    assert (
        "python -m cvia verify inference_records.jsonl --pubkey public_key.pem --approved approved_models.json "
        "--checkpoint checkpoint.json"
    ) in rp["commands"]
    assert rp["runtime"]["python"]


def test_reproduction_commands_for_custom_runs():
    r = build_report(
        _run("custom", None), make_audit(), make_comparison(), None, None, [make_shift()], [], ""
    )
    cmds = r.reproducibility["commands"]
    assert not any("scenario run" in c for c in cmds)
    assert any(
        c.startswith("python -m cvia audit <dataset_dir> --reference <reference_dir>") and "a" * 64 in c
        for c in cmds
    )
    assert any(
        c.startswith("python -m cvia models compare approved-v1 vendor-v1.1 --access black_box") for c in cmds
    )
    assert any(c.startswith("python -m cvia shift --batch <batch_dir>") and "7" * 64 in c for c in cmds)
    assert not any(c.startswith("python -m cvia verify") for c in cmds)  # no inference log in this run


def test_component_result_digest_is_independent_of_ids_and_time():
    a1 = make_audit()
    a2 = make_audit().model_copy(update={"created_at": "2030-01-01T00:00:00.000000Z", "runtime_s": 99.0})
    r1 = build_report(_run(), a1, None, None, None, None, [], "", report_id="r1", generated_at=TS)
    r2 = build_report(_run(), a2, None, None, None, None, [], "", report_id="r1", generated_at=TS)
    d1 = r1.reproducibility["result_digests"]["dataset_audit"]["sha256"]
    assert d1 == r2.reproducibility["result_digests"]["dataset_audit"]["sha256"]
    a3 = make_audit().model_copy(update={"result_digest": "4" * 64})
    r3 = build_report(_run(), a3, None, None, None, None, [], "")
    assert r3.reproducibility["result_digests"]["dataset_audit"] == {
        "sha256": "4" * 64,
        "computed_by": "component",
    }


def test_invalid_chain_produces_quarantine_findings():
    r = full_report(provenance=make_chain(valid=False))
    prov = [f for f in r.findings if f.capability == "provenance"]
    assert {f.detector for f in prov} == {"provenance.signature", "provenance.output_digest"}
    for f in prov:
        assert f.severity == "critical" and f.disposition == "quarantine" and f.access_required == "records"
        assert "sequence 1" in f.reason and f.measurements[0].value == 1
        assert f.evidence[0].kind == "table" and f.evidence[0].data["rows"][0][1] == 1
    assert r.sections["provenance"].disposition == "quarantine"
    assert r.sections["provenance"].key_metrics["records_invalid"] == 1
    assert "1 of 3 inference records failed verification" in r.sections["provenance"].summary
    again = full_report(provenance=make_chain(valid=False))
    assert sorted(f.id for f in prov) == sorted(f.id for f in again.findings if f.capability == "provenance")


def test_policy_floor_is_explained_when_it_sets_the_disposition():
    cmp = make_comparison()
    review_only = [f.model_copy(update={"severity": "medium", "disposition": "review"}) for f in cmp.findings]
    cmp = cmp.model_copy(update={"verdict": "substituted", "findings": review_only})
    r = full_report(comparison=cmp)
    s = r.sections["model"]
    assert s.disposition == "quarantine"
    assert "set by the report's disposition policy for model verdict 'substituted'" in s.summary
    assert "its findings are at most 'review'" in s.summary
    # default fixture: findings already quarantine -> no policy note
    assert "disposition policy" not in full_report().sections["model"].summary
    # a drift-only batch with no findings is held at review by the shift floor and says so
    quiet = make_shift().model_copy(update={"findings": []})
    r2 = build_report(_run(), None, None, None, None, [quiet], [], "")
    assert r2.sections["shift"].disposition == "review"
    assert "shift verdict 'environmental_drift'" in r2.sections["shift"].summary
    assert "it produced no findings" in r2.sections["shift"].summary
    policy = r.reproducibility["disposition_policy"]
    assert policy == DISPOSITION_POLICY and any(p.startswith("Overall:") for p in policy)
    assert any(p.startswith("Audit log:") for p in policy) and any(
        p.startswith("Dataset section:") for p in policy
    )
    assert "<h3>Disposition policy</h3>" in render_html(r)


def test_missing_checkpoint_is_stated():
    r = full_report(provenance=make_chain(checkpoint=False))
    assert "No signed checkpoint" in r.sections["provenance"].summary
    assert r.sections["provenance"].key_metrics["checkpoint_supplied"] is False


def test_failed_tamper_selftests_are_system_findings():
    r = full_report(tamper_tests=make_tamper(undetected_kind="replay"))
    sys_f = [f for f in r.findings if f.capability == "system"]
    assert len(sys_f) == 1 and "'replay' was not detected" in sys_f[0].title
    assert sys_f[0].disposition == "review"
    assert r.sections["provenance"].key_metrics["tamper_selftests_passed"] == 2
    r2 = full_report(tamper_tests=make_tamper(undetected_kind="none"))  # control flagged -> false alarm
    assert any("untampered control" in f.title for f in r2.findings if f.capability == "system")


def test_tamper_tests_without_operational_log():
    r = build_report(_run(), None, None, None, make_tamper(), None, [], "")
    s = r.sections["provenance"]
    assert s.status == "computed" and s.disposition == "accept"
    assert "No operational inference log was supplied" in s.summary


def test_audit_log_accepts_dicts():
    entries = [e.model_dump() for e in make_log()]
    r = build_report(_run(), None, None, None, None, None, entries, "2" * 64)
    assert [e.sequence for e in r.audit_log] == [0, 1] and r.audit_log_head == "2" * 64


# ------------------------------------------------------------------------------------------------ schema


def test_schema_file_is_up_to_date(schema):
    assert DEFAULT_SCHEMA_PATH.read_text(encoding="utf-8") == schema_text()
    assert schema == report_json_schema()
    assert schema["$schema"].endswith("2020-12/schema")


def test_full_report_validates_against_schema(signed_report, schema):
    data = json.loads(signed_report.model_dump_json())
    jsonschema.Draft202012Validator(schema).validate(data)
    bad = dict(data, overall_disposition="maybe")
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.Draft202012Validator(schema).validate(bad)
    bad2 = dict(data, unexpected_field=1)
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.Draft202012Validator(schema).validate(bad2)


# ------------------------------------------------------------------------------------------------ signature


def test_signature_verifies_and_survives_json_roundtrip(signed_report, signer, tmp_path):
    assert verify_report_signature(signed_report, signer.public_key_pem)
    sig = signed_report.signature
    assert sig.key_id == signer.key_id and sig.alg == "Ed25519"
    body = report_signing_bytes(signed_report)
    assert sig.signed_digest == hashlib.sha256(body).hexdigest()
    p = tmp_path / "report.json"
    p.write_text(signed_report.model_dump_json(indent=2), encoding="utf-8")
    loaded = json.loads(p.read_text(encoding="utf-8"))
    assert verify_report_signature(loaded, signer.public_key_pem)
    assert verify_report_signature(AssuranceReport.model_validate(loaded), signer.public_key_pem.encode())


def _tamper_cases():
    def headline(d):
        d["headline"] = d["headline"] + " "

    def disposition(d):
        d["overall_disposition"] = "accept"

    def finding_severity(d):
        d["findings"][0]["severity"] = "info"

    def float_value(d):
        d["contributors"][0]["risk_score"] = d["contributors"][0]["risk_score"] + 0.001

    def drop_finding(d):
        d["findings"].pop()

    def coverage_status(d):
        d["coverage"][0]["status"] = "unsupported"

    def audit_log_head(d):
        d["audit_log_head"] = "3" * 64

    def nested_key_metric(d):
        d["sections"]["shift"]["key_metrics"]["batches"] = 1

    def add_field(d):
        d["reproducibility"]["note"] = "x"

    def signed_digest(d):
        d["signature"]["signed_digest"] = "0" * 64

    def sig_value(d):
        raw = bytearray(base64.b64decode(d["signature"]["value"]))
        raw[0] ^= 1
        d["signature"]["value"] = base64.b64encode(bytes(raw)).decode()

    def embedded_key(d):
        other = _Signer()
        d["signature"]["public_key_pem"] = other.public_key_pem

    def alg(d):
        d["signature"]["alg"] = "RSA"

    def key_id(d):
        d["signature"]["key_id"] = "f" * 16

    return [
        headline,
        disposition,
        finding_severity,
        float_value,
        drop_finding,
        coverage_status,
        audit_log_head,
        nested_key_metric,
        add_field,
        signed_digest,
        sig_value,
        embedded_key,
        alg,
        key_id,
    ]


@pytest.mark.parametrize("tamper", _tamper_cases(), ids=lambda f: f.__name__)
def test_signature_fails_after_tampering(signed_report, signer, tamper):
    d = json.loads(signed_report.model_dump_json())
    assert verify_report_signature(d, signer.public_key_pem)
    tamper(d)
    ok, reason = explain_report_signature(d, signer.public_key_pem)
    assert not ok, reason
    assert not verify_report_signature(d, signer.public_key_pem)


def test_signature_rejects_wrong_key_unsigned_and_garbage(signed_report, signer):
    assert not verify_report_signature(signed_report, _Signer().public_key_pem)
    unsigned = signed_report.model_copy(update={"signature": None})
    assert explain_report_signature(unsigned, signer.public_key_pem) == (
        False,
        "report is not signed (no signature block)",
    )
    assert not verify_report_signature({"signature": "nope"}, signer.public_key_pem)
    assert not verify_report_signature(json.loads(signed_report.model_dump_json()), "not a pem")
    d = json.loads(signed_report.model_dump_json())
    d["signature"]["value"] = "!!!"
    assert not verify_report_signature(d, signer.public_key_pem)


def test_signer_with_mismatched_public_key_is_rejected():
    s = _Signer()
    s.public_key_pem = _Signer().public_key_pem
    with pytest.raises(ValueError, match="self-check failed"):
        full_report(signer=s)


def test_non_finite_floats_are_signed_as_serialised(signer):
    audit = make_audit()
    audit.findings[1].measurements.append(
        Measurement(name="ratio", value=float("inf"), threshold=float("nan"))
    )
    r = full_report(signer, audit=audit)
    d = json.loads(r.model_dump_json())
    assert verify_report_signature(d, signer.public_key_pem)
    assert verify_report_signature(r, signer.public_key_pem)


def test_same_inputs_give_same_signed_bytes():
    assert report_signing_bytes(full_report()) == report_signing_bytes(full_report())


# ------------------------------------------------------------------------------------------------ HTML


HEADINGS = [
    "Executive summary",
    "Contributor risk",
    "Findings",
    "Dataset audit",
    "Model comparison",
    "Provenance verification",
    "Distribution shift",
    "Coverage matrix",
    "Unsupported conditions",
    "Limitations",
    "Access assumptions",
    "Reproducibility",
    "Audit log",
    "Signature",
]


def _external_refs(html: str) -> list[str]:
    return re.findall(r"""(?:src|href)\s*=\s*["']?\s*(?:https?:)?//""", html, flags=re.IGNORECASE)


def test_html_has_all_sections_and_content(signed_report):
    html = render_html(signed_report)
    assert html.startswith("<!doctype html>")
    for h in HEADINGS:
        assert f"<h2>{h}</h2>" in html, h
    assert "CVIA Assurance Report" in html and "report-unit01" in html
    assert 'class="badge big d-quarantine"' in html
    assert "Repeated trigger-like pattern" in html  # contributor component bar legend
    assert "Behavioural fingerprint" in html and "head.weight" in html
    assert "Tamper self-tests" in html and "alter_output" in html
    assert "Residual coherence" in html and "haze / reduced contrast" in html
    assert "openssl pkeyutl -verify" in html and signed_report.signature.signed_digest in html
    assert "-----BEGIN PUBLIC KEY-----" in html
    assert "@media print" in html and "page-break-before" in html
    assert "python -m cvia scenario run attack --seed 2026" in html
    # evidence without inline bytes falls back to the URI as text
    assert "[image not embedded] " + IMG_URI in html


def test_html_escapes_injected_markup(signer):
    audit = make_audit(title_override=XSS)
    audit.contributors[1].summary = '"><img src=x onerror=alert(2)>'
    shift = make_shift(title="<b>bold</b>")
    shift.batch_description = "</td><script>bad()</script>"
    r = full_report(signer, audit=audit, shifts=[shift])
    html = render_html(r)
    assert XSS not in html and "<script" not in html.lower()
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html
    assert "<img src=x" not in html and "<b>bold</b>" not in html


def test_html_has_no_external_resources(signed_report):
    html = render_html(signed_report, {IMG_URI: _png()})
    assert _external_refs(html) == []
    for bad in ("<script", "<link", "@import", "url(", "<iframe", "<object"):
        assert bad not in html.lower(), bad
    srcs = re.findall(r'src="([^"]*)"', html)
    assert srcs and all(s.startswith("data:image/") for s in srcs)
    hrefs = re.findall(r'href="([^"]*)"', html)
    assert hrefs and all(h.startswith("#") for h in hrefs)


def test_evidence_uris_lists_every_displayed_image(signed_report):
    from cvia.reporting import evidence_uris

    uris = evidence_uris(signed_report)
    assert len(uris) == len(set(uris))
    for u in (
        IMG_URI,
        PAT_URI,
        PATCH_URI,
        SHIFT_URI,
        "/api/battery/ref-03.png",
        "/api/artifacts/cmp-unit01/probe-ref-03.png",
    ):
        assert u in uris, u
    assert uris.index(IMG_URI) < uris.index(SHIFT_URI)  # display order: findings before the shift section
    # supplying bytes for exactly these URIs leaves no image un-embedded
    html = render_html(signed_report, {u: _png() for u in uris})
    assert "[image not embedded]" not in html


def test_html_inlines_supplied_images_only(signed_report):
    png = _png()
    jpeg_like = b"\xff\xd8\xff\xe0" + b"\x00" * 64
    html = render_html(
        signed_report,
        {
            IMG_URI: png,
            PAT_URI: _png((0, 0, 0), 8),
            SHIFT_URI: jpeg_like,
            PATCH_URI: b"<svg onload=alert(1)>",
        },
    )
    assert "data:image/png;base64," + base64.b64encode(png).decode() in html
    assert "data:image/jpeg;base64," in html
    assert "[image not embedded] " + PATCH_URI in html  # non-image bytes are never embedded
    assert "onload" not in html
    # annotation overlay boxes scaled to percentages of the 160 px image (bbox x=40 -> 25%)
    assert "left:25.00%;top:31.25%;width:18.75%;height:12.50%" in html


class _TagBalance(HTMLParser):
    VOID = frozenset({"meta", "img", "br", "hr", "link", "input", "col", "area", "base", "source", "wbr"})

    def __init__(self):
        super().__init__()
        self.stack: list[str] = []
        self.errors: list[tuple] = []

    def handle_starttag(self, tag, attrs):
        if tag not in self.VOID:
            self.stack.append(tag)

    def handle_endtag(self, tag):
        if tag in self.VOID:
            return
        if not self.stack or self.stack[-1] != tag:
            self.errors.append((tag, self.getpos(), self.stack[-3:]))
            return
        self.stack.pop()


@pytest.mark.parametrize("variant", ["full", "invalid_chain", "empty"])
def test_html_is_well_formed(variant):
    if variant == "empty":
        r = build_report(_run("custom", None), None, None, None, None, None, [], "")
    else:
        r = full_report(_Signer(), provenance=make_chain(valid=variant != "invalid_chain"))
    p = _TagBalance()
    p.feed(render_html(r, {IMG_URI: _png(), PAT_URI: _png((0, 0, 0), 8)}))
    p.close()
    assert p.errors == [] and p.stack == []


def test_html_renders_empty_and_unsigned_report():
    r = build_report(_run("custom", None), None, None, None, None, None, [], "")
    html = render_html(r)
    for h in HEADINGS:
        assert f"<h2>{h}</h2>" in html
    assert "This report is not signed" in html
    assert html.count('class="na"') >= 5
    assert _external_refs(html) == []


# ------------------------------------------------------------------------------------------------ export


def _bundle(signed_report, signer, envelopes=None, checkpoint=None):
    envs = envelopes if envelopes is not None else _signed_envelopes(signer)
    ckpt = (
        checkpoint
        if checkpoint is not None
        else {"payload": {"schema": "cvia.checkpoint/v1", "sequence": 2}, "signature": "x"}
    )
    html = render_html(signed_report)
    approved = {"d" * 64: {"model_id": "approved-v1", "name": "approved_detector", "version": "1.0"}}
    data = export_report_bundle(signed_report, html, envs, signer.public_key_pem, approved, ckpt)
    return data, envs


@pytest.fixture(scope="module")
def bundle(signed_report, signer) -> tuple[bytes, list[dict], str]:
    envs = _signed_envelopes(signer)
    data, _ = _bundle(signed_report, signer, envelopes=envs)
    return data, envs


def test_export_bundle_contents_and_signature(signed_report, signer, bundle):
    data, envs = bundle
    zf = zipfile.ZipFile(io.BytesIO(data))
    names = set(zf.namelist())
    required = {
        "report.json",
        "report.canonical.json",
        "report.sig",
        "report.html",
        "public_key.pem",
        "audit_log.jsonl",
        "inference_records.jsonl",
        "approved_models.json",
        "checkpoint.json",
        "assurance-report.schema.json",
        "VERIFY.md",
        "verify_report.py",
        "SHA256SUMS",
    }
    assert required <= names
    canon, sig = zf.read("report.canonical.json"), zf.read("report.sig")
    assert len(sig) == 64
    pub = Ed25519PublicKey.from_public_bytes(raw_public_key(zf.read("public_key.pem")))
    fp = hashlib.sha256(raw_public_key(zf.read("public_key.pem"))).hexdigest()
    assert (
        f"Key fingerprint (SHA-256 of the raw 32-byte Ed25519 public key): `{fp}`"
        in zf.read("VERIFY.md").decode()
    )
    assert fp[:16] == signed_report.signature.key_id
    pub.verify(sig, canon)  # raises on failure
    assert hashlib.sha256(canon).hexdigest() == signed_report.signature.signed_digest
    report = json.loads(zf.read("report.json"))
    assert verify_report_signature(report, zf.read("public_key.pem"))
    assert report_signing_bytes(report) == canon
    assert len(zf.read("inference_records.jsonl").decode().strip().splitlines()) == len(envs)
    assert [json.loads(x)["sequence"] for x in zf.read("audit_log.jsonl").decode().splitlines()] == [0, 1]
    assert json.loads(zf.read("assurance-report.schema.json")) == report_json_schema()
    verify_md = zf.read("VERIFY.md").decode()
    assert (
        "openssl pkeyutl -verify -pubin -inkey public_key.pem -rawin -in report.canonical.json -sigfile report.sig"
        in verify_md
    )
    assert "python verify_report.py report.json --pubkey public_key.pem" in verify_md
    # per-record OpenSSL files carry the exact signed payload bytes
    for env in envs:
        seq = env["payload"]["sequence"]
        payload = zf.read(f"records/{seq:06d}.payload.json")
        assert hashlib.sha256(payload).hexdigest() == env["record_hash"]
        pub.verify(zf.read(f"records/{seq:06d}.sig"), payload)
    for line in zf.read("SHA256SUMS").decode().splitlines():
        digest, name = line.split("  ", 1)
        assert hashlib.sha256(zf.read(name)).hexdigest() == digest
    # provenance's standalone record verifier is bundled exactly when that module exists
    has_rec = (ROOT / "cvia" / "provenance" / "standalone_verify.py").is_file()
    assert ("verify_records.py" in names) == has_rec
    # deterministic archive
    assert _bundle(signed_report, signer, envelopes=envs)[0] == data


def test_export_unsigned_report_without_checkpoint(signer):
    r = full_report()
    html = render_html(r)
    data = export_report_bundle(r, html, [], signer.public_key_pem, None, None)
    zf = zipfile.ZipFile(io.BytesIO(data))
    names = set(zf.namelist())
    assert "report.sig" not in names and "checkpoint.json" not in names
    assert "This report is unsigned" in zf.read("VERIFY.md").decode()
    assert zf.read("inference_records.jsonl") == b""


def _extract(data: bytes, dest: Path, members: tuple[str, ...] | None = None) -> Path:
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        zf.extractall(dest, members=members)
    return dest


@pytest.fixture(scope="module")
def bundle_dir(bundle, tmp_path_factory) -> Path:
    """The bundle extracted once (on-access malware scanning makes every fresh file open slow on some hosts)."""
    return _extract(bundle[0], tmp_path_factory.mktemp("bundle"))


_CORE = ("report.json", "report.canonical.json", "report.sig", "public_key.pem")


def _minimal_dir(bundle_data: bytes, dest: Path) -> Path:
    """Only the report files plus a SHA256SUMS covering them (keeps failure-path tests cheap)."""
    d = _extract(bundle_data, dest, members=_CORE)
    lines = [f"{hashlib.sha256((d / n).read_bytes()).hexdigest()}  {n}" for n in _CORE]
    (d / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return d


@pytest.mark.slow
def test_bundled_verifier_runs_as_standalone_program(bundle_dir):
    """The exported verify_report.py runs as a separate program with the bundle's default file layout."""
    d = bundle_dir
    run = subprocess.run(
        [sys.executable, str(d / "verify_report.py")],
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    assert run.returncode == 0, run.stdout + run.stderr
    assert "RESULT: REPORT SIGNATURE VALID" in run.stdout
    assert "SHA256SUMS:" in run.stdout and "FAIL" not in run.stdout


def test_bundled_verifier_entry_point(bundle, bundle_dir, tmp_path, capsys):
    assert sv.main([str(bundle_dir / "report.json")]) == 0
    out = capsys.readouterr().out
    assert "RESULT: REPORT SIGNATURE VALID" in out and "FAIL" not in out and "SHA256SUMS: " in out
    d = _minimal_dir(bundle[0], tmp_path / "min")
    other = tmp_path / "other.pem"
    other.write_text(_Signer().public_key_pem, encoding="ascii")
    assert sv.main([str(d / "report.json"), "--public-key", str(other)]) == 1
    assert "FAIL  public key embedded in the report is the trusted public key" in capsys.readouterr().out
    rep = json.loads((d / "report.json").read_text(encoding="utf-8"))
    rep["overall_disposition"] = "accept"
    (d / "report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    assert sv.main([str(d / "report.json")]) == 1
    out = capsys.readouterr().out
    assert "RESULT: VERIFICATION FAILED" in out
    assert "FAIL  canonical body SHA-256" in out and "FAIL  SHA256SUMS" in out
    assert sv.main([str(tmp_path / "missing.json")]) == 2


def test_standalone_verifier_pure_python_path(bundle, tmp_path):
    d = _minimal_dir(bundle[0], tmp_path / "b")
    ok, lines = sv.verify(d / "report.json", d / "public_key.pem", force_pure=True)
    assert ok, lines
    assert any("pure-python" in ln for ln in lines)


def test_pure_python_ed25519_matches_cryptography():
    k = Ed25519PrivateKey.generate()
    pub = k.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)
    for msg in (b"", b"abc", bytes(range(256)) * 3):
        sig = k.sign(msg)
        assert sv.ed25519_verify_pure(pub, sig, msg)
        assert not sv.ed25519_verify_pure(pub, sig, msg + b"x")
        bad = bytearray(sig)
        bad[40] ^= 0x10
        assert not sv.ed25519_verify_pure(pub, bytes(bad), msg)
    other = Ed25519PrivateKey.generate().public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)
    assert not sv.ed25519_verify_pure(other, k.sign(b"abc"), b"abc")
    # RFC 8032 section 7.1, test 1
    pk = bytes.fromhex("d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a")
    sig = bytes.fromhex(
        "e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e06522490155"
        "5fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe24655141438e7a100b"
    )
    assert sv.ed25519_verify_pure(pk, sig, b"")
    assert (
        sv.raw_public_key_from_pem(
            k.public_key().public_bytes(Encoding.PEM, PublicFormat.SubjectPublicKeyInfo).decode()
        )
        == pub
    )


def test_standalone_canonicalisation_matches_core(signed_report):
    d = json.loads(signed_report.model_dump_json())
    assert sv.canonical_bytes(d) == report_signing_bytes(d)
    d["x"] = [-0.0000001, 1e20, 2.5, -3, True, None]
    assert sv.canonical_bytes(d) == report_signing_bytes(d)


def test_integration_with_provenance_signing_key_and_record_verifier(tmp_path, capsys):
    """Real SigningKey + InferenceLog from cvia.provenance; the bundle's verify_records.py accepts the export."""
    import importlib.util

    import numpy as np

    keys = pytest.importorskip("cvia.provenance.keys")
    records = pytest.importorskip("cvia.provenance.records")
    from cvia.models.postprocess import InferenceConfig

    key = keys.SigningKey.generate()
    log = records.InferenceLog()
    model = {"model_id": "approved-v1", "name": "approved_detector", "sha256": "d" * 64, "format": "onnx"}
    for i in range(3):
        img = np.full((16, 16, 3), 40 * i, np.uint8)
        log.append(
            key,
            input=records.input_payload(img, f"battery:ref-{i:02d}"),
            model=model,
            config=records.config_payload(InferenceConfig()),
            output=records.output_payload([{"label": "vehicle", "score": 0.9, "bbox": [1.0, 2.0, 3.0, 4.0]}]),
        )
    ckpt = log.checkpoint(key)
    report = full_report(key)
    assert report.signature.key_id == key.key_id == keys.key_id_for_public_pem(key.public_key_pem)
    assert verify_report_signature(report, key.public_key_pem)
    approved = {"d" * 64: {"model_id": "approved-v1", "name": "approved_detector", "version": "1.0"}}
    data = export_report_bundle(
        report, render_html(report), log.envelopes(), key.public_key_pem, approved, ckpt
    )
    names = zipfile.ZipFile(io.BytesIO(data)).namelist()
    if "verify_records.py" not in names:
        pytest.skip("cvia/provenance/standalone_verify.py not available")
    d = _extract(
        data,
        tmp_path / "int",
        members=(
            "verify_records.py",
            "inference_records.jsonl",
            "public_key.pem",
            "approved_models.json",
            "checkpoint.json",
        ),
    )
    spec = importlib.util.spec_from_file_location("bundle_verify_records", d / "verify_records.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    args = [
        str(d / "inference_records.jsonl"),
        "--pubkey",
        str(d / "public_key.pem"),
        "--approved",
        str(d / "approved_models.json"),
        "--checkpoint",
        str(d / "checkpoint.json"),
    ]
    assert mod.main(args) == 0, capsys.readouterr().out
    capsys.readouterr()
    (d / "approved_models.json").write_text("{}", encoding="utf-8")  # nothing approved -> must fail
    assert mod.main(args) == 1


def _openssl_supports_rawin() -> bool:
    exe = shutil.which("openssl")
    if not exe:
        return False
    try:
        out = subprocess.run(
            [exe, "pkeyutl", "-help"], capture_output=True, text=True, timeout=20, check=False
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return "-rawin" in (out.stdout + out.stderr)


@pytest.mark.skipif(not _openssl_supports_rawin(), reason="OpenSSL 3.x with 'pkeyutl -rawin' not available")
def test_openssl_verifies_report_signature(bundle, tmp_path):
    d = _extract(bundle[0], tmp_path / "ossl", members=_CORE)
    cmd = [
        "openssl",
        "pkeyutl",
        "-verify",
        "-pubin",
        "-inkey",
        "public_key.pem",
        "-rawin",
        "-in",
        "report.canonical.json",
        "-sigfile",
        "report.sig",
    ]
    run = subprocess.run(cmd, cwd=d, capture_output=True, text=True, timeout=30, check=False)
    assert run.returncode == 0 and "Signature Verified Successfully" in run.stdout, run.stdout + run.stderr
    (d / "report.canonical.json").write_bytes(
        (d / "report.canonical.json").read_bytes().replace(b"quarantine", b"accept", 1)
    )
    run = subprocess.run(cmd, cwd=d, capture_output=True, text=True, timeout=30, check=False)
    assert run.returncode != 0


# ------------------------------------------------------------------------------------------------ coverage


def test_coverage_matrix_is_specific_and_honest():
    items = {c.attack_class: c for c in cov.COVERAGE}
    assert len(items) == len(cov.COVERAGE)  # no duplicate classes

    def status(fragment: str) -> str:
        hits = [c for k, c in items.items() if fragment.lower() in k.lower()]
        assert len(hits) == 1, (fragment, [h.attack_class for h in hits])
        return hits[0].status

    expected = {
        "trigger backdoor with label manipulation": "supported",
        "Clean-label patch trigger": "partial",
        "Blended, invisible": "unsupported",
        "Random label flipping": "partial",
        "Systematic mislabelling": "supported",
        "Near-duplicate flooding": "supported",
        "Exact duplicates with conflicting labels": "supported",
        "Out-of-distribution": "supported",
        "Feature-collision": "unsupported",
        "Colluding multi-source": "partial",
        "Model substitution": "supported",
        "Parameter tampering": "supported",
        "trigger is not present in the audited data": "partial",
        "Approved-but-backdoored": "unsupported",
        "Inference output tampering": "supported",
        "Model-digest swap": "supported",
        "configuration tampering": "supported",
        "replay": "supported",
        "deletion or reordering": "supported",
        "Tail truncation": "partial",
        "Signing-key compromise": "unsupported",
        "Environmental / sensor drift": "supported",
        "Universal additive perturbation": "partial",
        "Per-image adversarial": "unsupported",
        "Physical-world triggers": "unsupported",
    }
    for frag, st in expected.items():
        assert status(frag) == st, frag
    for c in cov.COVERAGE:
        assert len(c.notes) > 60, c.attack_class
        if c.status != "unsupported":
            assert c.detectors, c.attack_class
    assert "Mitigations" in items["Signing-key compromise"].notes
    assert "honest majority" in items["Colluding multi-source poisoning"].notes
    assert (
        "hash match proves identity"
        in items["Approved-but-backdoored model (the approved reference itself is compromised)"].notes.lower()
    )
    counts = cov.coverage_counts()
    assert sum(counts.values()) == len(cov.COVERAGE) and all(counts.values())
    assert set(cov.coverage_by_capability()) == {"dataset", "model", "provenance", "shift", "system"}
    text = " ".join(cov.LIMITATIONS + cov.UNSUPPORTED_CONDITIONS).lower()
    for phrase in (
        "synthetic",
        "signer",
        "calibrat",
        "512 mb",
        "not proof",
        "honest majority",
        "public-mode",
    ):
        assert phrase in text, phrase


def test_reporting_does_not_touch_ground_truth_or_generators():
    for p in (ROOT / "cvia" / "reporting").glob("*.py"):
        src = p.read_text(encoding="utf-8")
        assert "answer_key" not in src, p.name
        assert "cvia.scenarios" not in src and "from cvia import scenarios" not in src, p.name


# ------------------------------------------------------------------------------------------------ review additions
# Regression tests for defects found in review: log-level provenance failures, audit-log verification, chart
# semantics, bounded HTML, strict JSON verification, export consistency and detector-id consistency.


def _real_log(n: int = 3):
    """A real signed inference log (cvia.provenance) with ``n`` records and its signed checkpoint."""
    import numpy as np

    keys = pytest.importorskip("cvia.provenance.keys")
    records = pytest.importorskip("cvia.provenance.records")
    from cvia.models.postprocess import InferenceConfig

    key = keys.SigningKey.generate()
    log = records.InferenceLog()
    model = {"model_id": "approved-v1", "name": "approved_detector", "sha256": "d" * 64, "format": "onnx"}
    for i in range(n):
        log.append(
            key,
            input=records.input_payload(np.full((16, 16, 3), 30 * i, np.uint8), f"battery:ref-{i:02d}"),
            model=model,
            config=records.config_payload(InferenceConfig()),
            output=records.output_payload([{"label": "vehicle", "score": 0.9, "bbox": [1.0, 2.0, 3.0, 4.0]}]),
        )
    approved = {"d" * 64: {"model_id": "approved-v1", "name": "approved_detector", "version": "1.0"}}
    return key, log.envelopes(), log.checkpoint(key), approved


def test_log_truncated_to_nothing_is_not_reported_as_empty():
    verify = pytest.importorskip("cvia.provenance.verify")
    key, _envs, ckpt, approved = _real_log(3)
    res = verify.verify_records([], key.public_key_pem, approved, ckpt)
    assert not res.valid and res.n_records == 0
    r = build_report(_run(), None, None, res, None, None, [], "")
    s = r.sections["provenance"]
    assert s.status == "computed" and s.disposition == "quarantine"
    cp = [f for f in r.findings if f.detector == "provenance.checkpoint"]
    assert len(cp) == 1 and cp[0].severity == "high" and "tail truncation" in cp[0].reason
    assert cp[0].measurements[0].value == 3 and cp[0].measurements[1].value == 0
    assert "does not match its signed checkpoint" in r.headline
    # an empty log without a checkpoint is still simply not assessed
    empty = verify.verify_records([], key.public_key_pem, approved, None)
    assert (
        build_report(_run(), None, None, empty, None, None, [], "").sections["provenance"].status
        == "not_assessed"
    )


def test_tail_truncation_is_reported_alongside_record_failures():
    verify = pytest.importorskip("cvia.provenance.verify")
    key, envs, ckpt, _ = _real_log(4)
    res = verify.verify_records(
        envs[:3], key.public_key_pem, {}, ckpt
    )  # nothing approved + newest record dropped
    r = build_report(_run(), None, None, res, None, None, [], "")
    detectors = {f.detector for f in r.findings}
    assert {"provenance.model_approved", "provenance.checkpoint"} <= detectors
    s = r.sections["provenance"]
    assert s.disposition == "quarantine" and "Log-level failure: tail truncation" in s.summary
    assert "3 of 3 inference records failed verification" in r.headline
    assert "does not match its signed checkpoint" in r.headline
    # a checkpoint mismatch already reported by a record check is not reported twice
    assert sum(1 for f in r.findings if f.capability == "provenance") == 2


def test_real_tamper_suite_and_audit_log_in_report():
    tamper = pytest.importorskip("cvia.provenance.tamper")
    verify = pytest.importorskip("cvia.provenance.verify")
    audit_log = pytest.importorskip("cvia.provenance.audit_log")
    key, envs, ckpt, approved = _real_log(4)
    alog = audit_log.AuditLog(key=key)
    for ev in ("scenario.started", "provenance.chain.verified", "provenance.tamper.tested"):
        alog.append(ev, "run-unit01", {"n": 1, "ratio": 0.5})
    suite = tamper.run_tamper_suite(envs, key.public_key_pem, approved, checkpoint=ckpt)
    res = verify.verify_records(envs, key.public_key_pem, approved, ckpt)
    r = build_report(_run(), None, None, res, suite, None, alog.entries(), alog.head(), signer=key)
    s = r.sections["provenance"]
    assert s.status == "computed" and s.disposition == "accept", s.summary
    assert r.sections["provenance"].key_metrics["tamper_selftests_passed"] == len(suite)
    assert "unmodified control" in s.summary
    assert not [f for f in r.findings if f.capability in ("system", "provenance")]
    chk = r.reproducibility["audit_log_verification"]
    assert chk["status"] == "verified" and chk["entries"] == 3 and chk["key_id"] == key.key_id
    assert "Check at report time" in render_html(r) and verify_report_signature(r, key.public_key_pem)


def test_audit_log_verification_outcomes():
    audit_log = pytest.importorskip("cvia.provenance.audit_log")
    keys = pytest.importorskip("cvia.provenance.keys")
    key = keys.SigningKey.generate()
    alog = audit_log.AuditLog(key=key)
    for i in range(3):
        alog.append("dataset.audit.completed", f"audit-{i}", {"i": i})
    entries, head = alog.entries(), alog.head()

    def check(ents, hd, signer=key):
        r = build_report(_run(), None, None, None, None, None, ents, hd, signer=signer)
        return r.reproducibility["audit_log_verification"], [
            f for f in r.findings if f.detector == "system.audit_log"
        ]

    ok, found = check(entries, head)
    assert ok["status"] == "verified" and not found
    edited = [e.model_copy(update={"details": {"i": 99}}) if e.sequence == 1 else e for e in entries]
    bad, found = check(edited, head)
    assert bad["status"] == "failed" and "edited after signing" in bad["detail"]
    assert len(found) == 1 and found[0].disposition == "review" and found[0].capability == "system"
    stale, found = check(entries, entries[1].entry_hash)  # head does not match the newest embedded entry
    assert stale["status"] == "failed" and "not the stated head" in stale["detail"] and found
    gap, found = check([entries[0], entries[2]], head)
    assert gap["status"] == "failed" and "deleted, inserted or reordered" in gap["detail"] and found
    unsigned, found = check(entries, head, signer=None)
    assert unsigned["status"] == "linked" and "unsigned" in unsigned["detail"] and not found
    suffix, found = check(entries[1:], head)
    assert suffix["status"] == "linked" and "not at the genesis entry" in suffix["detail"] and not found
    other, found = check(entries, head, signer=_Signer())
    assert other["status"] == "linked" and "not the report signer" in other["detail"] and not found
    none_, found = check([], "")
    assert none_["status"] == "empty" and not found
    # the unit fixture's synthetic log is structurally linked but carries no real signatures
    r = full_report()
    assert r.reproducibility["audit_log_verification"]["status"] == "linked"


def test_repeated_selftest_kind_gives_distinct_findings():
    base = make_tamper()[0]  # alter_output
    twin = [base.model_copy(update={"detected": False, "detected_reasons": []}) for _ in range(2)]
    twin[1] = twin[1].model_copy(update={"title": "Altered output with recomputed digests"})
    r = build_report(_run(), None, None, None, twin, None, [], "")
    sys_f = [f for f in r.findings if f.detector == "system.tamper_selftest"]
    assert len(sys_f) == 2 and len({f.id for f in sys_f}) == 2
    assert "NOT detected (UNEXPECTED)" in "\n".join(r.key_points)


def test_duplicate_shift_batch_names_are_kept_apart():
    a = make_shift("batch-b")
    b = make_shift("batch-b", "no_material_shift").model_copy(update={"shift_id": "shift-batch-b-2"})
    r = build_report(_run(), None, None, None, None, [a, b], [], "")
    per_batch = r.sections["shift"].key_metrics["per_batch"]
    assert set(per_batch) == {"batch-b [shift-batch-b]", "batch-b [shift-batch-b-2]"}
    assert per_batch["batch-b [shift-batch-b-2]"]["verdict"] == "no_material_shift"
    assert len(r.reproducibility["result_digests"]["shift"]) == 2
    assert len(r.reproducibility["parameters"]["shift"]) == 2


def test_headline_attaches_a_pattern_only_to_its_dominant_contributor():
    audit = make_audit()
    one, two = audit.contributors
    swapped = [
        one.model_copy(update={"risk_score": 80.0, "band": "high", "disposition": "quarantine"}),
        two.model_copy(update={"risk_score": 10.0, "band": "low", "disposition": "accept"}),
    ]
    audit = audit.model_copy(update={"contributors": swapped})  # P1 is 100% C-TWO, but C-ONE is top risk
    r = build_report(_run(), audit, None, None, None, None, [], "")
    assert "contributor C-ONE risk 80/100" in r.headline
    assert "trigger-like pattern" not in r.headline
    r2 = full_report()  # the fixture's top contributor C-TWO does dominate P1
    assert "C-TWO risk 72/100 (high) with a repeated trigger-like pattern in 6 of its images" in r2.headline


def test_dataset_detector_error_prevents_acceptance():
    audit = make_audit()
    low = [
        c.model_copy(update={"risk_score": 3.0, "band": "low", "disposition": "accept"})
        for c in audit.contributors
    ]
    quiet = [audit.findings[1]]  # only the low-severity structural finding
    runs = audit.detectors + [
        DetectorRun(
            detector="dataset.repeated_pattern.mining",
            version="1.0",
            status="error",
            runtime_s=0.1,
            n_findings=0,
            notes="MemoryError: working set exceeded",
        )
    ]
    audit = audit.model_copy(
        update={"contributors": low, "findings": quiet, "pattern_clusters": [], "detectors": runs}
    )
    r = build_report(_run(), audit, None, None, None, None, [], "")
    s = r.sections["dataset"]
    assert s.disposition == "review" and "failed with an error" in s.summary
    assert "dataset audit incomplete" in r.headline
    assert "MemoryError" in "\n".join(r.key_points)


def test_identical_to_an_unapproved_reference_is_not_accepted():
    cmp = make_comparison()
    ref = cmp.reference.model_copy(update={"approved": False})
    cmp = cmp.model_copy(
        update={
            "reference": ref,
            "candidate": ref,
            "verdict": "identical",
            "findings": [],
            "trigger_probe": None,
        }
    )
    r = build_report(_run(), None, cmp, None, None, None, [], "")
    s = r.sections["model"]
    assert s.disposition == "review"
    assert "not registered as approved" in s.summary and s.key_metrics["reference_approved"] is False
    approved = cmp.model_copy(
        update={
            "reference": ref.model_copy(update={"approved": True}),
            "candidate": ref.model_copy(update={"approved": True}),
        }
    )
    assert (
        build_report(_run(), None, approved, None, None, None, [], "").sections["model"].disposition
        == "accept"
    )


def test_histogram_chart_compares_bins_not_counts_with_the_threshold():
    from cvia.reporting.html import _chart_view

    d = {
        "type": "hist",
        "labels": [0.0, 0.01, 0.02, 0.03],
        "values": [50, 30, 5, 1],
        "threshold": 0.015,
        "unit": "MMD2",
        "observed": 0.2,
        "bin_edges": [-0.005, 0.005, 0.015, 0.025, 0.035],
        "n_draws": 86,
    }
    v = _chart_view(d)
    assert [b["over"] for b in v["bars"]] == [False, False, True, True]
    assert v["threshold_pct"] is None  # no threshold mark on the count axis
    assert v["bars"][0]["pct"] == "100.00" and v["bars"][0]["label"] == "0"
    notes = " ".join(v["notes"])
    assert "0.015 MMD2" in notes and "Observed value: 0.2 MMD2 - beyond the threshold" in notes
    assert "86 draws" in notes
    no_edges = _chart_view({k: val for k, val in d.items() if k != "bin_edges"})
    assert [b["over"] for b in no_edges["bars"]] == [False, False, True, True]
    bar = _chart_view({"type": "bar", "labels": ["a", "b"], "values": [1.0, 3.0], "threshold": 2.0})
    assert [b["over"] for b in bar["bars"]] == [False, True] and bar["threshold_pct"] == "66.67"
    # rendered: the histogram note appears and no numeric label is printed with full float precision
    shift = make_shift()
    f = shift.findings[0].model_copy(
        update={
            "evidence": [
                Evidence(kind="chart", title="Null distribution", data={**d, "labels": [0.0123456789]})
            ]
        }
    )
    html = render_html(
        build_report(_run(), None, None, None, None, [shift.model_copy(update={"findings": [f]})], [], "")
    )
    assert "Histogram: bar length is the count per bin" in html and "0.0123456789" not in html


def test_inline_image_budget_counts_every_emission(monkeypatch):
    from cvia.reporting import html as html_mod

    png = _png()
    audit = make_audit()
    pf = audit.findings[0]
    img_ev = pf.evidence[0]
    many = pf.model_copy(update={"evidence": [img_ev, img_ev, img_ev]})  # the same image shown three times
    audit = audit.model_copy(update={"findings": [many, audit.findings[1]]})
    r = build_report(_run(), audit, None, None, None, None, [], "")
    monkeypatch.setattr(html_mod, "MAX_INLINE_IMAGE_BYTES", 10 * len(png))
    monkeypatch.setattr(html_mod, "MAX_INLINE_TOTAL_BYTES", 2 * len(png))
    html = render_html(r, {IMG_URI: png})
    embedded = re.findall(r'src="data:image/png;base64,([^"]+)"', html)
    assert len(embedded) == 2 and sum(len(base64.b64decode(x)) for x in embedded) <= 2 * len(png)
    assert html.count("[image not embedded] " + IMG_URI) == 1


def test_long_texts_and_evidence_lists_are_bounded_in_html():
    from cvia.reporting.html import MAX_EVIDENCE_PER_FINDING, MAX_TEXT_CHARS

    audit = make_audit()
    sf = audit.findings[1]
    long_text = Evidence(kind="text", title="Huge log", data={"text": "x" * (MAX_TEXT_CHARS + 5000)})
    extra = [
        Evidence(kind="metric", title=f"m{i}", data={"items": []})
        for i in range(MAX_EVIDENCE_PER_FINDING + 3)
    ]
    sf = sf.model_copy(update={"evidence": [long_text, *extra]})
    r = build_report(
        _run(), audit.model_copy(update={"findings": [audit.findings[0], sf]}), None, None, None, None, [], ""
    )
    html = render_html(r)
    assert "x" * (MAX_TEXT_CHARS + 1) not in html and "5000 further characters omitted" in html
    assert "4 further evidence items omitted here" in html
    assert len(r.findings[1].evidence) == MAX_EVIDENCE_PER_FINDING + 4  # report.json keeps everything


def test_evidence_uris_does_not_render_the_template(signed_report, monkeypatch):
    from cvia.reporting import html as html_mod

    expected = html_mod.evidence_uris(signed_report)

    def _no_render():
        raise AssertionError("evidence_uris must not render the template")

    monkeypatch.setattr(html_mod, "_template", _no_render)
    assert html_mod.evidence_uris(signed_report) == expected and IMG_URI in expected


def test_strict_json_rejects_duplicate_keys(signed_report, signer, bundle, tmp_path):
    text = signed_report.model_dump_json(indent=2)
    assert verify_report_signature(text, signer.public_key_pem)
    assert verify_report_signature(text.encode("utf-8"), signer.public_key_pem)
    # a duplicate key that a last-value-wins parser ignores but another reader may display
    forged = '{"overall_disposition": "accept",' + text[1:]
    assert verify_report_signature(
        json.loads(forged), signer.public_key_pem
    )  # the hazard with lenient parsing
    ok, why = explain_report_signature(forged, signer.public_key_pem)
    assert not ok and "duplicate key 'overall_disposition'" in why
    assert not verify_report_signature(
        text.replace('"key_points"', '"x": NaN, "key_points"', 1), signer.public_key_pem
    )
    d = _minimal_dir(bundle[0], tmp_path / "dup")
    (d / "report.json").write_text(forged, encoding="utf-8")
    ok, lines = sv.verify(d / "report.json", d / "public_key.pem")
    assert not ok and "strict JSON" in lines[0] and "duplicate key" in lines[0]


def test_sign_report_rejects_a_key_id_that_does_not_name_the_key():
    s = _Signer()
    s.key_id = "0" * 16
    with pytest.raises(ValueError, match="self-check failed: signer key_id"):
        full_report(signer=s)


def test_export_refuses_a_public_key_that_does_not_verify_the_report(signed_report):
    html = "<!doctype html><title>x</title>"
    with pytest.raises(ValueError, match="not the key that signed the report"):
        export_report_bundle(signed_report, html, [], _Signer().public_key_pem, None, None)
    with pytest.raises(ValueError):
        export_report_bundle(signed_report, html, [], "not a pem", None, None)
    changed = signed_report.model_copy(update={"headline": "ACCEPT: nothing to see."})
    with pytest.raises(ValueError, match="changed after signing"):
        export_report_bundle(changed, html, [], signed_report.signature.public_key_pem, None, None)


def test_export_jsonl_is_line_safe_for_unicode_and_models(signer):
    envs = _signed_envelopes(signer, 2)
    envs[0]["payload"]["input"]["source"] = "battery:ref line-separator"
    odd = {
        "payload": {"note": "unpaired \ud800 surrogate"},
        "record_hash": "x",
        "signature": "!",
        "alg": "Ed25519",
    }
    r = full_report()
    models = [make_comparison().reference]  # pydantic objects are written by their JSON form
    data = export_report_bundle(r, "<!doctype html>", [*envs, odd], signer.public_key_pem, models, None)
    zf = zipfile.ZipFile(io.BytesIO(data))
    lines = zf.read("inference_records.jsonl").split(b"\n")
    assert lines[-1] == b"" and len(lines) == 4
    parsed = [json.loads(x) for x in lines[:-1]]
    assert parsed[0]["payload"]["input"]["source"].endswith("line-separator") and parsed[2]["payload"]["note"]
    assert json.loads(zf.read("approved_models.json"))[0]["model_id"] == "approved-v1"
    assert (
        "records/000000.payload.json" in zf.namelist()
        and len([n for n in zf.namelist() if n.endswith(".sig")]) == 2
    )


def test_coverage_detector_ids_are_emitted_by_the_code():
    """Every detector id named in the coverage matrix is one the modules actually emit (or a documented check)."""
    import typing

    from cvia.core.schemas import VerificationCheck

    src_dirs = ("detectors", "shift", "models", "datasets")
    corpus = "\n".join(
        p.read_text(encoding="utf-8") for d in src_dirs for p in (ROOT / "cvia" / d).rglob("*.py")
    )
    builder_src = (ROOT / "cvia" / "reporting" / "builder.py").read_text(encoding="utf-8")
    checks = set(typing.get_args(VerificationCheck.model_fields["check"].annotation))
    for item in cov.COVERAGE:
        for det in item.detectors:
            if det.startswith("provenance."):
                assert det.split(".", 1)[1] in checks, det
            elif det.startswith("model."):
                assert f'"{det[len("model.") :]}"' in corpus, det  # compare.py emits f"model.{check_id}"
            elif det.startswith("system."):
                assert det == "system.report_signature" or f'"{det}"' in builder_src, det
            else:
                assert f'"{det}"' in corpus, det


@pytest.mark.slow
def test_end_to_end_with_real_analysis_modules(tmp_path, assets_dir):
    """Real dataset audit, model comparison, signed inference log, tamper suite and shift assessment."""
    from cvia.core.schemas import ReferenceSummary
    from cvia.datasets.loader import load_collection, load_image_folder
    from cvia.detectors.audit import ReferenceSet, load_candidate_trigger, run_dataset_audit
    from cvia.models.battery import load_battery
    from cvia.models.compare import compare_models
    from cvia.models.postprocess import InferenceConfig
    from cvia.models.registry import ModelRegistry
    from cvia.provenance.audit_log import AuditLog
    from cvia.provenance.keys import SigningKey
    from cvia.provenance.records import ProvenanceService
    from cvia.provenance.tamper import run_tamper_suite
    from cvia.provenance.verify import verify_records
    from cvia.shift import assess_shift

    key = SigningKey.generate()
    alog = AuditLog(key=key)
    ds = load_collection(assets_dir / "scenarios" / "demo-attack")
    ref_items, ref_meta = load_image_folder(assets_dir / "reference")
    audit_out = run_dataset_audit(ds, ReferenceSet("reference", ref_items, ref_meta), "audit-e2e")
    audit = audit_out.result
    alog.append("dataset.audit.completed", audit.audit_id, {"result_digest": audit.result_digest})
    reg, battery = ModelRegistry(), load_battery(assets_dir)
    trig = None
    if audit.candidate_triggers:
        from cvia.core.artifacts import get_artifact_store

        trig = (
            audit.candidate_triggers[0],
            load_candidate_trigger(get_artifact_store(), audit.candidate_triggers[0]),
        )
    cmp = compare_models(
        reg,
        "approved_detector_v1",
        "vendor_update_v1_1",
        "white_box",
        "cmp-e2e",
        candidate_trigger=trig,
        battery=battery,
    )
    alog.append("model.comparison.completed", cmp.comparison_id, {"verdict": cmp.verdict})
    svc = ProvenanceService(key=key, persist=False)
    for it in battery.items[:4]:
        svc.record_inference(
            reg.adapter("approved_detector_v1"),
            reg.get("approved_detector_v1"),
            it.image,
            f"battery:{it.id}",
            InferenceConfig(),
        )
    envs, approved, ckpt = svc.envelopes(), reg.approved_digests(), svc.checkpoint()
    prov = verify_records(envs, key.public_key_pem, approved, ckpt)
    suite = run_tamper_suite(envs, key.public_key_pem, approved, checkpoint=ckpt)
    items, meta = load_image_folder(assets_dir / "shift" / "batch-b")
    summ = ReferenceSummary(
        name="reference", n_images=ref_meta["n_images"], manifest_sha256=ref_meta["manifest_sha256"]
    )
    shift = assess_shift(
        ref_items,
        items,
        summ,
        ReferenceSummary(name="batch-b", n_images=meta["n_images"], manifest_sha256=meta["manifest_sha256"]),
        "shift-e2e",
    )
    alog.append("shift.assessed", shift.shift_id, {"verdict": shift.verdict})

    report = build_report(_run(), audit, cmp, prov, suite, [shift], alog.entries(), alog.head(), signer=key)
    assert all(s.status == "computed" for s in report.sections.values())
    assert report.overall_disposition == "quarantine"
    assert report.reproducibility["audit_log_verification"]["status"] == "verified"
    assert report.sections["provenance"].disposition == "accept"  # every self-test behaved as expected
    jsonschema.Draft202012Validator(json.loads(DEFAULT_SCHEMA_PATH.read_text(encoding="utf-8"))).validate(
        json.loads(report.model_dump_json())
    )
    html = render_html(report)
    p = _TagBalance()
    p.feed(html)
    p.close()
    assert p.errors == [] and p.stack == [] and _external_refs(html) == []
    assert "Histogram: bar length is the count per bin" in html
    data = export_report_bundle(report, html, envs, key.public_key_pem, approved, ckpt)
    d = _extract(data, tmp_path / "e2e")
    ok, lines = sv.verify(d / "report.json", d / "public_key.pem")
    assert ok, lines
