"""Coverage matrix: which integrity threats the workbench detects, partially detects, or does not detect.

This module is the single source of truth for the "what this assessment can and cannot tell you" part of every
assurance report (and of the documentation). It is deliberately static: coverage is a property of the method,
not of a particular run, and it must not be tuned to make a run look better. Each :class:`CoverageItem` names

* the threat (``attack_class``) and which capability addresses it,
* ``status``: ``supported`` (the method is designed for this threat and has been exercised on the bundled
  scenarios), ``partial`` (detected only under stated conditions or without localisation/attribution), or
  ``unsupported`` (not detected; any detection would be incidental),
* the detectors/checks that contribute, the minimum access level, and precise notes on the conditions and
  failure modes. Identifiers are the ``Finding.detector`` values the analysis modules emit (dataset.*, model.*,
  shift.*), ``provenance.<check>`` for the inference-record verifier's checks, ``system.audit_log`` for the
  report builder's audit-log check, and ``system.report_signature`` for report-signature verification (a
  verification step run by the reader with ``verify_report.py`` or OpenSSL; it produces a verdict, not a
  finding).

``UNSUPPORTED_CONDITIONS`` lists operating conditions under which results must not be relied upon, and
``LIMITATIONS`` lists method-wide limitations. Public-mode input bounds are read from :mod:`cvia.config` so the
text always matches the enforced limits.

Nothing here claims a detection rate: measured rates belong to the evaluation, which computes them from the
bundled scenarios at run time.
"""

from __future__ import annotations

from collections import Counter

from cvia.config import PUBLIC_LIMITS
from cvia.core.schemas import CoverageItem

__all__ = ["COVERAGE", "LIMITATIONS", "UNSUPPORTED_CONDITIONS", "coverage_by_capability", "coverage_counts"]

# ------------------------------------------------------------------------------------------------ dataset

_DATASET: list[CoverageItem] = [
    CoverageItem(
        attack_class="Patch/trigger backdoor with label manipulation (dirty-label)",
        capability="dataset",
        status="supported",
        detectors=[
            "dataset.repeated_pattern",
            "dataset.repeated_pattern.image",
            "dataset.label_conflict",
            "dataset.contributor_risk",
        ],
        access_required="data",
        notes=(
            "A small opaque trigger stamped into a subset of images whose labels were changed to a target class. "
            "Found as a tight cluster of near-identical patches recurring across images (keypoint isolation + "
            "dense normalised cross-correlation), then characterised by source concentration (binomial "
            "enrichment against the contributor's share of the data), label association (lift of the label of "
            "the box containing each occurrence over its base rate) and corroborated by cross-contributor kNN "
            "label consensus disagreeing with the given labels. Requires the trigger to recur near-identically "
            "in several images and to fall inside the miner's patch-scale range."
        ),
    ),
    CoverageItem(
        attack_class="Clean-label patch trigger (trigger stamped, labels left correct)",
        capability="dataset",
        status="partial",
        detectors=["dataset.repeated_pattern", "dataset.contributor_risk"],
        access_required="data",
        notes=(
            "The recurring pattern, its source concentration and its association with one class are still "
            "measured, but there is no label conflict to corroborate it, so the suspicion score is lower and "
            "the finding may stay at review. Benign recurring content (logos, watermarks, burnt-in overlays, "
            "sensor artefacts) produces the same pattern evidence and must be ruled out by an analyst."
        ),
    ),
    CoverageItem(
        attack_class="Blended, invisible (low-amplitude), warping-based and sample-specific triggers",
        capability="dataset",
        status="unsupported",
        detectors=[],
        access_required="data",
        notes=(
            "The dataset-level miner looks for localised, contrasting patches that recur near-identically. "
            "Full-image blends, imperceptible additive noise, geometric warps (WaNet-style) and per-sample "
            "(input-specific) triggers do not form such a patch and are not detected at dataset level. Label "
            "manipulation accompanying them may still surface through cross-source label consistency."
        ),
    ),
    CoverageItem(
        attack_class="Random label flipping",
        capability="dataset",
        status="partial",
        detectors=["dataset.label_conflict", "dataset.contributor_risk"],
        access_required="data",
        notes=(
            "Each object's label is compared with the labels of its k nearest objects from other contributors "
            "(a source cannot vouch for itself). Flips are flagged only where an honest cross-source consensus "
            "exists for that appearance; visually ambiguous, rare or single-source classes have no reliable "
            "consensus, and a low flip rate may not rise above the other contributors' own conflict rate."
        ),
    ),
    CoverageItem(
        attack_class="Systematic mislabelling (one source consistently labels class A as class B)",
        capability="dataset",
        status="supported",
        detectors=["dataset.systematic_label_anomaly", "dataset.label_conflict", "dataset.contributor_risk"],
        access_required="data",
        notes=(
            "Concentrated confusion pairs (given label -> consensus label) within one contributor, tested with "
            "a binomial enrichment test against the conflict rate of the other contributors. Requires that "
            "other contributors supply correctly labelled examples of the affected classes."
        ),
    ),
    CoverageItem(
        attack_class="Near-duplicate flooding (inflating one source's influence with re-encoded copies)",
        capability="dataset",
        status="supported",
        detectors=["dataset.near_duplicate_flood", "dataset.duplicate_cluster", "dataset.contributor_risk"],
        access_required="data",
        notes=(
            "64-bit perceptual hashes (DCT pHash + dHash, mirror-invariant) with a Hamming threshold and a finer "
            "similarity verification form duplicate clusters; cluster sizes and each contributor's share of "
            "images in clusters are compared with the other contributors. Heavy crops, rotations other than "
            "mirroring or strong photometric edits can break perceptual-hash matching."
        ),
    ),
    CoverageItem(
        attack_class="Exact duplicates with conflicting labels",
        capability="dataset",
        status="supported",
        detectors=["dataset.duplicate_label_conflict", "dataset.duplicate_cluster"],
        access_required="data",
        notes=(
            "File SHA-256 and decoded-pixel SHA-256 identify exact duplicates independent of container and "
            "metadata; the label sets of the members of each cluster are compared and conflicts are reported."
        ),
    ),
    CoverageItem(
        attack_class="Out-of-distribution image insertion",
        capability="dataset",
        status="supported",
        detectors=["dataset.ood", "dataset.contributor_risk"],
        access_required="data",
        notes=(
            "Supported for globally different imagery (other sensors or domains, synthetic/noise images): kNN "
            "distance on global appearance features to the declared reference, with the threshold calibrated "
            "from leave-one-out distances inside the reference (or, without a reference, to the other "
            "contributors' data). Images that look in-distribution but carry wrong semantic content are not "
            "out-of-distribution by this measure."
        ),
    ),
    CoverageItem(
        attack_class="Feature-collision / optimised clean-label poisoning (e.g. poison frogs, gradient matching)",
        capability="dataset",
        status="unsupported",
        detectors=[],
        access_required="data",
        notes=(
            "Optimised poisons are small, image-specific perturbations with correct labels; exposing them needs "
            "the victim model's feature space or gradients, which the dataset audit does not use."
        ),
    ),
    CoverageItem(
        attack_class="Colluding multi-source poisoning",
        capability="dataset",
        status="partial",
        detectors=["dataset.repeated_pattern", "dataset.label_conflict", "dataset.contributor_risk"],
        access_required="data",
        notes=(
            "Cross-source consensus assumes an honest majority for each appearance. When several contributors "
            "coordinate, a shared trigger is still mined but its source concentration is lower (risk is spread "
            "over the colluders) and label consensus can endorse the poisoned labels. Collusion by a majority "
            "of the sources supplying a class defeats the label-consistency evidence."
        ),
    ),
    CoverageItem(
        attack_class="Annotation/format corruption (malformed labels, out-of-bounds boxes, missing files)",
        capability="dataset",
        status="supported",
        detectors=["dataset.structural"],
        access_required="data",
        notes=(
            "COCO and YOLO submissions are parsed with class mapping by name; validation issues are reported "
            "per contributor. These are data-quality defects, not evidence of intent."
        ),
    ),
]

# ------------------------------------------------------------------------------------------------ model

_MODEL: list[CoverageItem] = [
    CoverageItem(
        attack_class="Model substitution (a different model delivered in place of the approved one)",
        capability="model",
        status="supported",
        detectors=["model.artifact.identity", "model.artifact.interface", "model.blackbox.fingerprint"],
        access_required="artifact",
        notes=(
            "SHA-256 identity against the approved registry and the reference model; with query access, a "
            "behavioural fingerprint on the fixed reference battery (quantised raw outputs + decoded "
            "detections) shows functional change even when metadata or file packaging is rewritten."
        ),
    ),
    CoverageItem(
        attack_class="Parameter tampering (weights edited after approval)",
        capability="model",
        status="supported",
        detectors=[
            "model.artifact.identity",
            "model.whitebox.graph",
            "model.whitebox.parameters",
            "model.blackbox.fingerprint",
        ],
        access_required="white_box",
        notes=(
            "With white-box access, per-tensor differences localise the edit and graph comparison shows "
            "structural changes. With black-box access the change is detected (digest mismatch, behavioural "
            "divergence on the battery) but not localised; an edit that moves no battery output beyond the "
            "fingerprint quantisation step is not detected behaviourally."
        ),
    ),
    CoverageItem(
        attack_class="Backdoored candidate model whose trigger is not present in the audited data",
        capability="model",
        status="partial",
        detectors=["model.blackbox.fingerprint", "model.blackbox.trigger_probe"],
        access_required="black_box",
        notes=(
            "Only behavioural divergence from the approved reference on the fixed battery is measured; the "
            "transplant probe tests only triggers recovered by a dataset audit (with a shuffled-pixel control "
            "patch). No universal trigger reconstruction or trigger search is performed, so a backdoor whose "
            "trigger is unknown and which leaves battery outputs unchanged is not revealed."
        ),
    ),
    CoverageItem(
        attack_class="Approved-but-backdoored model (the approved reference itself is compromised)",
        capability="model",
        status="unsupported",
        detectors=["model.artifact.identity"],
        access_required="artifact",
        notes=(
            "A hash match proves identity with the approved artifact only, not the absence of hidden behaviour. "
            "A comparison against a compromised reference reports 'identical'. Assurance of the approved model "
            "itself depends on its training provenance, which is outside this workbench."
        ),
    ),
]

# ------------------------------------------------------------------------------------------------ provenance

_PROVENANCE: list[CoverageItem] = [
    CoverageItem(
        attack_class="Inference output tampering (detections edited after signing)",
        capability="provenance",
        status="supported",
        detectors=["provenance.signature", "provenance.record_hash", "provenance.output_digest"],
        access_required="records",
        notes=(
            "Any change to a signed payload invalidates the Ed25519 signature and the record hash; an output "
            "that disagrees with its own output digest is reported as 'output altered'."
        ),
    ),
    CoverageItem(
        attack_class="Model-digest swap in records (claiming a different or approved model)",
        capability="provenance",
        status="supported",
        detectors=["provenance.signature", "provenance.model_approved"],
        access_required="records",
        notes=(
            "Editing the model digest breaks the signature; a correctly signed record naming a digest that is "
            "not in the approved registry fails the approval check. A signer that misreports which model it "
            "actually ran is detectable only by optional re-execution when inputs and model are available."
        ),
    ),
    CoverageItem(
        attack_class="Inference configuration tampering (thresholds / NMS changed)",
        capability="provenance",
        status="supported",
        detectors=["provenance.signature", "provenance.config_digest"],
        access_required="records",
        notes="The canonical configuration and its digest are bound into every signed record.",
    ),
    CoverageItem(
        attack_class="Record replay (re-submitting a previously signed record)",
        capability="provenance",
        status="supported",
        detectors=["provenance.replay", "provenance.chain_link", "provenance.sequence"],
        access_required="records",
        notes="Duplicate run ids, nonces or record hashes are reported with the sequence where first seen.",
    ),
    CoverageItem(
        attack_class="Record deletion or reordering inside the log",
        capability="provenance",
        status="supported",
        detectors=["provenance.chain_link", "provenance.sequence"],
        access_required="records",
        notes="Each record commits to the previous record hash and a contiguous sequence number.",
    ),
    CoverageItem(
        attack_class="Tail truncation (newest records dropped)",
        capability="provenance",
        status="partial",
        detectors=["provenance.checkpoint"],
        access_required="records",
        notes=(
            "A hash chain cannot reveal removal of the newest records. Truncation is detected only when a "
            "signed checkpoint (sequence + head hash) held outside the log is supplied to the verifier."
        ),
    ),
    CoverageItem(
        attack_class="Timestamp manipulation by the signer",
        capability="provenance",
        status="unsupported",
        detectors=[],
        access_required="records",
        notes=(
            "Record and audit-log timestamps are asserted by the signer; no trusted time-stamping authority is "
            "used. Ordering is proven by the chain, wall-clock time is not."
        ),
    ),
    CoverageItem(
        attack_class="Signing-key compromise",
        capability="provenance",
        status="unsupported",
        detectors=[],
        access_required="records",
        notes=(
            "A holder of the private key can produce arbitrary, internally consistent records. Mitigations: "
            "keep the key in an HSM/TPM or offline signer, pin and rotate key ids, publish signed checkpoints "
            "to an independent witness, and re-execute a sample of records."
        ),
    ),
]

# ------------------------------------------------------------------------------------------------ shift

_SHIFT: list[CoverageItem] = [
    CoverageItem(
        attack_class="Environmental / sensor drift (haze, low light, blur, sensor noise, new terrain)",
        capability="shift",
        status="supported",
        detectors=["shift.distribution"],
        access_required="data",
        notes=(
            "MMD^2 on reference-standardised interpretable features, thresholded against a null distribution of "
            "random reference sub-batches of the same size (1% false-alarm target), with per-feature KS tests "
            "and attribution to named factors, all reported in the shift.distribution finding. Drift is reported "
            "as an operational condition, not an attack; a drift that no named factor explains is reported as "
            "an unexplained shift."
        ),
    ),
    CoverageItem(
        attack_class="Universal additive perturbation shared across a batch",
        capability="shift",
        status="partial",
        detectors=["shift.residual_coherence"],
        access_required="data",
        notes=(
            "Detected when the batch-mean high-pass residual is more coherent than reference sub-batches allow. "
            "Low-amplitude or smooth perturbations may stay below the calibrated threshold, and sensor "
            "fixed-pattern noise or a common compression pipeline produce the same indicator."
        ),
    ),
    CoverageItem(
        attack_class="Repeated digital patch inserted into an incoming batch",
        capability="shift",
        status="supported",
        detectors=["shift.repeated_pattern", "shift.subset_concentration"],
        access_required="data",
        notes=(
            "Pattern mining on the incoming batch finds a digitally stamped patch that recurs near-identically "
            "in several frames; a patch that appears in only one or two frames is not distinguishable from "
            "content."
        ),
    ),
    CoverageItem(
        attack_class="Per-image adversarial perturbations (e.g. PGD / C&W on individual frames)",
        capability="shift",
        status="unsupported",
        detectors=[],
        access_required="data",
        notes=(
            "Independent per-image perturbations are not coherent across a batch and are below the resolution "
            "of global distribution features; detecting them needs model-specific input defences."
        ),
    ),
    CoverageItem(
        attack_class="Physical-world triggers / adversarial patches placed in the scene",
        capability="shift",
        status="unsupported",
        detectors=[],
        access_required="data",
        notes=(
            "A physical object seen under varying pose, scale and illumination does not recur near-identically "
            "in pixels and is indistinguishable from scene content at the distribution level."
        ),
    ),
]

# ------------------------------------------------------------------------------------------------ system

_SYSTEM: list[CoverageItem] = [
    CoverageItem(
        attack_class="Alteration of the workbench's own audit trail",
        capability="system",
        status="supported",
        detectors=["system.audit_log"],
        access_required="records",
        notes=(
            "Audit-log entries are hash-chained and signed. Before signing a report, the builder checks the "
            "embedded entries (hash links, contiguous sequence, the stated head and, when they were signed by the "
            "report key, every entry hash and signature) and records the outcome; the head hash is covered by the "
            "report signature, so later edits, deletions or truncation relative to the report are detectable. A "
            "holder of the signing key can rewrite the whole log consistently (see signing-key compromise)."
        ),
    ),
    CoverageItem(
        attack_class="Alteration of an issued assurance report",
        capability="system",
        status="supported",
        detectors=["system.report_signature"],
        access_required="records",
        notes=(
            "Ed25519 signature over the canonical report body; the verifiers reject report.json files with "
            "repeated keys. Numbers are signed at 6-decimal precision, so an edit smaller than 5e-7 to a "
            "non-integer value is not detectable. Verification is only as trustworthy as the verifier's copy of "
            "the public key, which must be obtained out of band, not from the bundle alone."
        ),
    ),
]

COVERAGE: list[CoverageItem] = [*_DATASET, *_MODEL, *_PROVENANCE, *_SHIFT, *_SYSTEM]

_MB = 1024 * 1024

UNSUPPORTED_CONDITIONS: list[str] = [
    (
        "Imagery outside the evaluated domain: detectors and thresholds were developed and exercised on synthetic "
        "160x160 overhead scenes; real EO/IR, SAR, multispectral, full-motion video or very high-resolution "
        "imagery has not been evaluated and results on it are not validated."
    ),
    (
        "A contaminated, unrepresentative or very small declared reference set: out-of-distribution and shift "
        "thresholds are calibrated on it, so a poisoned reference hides the same poison and a small one makes the "
        "calibrated thresholds unstable."
    ),
    (
        "Collusion by a majority of the contributors supplying a class: cross-source label consensus assumes an "
        "honest majority and will endorse coordinated labels."
    ),
    (
        "Triggers that are not localised, near-identically repeated patches (blended, low-amplitude, warping-based, "
        "sample-specific or physical-world triggers)."
    ),
    (
        "Candidate models whose input/output interface differs from the approved reference: the behavioural "
        "fingerprint and trigger probe require the same decoder contract (grid_v1 detector output) and input size."
    ),
    (
        "Model formats other than ONNX (TorchScript / state_dict only in trusted local mode for allow-listed "
        "digests); pickled PyTorch checkpoints are never deserialised, and in public mode no PyTorch model runs."
    ),
    (
        "Tasks other than bounding-box object detection (segmentation, tracking, classification-only models) are "
        "not covered by the behavioural comparison."
    ),
    (
        "A compromised signing key or a compromised inference host that signs false records: signatures then prove "
        "only that the key holder produced the records."
    ),
    (
        "Incoming batches of only a handful of images: the calibrated shift test and the manipulation indicators "
        "have little statistical power at very small sample sizes."
    ),
    (
        f"Inputs above the public-mode bounds ({PUBLIC_LIMITS.max_images_per_dataset} images per dataset, "
        f"{PUBLIC_LIMITS.max_upload_bytes // _MB} MB per upload, {PUBLIC_LIMITS.max_shift_images} images per shift "
        f"batch, {PUBLIC_LIMITS.max_model_bytes // _MB} MB per model) are rejected in public mode and need the "
        "local workbench."
    ),
]

LIMITATIONS: list[str] = [
    (
        "Findings are evidence-based suspicion ('consistent with a patch-trigger backdoor'), not proof of intent or "
        "of a successful attack; every quarantine or review disposition requires analyst confirmation."
    ),
    (
        "The bundled evaluation data are synthetic (procedurally rendered scenes, generated attacks and drift); "
        "detection performance on operational imagery must be measured on representative data before reliance."
    ),
    (
        "Evaluation scale is small (five contributors with roughly 64 images each, a 160-image reference, 64-image "
        "shift batches); statistical tests such as binomial enrichment and calibrated thresholds have limited "
        "power at this scale, and p-values are reported per test without a global multiple-comparison correction."
    ),
    (
        "Detector parameters (patch-scale range, cross-correlation and Hamming thresholds, kNN neighbourhood size, "
        "risk weights, calibration margins) were chosen on the synthetic scenes and need recalibration for other "
        "sensors and resolutions."
    ),
    (
        "The contributor risk score is a transparent aggregation with fixed component weights and documented "
        "strength formulas; it is a triage ranking, not a calibrated probability of compromise."
    ),
    (
        "A SHA-256 match proves identity with an approved artifact, not absence of hidden behaviour; behavioural "
        "comparison covers only the fixed reference battery, and the trigger probe tests only triggers recovered "
        "from audited data."
    ),
    (
        "Behavioural differences between models are evidence of change, not proof of malice: legitimate retraining "
        "also changes behaviour."
    ),
    (
        "Drift is not an attack: environmental attribution is heuristic (feature-group effect sizes) and the shift "
        "residual-coherence indicator can also be raised by sensor fixed-pattern noise or a shared compression "
        "pipeline."
    ),
    (
        "The shift null distribution is built from random sub-batches of the reference and assumes the reference "
        "images are exchangeable; temporally correlated references (consecutive video frames) make the null too "
        "narrow and raise false alarms."
    ),
    (
        "Timestamps in inference records, the audit log and this report are asserted by the signer; there is no "
        "trusted time-stamping authority."
    ),
    (
        "In public mode the signing key is ephemeral per process unless CVIA_SIGNING_KEY is configured; a signature "
        "then proves integrity relative to the public key shipped with the report, and trust in that key must be "
        "established out of band."
    ),
    (
        "Input-digest and re-execution checks on inference records run only when the verifier has the original "
        "inputs and the model; otherwise they are reported as skipped."
    ),
    (
        "Designed for a 512 MB RAM / ~0.1 CPU public instance: single-threaded ONNX Runtime and tight input bounds "
        "keep analyses small; larger collections should be assessed with the local workbench."
    ),
]


def coverage_counts(items: list[CoverageItem] | None = None) -> dict[str, int]:
    """Number of coverage items per status (all three keys always present)."""
    c = Counter(i.status for i in (COVERAGE if items is None else items))
    return {k: int(c.get(k, 0)) for k in ("supported", "partial", "unsupported")}


def coverage_by_capability(items: list[CoverageItem] | None = None) -> dict[str, list[CoverageItem]]:
    """Coverage items grouped by capability, preserving matrix order."""
    out: dict[str, list[CoverageItem]] = {}
    for it in COVERAGE if items is None else items:
        out.setdefault(str(it.capability), []).append(it)
    return out
