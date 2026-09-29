"""Dataset integrity audit: orchestrates the dataset detectors and assembles a :class:`DatasetAuditResult`.

Pipeline (each step is recorded as a :class:`DetectorRun` with runtime, parameters and finding count):

1. **decode** — every contributed image is decoded once with the configured size limits
   (:func:`cvia.detectors.common.build_corpus`); a working resolution is chosen so the whole decoded corpus
   fits ``memory_budget_mb`` (images are downscaled only when needed; evidence is always reported in original
   pixel coordinates).
2. **structural** — loader validation issues and decode failures.
3. **duplicates** — exact / near duplicates, conflicting labels, flooding; exports duplicate-group ids.
4. **label_consistency** — cross-contributor kNN label consensus and systematic label anomalies.
5. **ood** — out-of-distribution screening against the declared reference (or pooled other contributors).
6. **repeated_pattern** — trigger-like pattern mining and suspicion scoring; candidate triggers.
7. **contributor_risk** — noisy-OR aggregation with log-share attribution; ``risk_impact`` on findings. Risk is
   relative to the other contributors, so with a single contributor this step is recorded as
   ``not_assessed`` (the contributor's disposition then follows its most severe finding).

If ``min_working_side`` forces the decoded corpus above ``memory_budget_mb`` (very large collections), the
decode run says so (``budget_exceeded``); such collections should be audited in partitions.

Determinism: all detectors are deterministic given the inputs and parameters. ``result_digest`` is
``digest_json`` over the result with the audit id, timestamps, runtimes and every URI removed (URIs embed the
audit id), so re-running the same audit yields the same digest.

A detector that fails is recorded with ``status="error"`` and its reason; the audit continues and the
affected risk component is marked *not assessed* instead of silently contributing zero.
"""

from __future__ import annotations

import logging
import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from cvia.config import get_settings
from cvia.core.artifacts import ArtifactStore, get_artifact_store
from cvia.core.canonical import digest_json
from cvia.core.dataset_model import Dataset
from cvia.core.findings import utc_now_iso
from cvia.core.hashing import sha256_pixels
from cvia.core.imageio import load_rgb
from cvia.core.schemas import (
    SEVERITY_ORDER,
    AnnotationView,
    CandidateTrigger,
    DatasetAuditResult,
    DatasetSummary,
    DetectorRun,
    Finding,
    ImageView,
    ReferenceSummary,
    SubmissionView,
)
from cvia.core.uris import image_key
from cvia.detectors.common import DETECTOR_VERSION, Corpus, DetectorOutput, build_corpus
from cvia.detectors.contributor_risk import SINGLE_SOURCE_REASON, RiskParams, assess_contributors
from cvia.detectors.duplicates import DuplicateAnalysis, DuplicateParams, run_duplicates
from cvia.detectors.label_consistency import LabelAnalysis, LabelParams, run_label_consistency
from cvia.detectors.ood import OODAnalysis, OODParams, run_ood
from cvia.detectors.patterns import PatternAnalysis, PatternParams, run_patterns
from cvia.detectors.structural import StructuralAnalysis, StructuralParams, run_structural

log = logging.getLogger(__name__)

ProgressCallback = Callable[[str, float], None]

# stage -> (start, end) of the overall progress fraction
_STAGES: dict[str, tuple[float, float]] = {
    "decode": (0.0, 0.25), "structural": (0.25, 0.27), "duplicates": (0.27, 0.37),
    "label_consistency": (0.37, 0.52), "ood": (0.52, 0.64), "repeated_pattern": (0.64, 0.94),
    "contributor_risk": (0.94, 0.98), "assemble": (0.98, 1.0),
}

_FLAG_BY_DETECTOR = {
    "dataset.repeated_pattern": "repeated_pattern",
    "dataset.repeated_pattern.image": "repeated_pattern",
    "dataset.label_conflict": "label_conflict",
    "dataset.systematic_label_anomaly": "systematic_label_anomaly",
    "dataset.duplicate_label_conflict": "duplicate_label_conflict",
    "dataset.near_duplicate_flood": "near_duplicate_flood",
    "dataset.ood": "ood",
    "dataset.structural": "structural",
}


@dataclass
class ReferenceSet:
    """Declared clean reference images (from ``cvia.datasets.load_image_folder``)."""

    name: str
    items: list[tuple[str, Path]]
    meta: dict  # includes "manifest_sha256", "n_images"


@dataclass
class AuditParams:
    """Every threshold of the dataset audit (nested per detector; see each detector's module docstring)."""

    working_max_side: int = 512  # analysis resolution cap (px, longest side)
    min_working_side: int = 96  # never downscale below this longest side
    memory_budget_mb: int = 96  # decoded-corpus budget; the working side shrinks to respect it
    duplicates: DuplicateParams = field(default_factory=DuplicateParams)
    labels: LabelParams = field(default_factory=LabelParams)
    ood: OODParams = field(default_factory=OODParams)
    patterns: PatternParams = field(default_factory=PatternParams)
    structural: StructuralParams = field(default_factory=StructuralParams)
    risk: RiskParams = field(default_factory=RiskParams)

    def as_dict(self) -> dict[str, Any]:
        return {"working_max_side": self.working_max_side, "min_working_side": self.min_working_side,
                "memory_budget_mb": self.memory_budget_mb, "duplicates": self.duplicates.as_dict(),
                "labels": self.labels.as_dict(), "ood": self.ood.as_dict(), "patterns": self.patterns.as_dict(),
                "structural": self.structural.as_dict(), "risk": self.risk.as_dict()}


@dataclass
class AuditOutput:
    result: DatasetAuditResult
    image_paths: dict[str, Path]  # image_key(image_id) -> path (the API serves images from this)


def _namespace(audit_id: str) -> str:
    ns = re.sub(r"[^A-Za-z0-9._-]", "-", audit_id).strip(".-_")[:120]
    return ns if ns and ns[0].isalnum() else f"audit-{ns}"[:120]


class _Progress:
    def __init__(self, cb: ProgressCallback | None):
        self.cb = cb

    def __call__(self, stage: str, frac: float) -> None:
        if self.cb is None:
            return
        top = stage.split(".")[0]
        a, b = _STAGES.get(top, (0.0, 1.0))
        try:
            self.cb(stage, float(a + (b - a) * min(max(frac, 0.0), 1.0)))
        except Exception:  # a UI callback must never break an audit
            log.debug("progress callback failed", exc_info=True)


def _scrub(obj: Any) -> Any:
    """Drop volatile fields (ids / timestamps / runtimes / URIs) before digesting."""
    volatile = {"audit_id", "created_at", "runtime_s", "source_audit_id"}
    if isinstance(obj, dict):
        return {k: _scrub(v) for k, v in obj.items()
                if k not in volatile and k != "uri" and not k.endswith("_uri")}
    if isinstance(obj, list):
        return [_scrub(v) for v in obj]
    return obj


def result_digest(result: DatasetAuditResult) -> str:
    body = result.model_dump(mode="json")
    body.pop("result_digest", None)
    return digest_json(_scrub(body))


def _run(name: str, fn: Callable[[], Any], runs: list[DetectorRun], params: dict) -> Any:
    t = time.perf_counter()
    try:
        res = fn()
    except Exception as e:  # recorded honestly, audit continues
        log.exception("detector %s failed", name)
        runs.append(DetectorRun(detector=name, version=DETECTOR_VERSION, status="error",
                                runtime_s=round(time.perf_counter() - t, 4), n_findings=0, parameters=params,
                                notes=f"{type(e).__name__}: {e}"[:500]))
        return None
    out: DetectorOutput = getattr(res, "output", res)
    runs.append(DetectorRun(detector=name, version=DETECTOR_VERSION, status=out.status,
                            runtime_s=round(time.perf_counter() - t, 4), n_findings=len(out.findings),
                            parameters={**out.parameters, "stats": out.stats}, notes=out.notes))
    return res


def run_dataset_audit(dataset: Dataset, reference: ReferenceSet | None, audit_id: str,
                      store: ArtifactStore | None = None, params: AuditParams | None = None,
                      progress: ProgressCallback | None = None) -> AuditOutput:
    """Run every dataset detector on ``dataset`` and return the audit result plus the image path map."""
    t0 = time.perf_counter()
    p = params or AuditParams()
    settings = get_settings()
    limits = settings.limits
    store = store or get_artifact_store()
    ns = _namespace(audit_id)
    prog = _Progress(progress)
    runs: list[DetectorRun] = []

    prog("decode", 0.0)
    td = time.perf_counter()
    corpus: Corpus = build_corpus(dataset, audit_id, limits.max_image_pixels, limits.max_image_side,
                                  p.working_max_side, p.min_working_side, p.memory_budget_mb * 1024 * 1024,
                                  progress=prog)
    n_ok = sum(1 for it in corpus.items if it.ok)
    decode_notes = "each image decoded once; analysis at working resolution, evidence in original pixels"
    if corpus.budget_exceeded:
        decode_notes += (f"; the decoded corpus ({corpus.decoded_bytes / 2**20:.1f} MB) exceeds the "
                         f"{p.memory_budget_mb} MB budget because the working side is never reduced below "
                         f"{p.min_working_side} px; audit very large collections in partitions")
    runs.append(DetectorRun(detector="decode", version=DETECTOR_VERSION, status="computed",
                            runtime_s=round(time.perf_counter() - td, 4), n_findings=0,
                            parameters={"working_max_side": corpus.working_max_side,
                                        "memory_budget_mb": p.memory_budget_mb,
                                        "decoded_mb": round(corpus.decoded_bytes / 2**20, 2),
                                        "budget_exceeded": corpus.budget_exceeded,
                                        "max_image_pixels": limits.max_image_pixels,
                                        "max_image_side": limits.max_image_side,
                                        "n_images": corpus.n, "n_decoded": n_ok,
                                        "n_downscaled": sum(1 for it in corpus.items if it.ok and it.scale < 1.0)},
                            notes=decode_notes))

    prog("structural", 0.0)
    st: StructuralAnalysis | None = _run("structural", lambda: run_structural(corpus, dataset.issues, p.structural),
                                         runs, p.structural.as_dict())
    prog("duplicates", 0.0)
    du: DuplicateAnalysis | None = _run("duplicates", lambda: run_duplicates(corpus, p.duplicates), runs,
                                        p.duplicates.as_dict())
    group_of = du.group_of if du is not None else list(range(corpus.n))
    prog("label_consistency", 0.0)
    la: LabelAnalysis | None = _run("label_consistency", lambda: run_label_consistency(corpus, group_of, p.labels),
                                    runs, p.labels.as_dict())
    prog("ood", 0.0)
    oo: OODAnalysis | None = _run(
        "ood", lambda: run_ood(corpus, group_of, reference.items if reference else None,
                               reference.name if reference else None, store, ns, limits.max_image_pixels,
                               limits.max_image_side, p.ood, prog), runs, p.ood.as_dict())
    prog("repeated_pattern", 0.0)
    if la is None:
        la = _empty_labels(corpus)
    pa: PatternAnalysis | None = _run("repeated_pattern", lambda: run_patterns(corpus, group_of, la, store, ns,
                                                                               p.patterns), runs, p.patterns.as_dict())

    findings: list[Finding] = []
    for part in (st, du, la, oo, pa):
        if part is not None:
            findings.extend(part.output.findings)

    prog("contributor_risk", 0.0)
    tr = time.perf_counter()
    evidence = _risk_evidence(corpus, st, du, la, oo, pa, runs)
    risks, findings, risk_findings = assess_contributors(corpus, evidence, findings, p.risk)
    findings.extend(risk_findings)
    findings.sort(key=lambda f: (-SEVERITY_ORDER[str(f.severity)], -f.confidence, f.id))

    # image views, flags, flagged-image counts
    prog("assemble", 0.0)
    ann_image = {a.ann_id: it.record.image_id for it in corpus.items for a in it.record.annotations}
    fids_img: dict[str, list[str]] = {}
    flags_img: dict[str, set[str]] = {}
    flagged_by_c: dict[str, set[str]] = {}
    for f in findings:
        if f.detector == "dataset.contributor_risk":
            continue
        imgs = set()
        for a in f.assets:
            if a.kind == "image":
                imgs.add(a.id)
            elif a.kind == "annotation" and a.id in ann_image:
                imgs.add(ann_image[a.id])
        flag = _FLAG_BY_DETECTOR.get(f.detector)
        if f.detector == "dataset.duplicate_cluster":
            flag = "exact_duplicate" if "exact" in f.tags else "near_duplicate"
        elif f.detector == "dataset.repeated_pattern" and "backdoor_suspicion" not in f.tags:
            flag = "repeated_overlay"
        for iid in sorted(imgs):
            fids_img.setdefault(iid, []).append(f.id)
            if flag:
                flags_img.setdefault(iid, set()).add(flag)
            if SEVERITY_ORDER[str(f.severity)] >= SEVERITY_ORDER["low"]:
                c = next((a.contributor for a in f.assets if a.id == iid and a.contributor), None)
                if c:
                    flagged_by_c.setdefault(c, set()).add(iid)
    risks = [r.model_copy(update={"flagged_images": len(flagged_by_c.get(r.contributor, set()))}) for r in risks]
    single = len(corpus.contributors) == 1
    runs.append(DetectorRun(detector="contributor_risk", version=DETECTOR_VERSION,
                            status="not_assessed" if single or not corpus.contributors else "computed",
                            runtime_s=round(time.perf_counter() - tr, 4), n_findings=len(risk_findings),
                            parameters=p.risk.as_dict(),
                            notes=SINGLE_SOURCE_REASON if single else
                            "no contributors (empty dataset)" if not corpus.contributors else
                            "risk = 100(1 - Π(1 - w_d s_d)); log-share attribution; bands <25/25-59/>=60"))

    images: list[ImageView] = []
    image_paths: dict[str, Path] = {}
    for i, it in enumerate(corpus.items):
        rec = it.record
        w, h = corpus.size(i)
        images.append(ImageView(
            image_id=rec.image_id, file_name=rec.file_name, contributor=rec.contributor, batch=rec.batch,
            format=rec.source_format, width=w, height=h, uri=corpus.uri(i), sha256=it.file_sha256,
            annotations=[AnnotationView(ann_id=a.ann_id, bbox=[round(float(v), 2) for v in a.bbox], label=a.label,
                                        raw_label=a.raw_label) for a in rec.annotations],
            finding_ids=fids_img.get(rec.image_id, []), flags=sorted(flags_img.get(rec.image_id, set()))))
        if rec.path is not None:
            image_paths[image_key(rec.image_id)] = Path(rec.path)

    summary = _summary(dataset, corpus)
    ref_summary = None
    if reference is not None:
        ref_summary = ReferenceSummary(name=reference.name,
                                       n_images=int(reference.meta.get("n_images", len(reference.items))),
                                       manifest_sha256=str(reference.meta.get("manifest_sha256", "")))
    result = DatasetAuditResult(
        audit_id=audit_id, created_at=utc_now_iso(), dataset=summary, reference=ref_summary, detectors=runs,
        findings=findings, contributors=risks,
        pattern_clusters=pa.clusters if pa is not None else [],
        duplicate_clusters=du.clusters if du is not None else [],
        candidate_triggers=pa.triggers if pa is not None else [],
        images=images,
        parameters={**p.as_dict(), "working_resolution": corpus.working_max_side,
                    "reference_mode": oo.mode if oo is not None else "error"},
        runtime_s=round(time.perf_counter() - t0, 3))
    result = result.model_copy(update={"result_digest": result_digest(result)})
    prog("assemble", 1.0)
    return AuditOutput(result=result, image_paths=image_paths)


def _empty_labels(corpus: Corpus) -> LabelAnalysis:
    from cvia.detectors.features import OBJECT_FEATURE_NAMES

    out = DetectorOutput("label_consistency", [], {}, {}, status="error")
    return LabelAnalysis(out, [], np.zeros((0, len(OBJECT_FEATURE_NAMES)), np.float32), {}, {}, {})


def _risk_evidence(corpus: Corpus, st: StructuralAnalysis | None, du: DuplicateAnalysis | None,
                   la: LabelAnalysis | None, oo: OODAnalysis | None, pa: PatternAnalysis | None,
                   runs: list[DetectorRun]) -> dict[str, dict[str, Any]]:
    status = {r.detector: r.status for r in runs}

    def na(det: str) -> dict[str, Any]:
        reason = f"detector '{det}' status: {status.get(det, 'not run')}"
        return {c: {"not_assessed": reason} for c in corpus.contributors}

    ev: dict[str, dict[str, Any]] = {}
    if pa is not None and status.get("repeated_pattern") == "computed":
        ev["repeated_pattern"] = {c: ({**s, "test": "suspicious-pattern enrichment"} if s.get("cluster_id") else None)
                                  for c, s in pa.contributor_stats.items()}
    else:
        ev["repeated_pattern"] = na("repeated_pattern")
    if la is not None and status.get("label_consistency") == "computed":
        ev["label_consistency"] = {c: [{**la.contributor_stats[c], "test": "overall conflict rate"},
                                       {**la.pair_stats[c], "test": "dominant confusion pair"}]
                                   for c in corpus.contributors if c in la.contributor_stats}
    else:
        ev["label_consistency"] = na("label_consistency")
    if du is not None and status.get("duplicates") == "computed":
        ev["near_duplicates"] = {c: [{**du.contributor_stats[c], "test": "redundant-copy (flooding) rate"},
                                     {**du.conflict_stats[c], "test": "images in label-conflicting duplicates"}]
                                 for c in corpus.contributors}
    else:
        ev["near_duplicates"] = na("duplicates")
    if oo is not None and status.get("ood") == "computed":
        ev["ood"] = {c: {**s, "test": f"OOD image rate ({oo.mode})"} for c, s in oo.contributor_stats.items()}
    else:
        ev["ood"] = na("ood")
    if st is not None and status.get("structural") == "computed":
        ev["structural"] = {c: {**s, "test": "images with >= low structural issues"} for c, s in st.contributor_stats.items()}
    else:
        ev["structural"] = na("structural")
    return ev


def _summary(dataset: Dataset, corpus: Corpus) -> DatasetSummary:
    issues_by_c: dict[str, int] = {}
    for iss in dataset.issues:
        if iss.contributor:
            issues_by_c[iss.contributor] = issues_by_c.get(iss.contributor, 0) + 1
    counts = corpus.image_counts()
    ann_counts = corpus.annotation_counts()
    subs = []
    for s in dataset.submissions:
        try:
            rel = Path(s.root).resolve().relative_to(Path(dataset.root).resolve()).as_posix()
        except (ValueError, OSError):
            rel = Path(s.root).name
        subs.append(SubmissionView(contributor=s.contributor, format=s.format, path=rel or ".",
                                   n_images=int(s.n_images or counts.get(s.contributor, 0)),
                                   n_annotations=int(s.n_annotations or ann_counts.get(s.contributor, 0)),
                                   category_map={str(k): str(v) for k, v in s.category_map.items()},
                                   n_issues=issues_by_c.get(s.contributor, 0)))
    return DatasetSummary(name=dataset.name, manifest_sha256=dataset.manifest_sha256, n_images=len(dataset.images),
                          n_annotations=dataset.n_annotations, categories=list(dataset.categories),
                          contributors=dataset.contributors, formats=sorted({s.format for s in dataset.submissions}),
                          submissions=subs)


def load_candidate_trigger(store: ArtifactStore, trig: CandidateTrigger) -> np.ndarray:
    """Load a candidate trigger's pixels (HxWx3 uint8) from the artifact store and verify its digest."""
    if not trig.uri:
        raise FileNotFoundError(f"candidate trigger {trig.trigger_id} has no stored pattern")
    m = re.match(r"^/api/artifacts/([^/]+)/([^/]+)$", trig.uri)
    if not m:
        raise ValueError(f"unexpected artifact URI for candidate trigger: {trig.uri!r}")
    got = store.get(m.group(1), m.group(2))
    if got is None:
        raise FileNotFoundError(f"candidate trigger artifact not found: {trig.uri}")
    arr = load_rgb(got[0])
    if sha256_pixels(arr) != trig.pixels_sha256:
        raise ValueError(f"candidate trigger {trig.trigger_id}: pixel digest mismatch (artifact altered?)")
    return arr
