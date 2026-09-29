"""Structural findings: loader validation issues and decode failures turned into auditable findings.

The COCO/YOLO loader records :class:`~cvia.core.dataset_model.ValidationIssue` objects (missing files, boxes
outside the image, unknown categories, malformed label lines, dimension mismatches, background images, ...).
The audit's single full decode can additionally reveal files that pass a header probe but cannot be decoded.

Grouping rule: repetitive *low-impact* issues (severity ``info`` / ``low``) with the same code from the same
contributor become one finding that links every affected image/annotation, so a contributor with many
harmless defects does not flood the review queue. ``medium`` / ``high`` issues are reported individually (up
to ``max_individual`` per contributor and code; the remainder is grouped). Severities are the loader's; the
confidence is high because these are deterministic format checks.

Per contributor, the share of images with at least one issue of severity ``low`` or above is compared with the
other contributors (one-sided exact binomial test) for the risk model.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass

from cvia.core.dataset_model import ValidationIssue
from cvia.core.findings import finding_id
from cvia.core.schemas import SEVERITY_ORDER, AssetRef, Evidence, Finding
from cvia.detectors.common import (
    Corpus,
    DetectorOutput,
    annotation_asset,
    contributor_asset,
    enrichment_test,
    image_asset,
    image_evidence,
    m,
    make_finding,
    table_evidence,
)

NAME = "structural"

WHY: dict[str, str] = {
    "missing_file": "an annotated image is absent, so its labels cannot be verified or used",
    "bbox_out_of_bounds": "boxes outside the image are clipped or rejected differently by training tools and "
                          "usually indicate an annotation-tool or conversion error",
    "bbox_non_positive": "a box with zero/negative size is invalid and silently dropped or crashes training",
    "unknown_category": "labels outside the canonical taxonomy are unmapped and would be lost or misassigned",
    "malformed_label_line": "unparseable label lines are dropped, silently removing objects",
    "image_without_labels": "background images are legitimate negatives but should be intentional",
    "dimension_mismatch": "declared and actual image sizes disagree, so normalised boxes may be mis-scaled",
    "unreadable_image": "the file is not a readable image",
    "corrupt_image": "the file is truncated or corrupt",
    "decode_failed": "the image passed the header probe but could not be decoded, so it was not analysed",
    "image_too_large": "the image exceeds the configured analysis limits and was not analysed",
    "decompression_bomb": "the image is rejected as a potential decompression bomb",
    "unsupported_format": "the container format is not allowed",
}
_GENERIC_WHY = "the submission does not meet the expected dataset structure; downstream tools may misread it"
_SEV_WEIGHT_MIN = SEVERITY_ORDER["low"]


@dataclass(frozen=True)
class StructuralParams:
    group_min: int = 2  # identical info/low issues (per contributor + code) grouped from this count
    max_individual: int = 25  # medium/high issues reported individually per contributor + code
    max_listed: int = 200  # assets / table rows listed in one grouped finding

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass
class StructuralAnalysis:
    output: DetectorOutput
    contributor_stats: dict[str, dict]
    image_findings: dict[int, list[str]]


def _decode_issues(corpus: Corpus) -> list[ValidationIssue]:
    out = []
    for it in corpus.items:
        if it.pixels is None and it.record.readable and it.record.path is not None:
            out.append(ValidationIssue(code="decode_failed", severity="medium",
                                       message=f"{it.record.file_name}: {it.error or 'decode failed'}",
                                       contributor=it.record.contributor, image_id=it.record.image_id,
                                       details={"error_code": it.error_code}))
    return out


def run_structural(corpus: Corpus, issues: list[ValidationIssue], params: StructuralParams | None = None
                   ) -> StructuralAnalysis:
    p = params or StructuralParams()
    all_issues = list(issues) + _decode_issues(corpus)
    idx = {it.record.image_id: it.index for it in corpus.items}
    ann_of: dict[str, tuple[int, object]] = {}
    for it in corpus.items:
        for a in it.record.annotations:
            ann_of[a.ann_id] = (it.index, a)
    buckets: dict[tuple[str, str, str], list[ValidationIssue]] = defaultdict(list)
    for iss in all_issues:
        sev = iss.severity if iss.severity in SEVERITY_ORDER else "low"
        buckets[(iss.contributor or "", iss.code, sev)].append(iss)
    findings: list[Finding] = []
    image_findings: dict[int, list[str]] = defaultdict(list)
    for (contrib, code, sev), lst in sorted(buckets.items()):
        lst = sorted(lst, key=lambda x: (x.image_id or "", x.ann_id or "", x.message))
        low_impact = SEVERITY_ORDER[sev] <= SEVERITY_ORDER["low"]
        if low_impact and len(lst) >= p.group_min:
            groups, singles = [lst], []
        elif low_impact:
            groups, singles = [], lst
        else:
            singles, rest = lst[: p.max_individual], lst[p.max_individual:]
            groups = [rest] if rest else []
        for iss in singles:
            f = _single(corpus, iss, sev, idx, ann_of)
            findings.append(f)
            if iss.image_id in idx:
                image_findings[idx[iss.image_id]].append(f.id)
        for grp in groups:
            f = _grouped(corpus, contrib, code, sev, grp, idx, ann_of, p)
            findings.append(f)
            for iss in grp:
                if iss.image_id in idx:
                    image_findings[idx[iss.image_id]].append(f.id)
    # contributor statistics: images with >= low issues
    counts = corpus.image_counts()
    affected: dict[str, set] = defaultdict(set)
    for iss in all_issues:
        if iss.contributor and iss.image_id and SEVERITY_ORDER.get(iss.severity, 1) >= _SEV_WEIGHT_MIN:
            affected[iss.contributor].add(iss.image_id)
    tot_n = sum(counts.values())
    tot_a = sum(len(v) for v in affected.values())
    cstats = {}
    for c in corpus.contributors:
        k = len(affected.get(c, ()))
        cstats[c] = enrichment_test(k, counts[c], tot_a - k, tot_n - counts[c])
        cstats[c]["issues"] = sum(1 for i in all_issues if i.contributor == c)
    by_code = Counter(i.code for i in all_issues)
    stats = {"n_issues": len(all_issues), "by_code": dict(sorted(by_code.items())),
             "decode_failures": sum(1 for i in all_issues if i.code == "decode_failed")}
    out = DetectorOutput(NAME, findings, stats, p.as_dict(),
                         notes="loader validation issues + full-decode failures; info/low issues grouped per "
                               "contributor and code")
    return StructuralAnalysis(out, cstats, dict(image_findings))


def _assets_for(corpus: Corpus, iss: ValidationIssue, idx: dict, ann_of: dict) -> list[AssetRef]:
    out: list[AssetRef] = []
    if iss.ann_id and iss.ann_id in ann_of:
        i, a = ann_of[iss.ann_id]
        out.append(annotation_asset(corpus, i, a))  # type: ignore[arg-type]
    if iss.image_id and iss.image_id in idx:
        out.append(image_asset(corpus, idx[iss.image_id]))
    elif iss.image_id:
        out.append(AssetRef(kind="image", id=iss.image_id, label=iss.image_id, contributor=iss.contributor))
    if not out and iss.contributor:
        out.append(contributor_asset(iss.contributor))
    if not out:
        out.append(AssetRef(kind="dataset", id=corpus.dataset.name, label=corpus.dataset.name))
    return out


def _single(corpus: Corpus, iss: ValidationIssue, sev: str, idx: dict, ann_of: dict) -> Finding:
    why = WHY.get(iss.code, _GENERIC_WHY)
    who = f" ({iss.contributor})" if iss.contributor else ""
    reason = f"{iss.message}. Why it matters: {why}."
    ev: list[Evidence] = []
    if iss.image_id in idx and corpus.items[idx[iss.image_id]].ok:
        hl = {iss.ann_id: iss.code} if iss.ann_id else None
        ev.append(image_evidence(corpus, idx[iss.image_id], "Affected image", iss.message, highlight=hl))
    meas = [m("issue_code", iss.code)] + [m(str(k), v if isinstance(v, (int, float, str, bool)) or v is None else str(v))
                                          for k, v in sorted(iss.details.items())]
    fid = finding_id("dataset.structural", iss.code, iss.contributor, iss.image_id, iss.ann_id, iss.message)
    return make_finding(fid, "dataset.structural", f"{iss.code.replace('_', ' ').capitalize()}{who}", reason,
                        _assets_for(corpus, iss, idx, ann_of), sev, 0.99, meas, ev, tags=["structural", iss.code])


def _grouped(corpus: Corpus, contrib: str, code: str, sev: str, grp: list[ValidationIssue], idx: dict,
             ann_of: dict, p: StructuralParams) -> Finding:
    why = WHY.get(code, _GENERIC_WHY)
    who = contrib or "the dataset"
    reason = (f"{len(grp)} '{code}' issues in submissions from {who} (grouped: identical low-impact defect). "
              f"Why it matters: {why}. Example: {grp[0].message}.")
    assets: list[AssetRef] = [contributor_asset(contrib)] if contrib else []
    seen = set()
    for iss in grp[: p.max_listed]:
        for a in _assets_for(corpus, iss, idx, ann_of):
            key = (a.kind, a.id)
            if key not in seen and a.kind != "contributor":
                seen.add(key)
                assets.append(a)
    if not assets:
        assets = [AssetRef(kind="dataset", id=corpus.dataset.name, label=corpus.dataset.name)]
    rows = [[iss.image_id or "", iss.ann_id or "", iss.message] for iss in grp[: p.max_listed]]
    ev = [table_evidence(f"'{code}' occurrences", ["image", "annotation", "message"], rows)]
    fid = finding_id("dataset.structural", "group", contrib, code, sev, len(grp))
    return make_finding(fid, "dataset.structural", f"{len(grp)} x {code.replace('_', ' ')} ({who})", reason, assets,
                        sev, 0.99, [m("issue_code", code), m("count", len(grp), p.group_min, ">=")], ev,
                        tags=["structural", code, "grouped"])
