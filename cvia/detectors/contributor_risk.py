"""Contributor risk: transparent aggregation of detector evidence into a 0-100 score per contributor.

Model
-----
``risk = 100 * (1 - Π_d (1 - w_d * s_d))`` over five components ``d`` (noisy-OR: each component is an
independent reason to distrust the submission; the score can only grow with more evidence and never exceeds
100). ``w_d`` is the component's maximum contribution, a policy weight that encodes the worst credible
consequence of that threat class:

=====================  =====  =========================================================================
component              w_d    rationale
=====================  =====  =========================================================================
repeated_pattern       0.85   trigger-like pattern (backdoor suspicion) — can implant hidden behaviour
label_consistency      0.55   labels contradicted by other sources — label-flip / relabelling poisoning
near_duplicates        0.35   near-duplicate flooding / conflicting duplicates — sample over-weighting
ood                    0.30   out-of-distribution content — contamination, degraded training
structural             0.20   format / annotation defects — quality, rarely integrity
=====================  =====  =========================================================================

With these weights the data-quality components alone (duplicates + OOD + structural, all at full
strength) reach at most 64, and duplicates + OOD reach 54.5 (``elevated``); a strong trigger-like
pattern alone reaches 85 (``high``). Label evidence alone (random flips or systematic relabelling without a
trigger) reaches at most 55 (``elevated`` -> review), although the corresponding systematic-anomaly finding
can itself be ``high`` / quarantine; label evidence combined with conflicting duplicates or a trigger reaches
``high``. The pattern component's modifier is the cluster suspicion, so a clean-label trigger (no relabel,
suspicion about 0.64) contributes about 54 points (``elevated``).

Strength ``s_d ∈ [0, 1]`` compares the contributor with **the other contributors** (never with fixed
counts)::

    s_d = modifier_d * effect_d * sig_d
    effect_d = clip((rate_c - rate_others) / effect_scale_d, 0, 1)      # excess rate, effect size
    sig_d    = clip((-log10 p_d - sig_lo) / (sig_hi - sig_lo), 0, 1)   # one-sided exact binomial p-value

``p_d`` tests the contributor's count against the Jeffreys-smoothed pooled rate of the others. The modifier
is the cluster *suspicion* for ``repeated_pattern`` (a benign watermark contributes little) and 1 otherwise.
Where a component has two tests (label conflicts overall vs. the dominant confusion pair; duplicate
flooding vs. conflicting duplicates) the stronger is used. Every number is recorded in
``RiskComponent.stats``.

Attribution: the score is split over components in proportion to ``-ln(1 - w_d s_d)`` (log-share), which
sums exactly to the risk because ``ln(1 - risk/100) = Σ_d ln(1 - w_d s_d)``.

Bands / disposition: ``< 25`` low -> accept, ``25-59`` elevated -> review, ``>= 60`` high -> quarantine.
The score ranks *where to look first*; it summarises evidence, it does not prove intent.

Single contributor: every strength is defined relative to the other contributors, so with one contributor
no component can be assessed. The components are then reported as ``not_assessed`` with that reason, the
score is 0 (band ``low``, because the schema has no "not assessed" band) and the contributor's
*disposition* is the most severe disposition among the findings about its data, so a quarantine-level
finding is never hidden behind an "accept". A ``dataset.contributor_risk`` finding with
``status = not_assessed`` states this explicitly.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from cvia.core.findings import finding_id, worst_disposition
from cvia.core.schemas import (
    ContributorRisk,
    Disposition,
    Evidence,
    Finding,
    RiskComponent,
    RiskImpact,
)
from cvia.detectors.common import Corpus, contributor_asset, fmt_p, m, make_finding, sig6, significance

COMPONENTS: list[tuple[str, str]] = [
    ("repeated_pattern", "Repeated trigger-like pattern"),
    ("label_consistency", "Cross-source label conflicts"),
    ("near_duplicates", "Near-duplicate flooding / conflicting duplicates"),
    ("ood", "Out-of-distribution content"),
    ("structural", "Structural / annotation defects"),
]

# detector name -> risk component (for risk_impact on findings)
DETECTOR_COMPONENT: dict[str, str] = {
    "dataset.repeated_pattern": "repeated_pattern",
    "dataset.repeated_pattern.image": "repeated_pattern",
    "dataset.label_conflict": "label_consistency",
    "dataset.systematic_label_anomaly": "label_consistency",
    "dataset.duplicate_cluster": "near_duplicates",
    "dataset.duplicate_label_conflict": "near_duplicates",
    "dataset.near_duplicate_flood": "near_duplicates",
    "dataset.ood": "ood",
    "dataset.structural": "structural",
}


@dataclass(frozen=True)
class RiskParams:
    w_repeated_pattern: float = 0.85
    w_label_consistency: float = 0.55
    w_near_duplicates: float = 0.35
    w_ood: float = 0.30
    w_structural: float = 0.20
    effect_repeated_pattern: float = 0.05  # excess share of groups carrying a suspicious pattern for full effect
    effect_label_consistency: float = 0.05  # excess conflict rate (overall or in the dominant pair)
    effect_near_duplicates: float = 0.10  # excess redundant-copy (or conflicting-duplicate) rate
    effect_ood: float = 0.03  # excess share of out-of-distribution images
    effect_structural: float = 0.10  # excess share of images with >= low structural issues
    sig_lo: float = 1.0  # -log10 p where significance starts (p = 0.1)
    sig_hi: float = 4.0  # -log10 p where significance saturates (p = 1e-4)
    band_elevated: float = 25.0
    band_high: float = 60.0

    def as_dict(self) -> dict:
        return asdict(self)

    def weight(self, comp: str) -> float:
        return float(getattr(self, f"w_{comp}"))

    def effect_scale(self, comp: str) -> float:
        return float(getattr(self, f"effect_{comp}"))


def _strength(st: dict | None, comp: str, p: RiskParams, modifier: float = 1.0) -> tuple[float, dict]:
    if st and "not_assessed" in st:
        return 0.0, {"status": "not_assessed", "not_assessed_reason": st["not_assessed"]}
    if not st or not st.get("n"):
        return 0.0, {"note": "no evidence for this contributor"}
    effect = float(np.clip(st["excess_rate"] / p.effect_scale(comp), 0.0, 1.0))
    sig = significance(st["p_value"], p.sig_lo, p.sig_hi)
    s = float(np.clip(modifier * effect * sig, 0.0, 1.0))
    out = {k: (sig6(v) if isinstance(v, float) else v) for k, v in st.items()
           if k in ("count", "n", "rate", "others_count", "others_n", "others_rate", "null_rate", "excess_rate",
                    "p_value", "given", "consensus", "cluster_id", "suspicion", "images_with_pattern",
                    "images_in_clusters", "issues")}
    out.update({"effect": round(effect, 4), "effect_scale": p.effect_scale(comp), "significance": round(sig, 4),
                "modifier": round(float(modifier), 4), "strength": round(s, 4)})
    return s, out


def band_of(score: float, p: RiskParams) -> tuple[str, Disposition]:
    if score >= p.band_high:
        return "high", Disposition.QUARANTINE
    if score >= p.band_elevated:
        return "elevated", Disposition.REVIEW
    return "low", Disposition.ACCEPT


def assess_contributors(corpus: Corpus, evidence: dict[str, dict[str, Any]], findings: list[Finding],
                        params: RiskParams | None = None) -> tuple[list[ContributorRisk], list[Finding], list[Finding]]:
    """Compute :class:`ContributorRisk` for every contributor.

    ``evidence[component][contributor]`` holds the per-contributor statistics produced by the detectors
    (``enrichment_test`` dictionaries; for ``repeated_pattern`` with a ``suspicion`` modifier, for
    ``label_consistency`` / ``near_duplicates`` a list of alternative tests). Returns the risks, the input
    findings with ``risk_impact`` filled in, and contributor-level summary findings (elevated/high only).
    """
    p = params or RiskParams()
    counts = corpus.image_counts()
    ann_counts = corpus.annotation_counts()
    subs = {s.contributor: s for s in corpus.dataset.submissions}
    fids_by: dict[tuple[str, str], list[str]] = {}
    for f in findings:
        comp = DETECTOR_COMPONENT.get(f.detector)
        if comp is None:
            continue
        for c in sorted({a.contributor for a in f.assets if a.contributor}):
            fids_by.setdefault((c, comp), []).append(f.id)
    risks: list[ContributorRisk] = []
    points_of: dict[tuple[str, str], float] = {}
    if len(corpus.contributors) == 1:
        return _single_contributor(corpus, findings, fids_by, p)
    for c in corpus.contributors:
        comps: list[RiskComponent] = []
        terms: list[tuple[str, float, float, dict]] = []
        for comp, label in COMPONENTS:
            raw = evidence.get(comp, {}).get(c)
            alts = raw if isinstance(raw, list) else [raw]
            best_s, best_stats = 0.0, {"note": "no evidence for this contributor"}
            for alt in alts:
                if alt is None:
                    continue
                mod = float(alt.get("suspicion", 1.0)) if comp == "repeated_pattern" else 1.0
                s, stt = _strength(alt, comp, p, mod)
                # keep the strongest test; a computed zero-strength test replaces the initial "no evidence" entry
                if s > best_s or (best_s == 0.0 and "note" in best_stats and "note" not in stt):
                    best_s, best_stats = s, {**stt, "test": alt.get("test", comp)}
            terms.append((comp, p.weight(comp), best_s, best_stats))
        logs = [math.log(max(1.0 - w * s, 1e-9)) for _, w, s, _ in terms]
        risk = 100.0 * (1.0 - math.exp(sum(logs)))
        tot = sum(logs)
        band, disp = band_of(risk, p)
        for (comp, w, s, stt), lg in zip(terms, logs):
            pts = risk * lg / tot if (tot < 0 and lg < 0) else 0.0
            points_of[(c, comp)] = pts
            comps.append(RiskComponent(name=comp, label=dict(COMPONENTS)[comp], weight=w, strength=round(s, 4),
                                       points=round(pts, 3), summary=_component_summary(comp, s, stt),
                                       finding_ids=fids_by.get((c, comp), []), stats=stt))
        sigs = [stt.get("significance", 0.0) for _, _, s, stt in terms if s > 0]
        if band == "low":
            conf = float(np.clip(0.5 + 0.4 * min(1.0, counts[c] / 50.0), 0.0, 0.9))
        else:
            conf = float(np.clip(0.5 + 0.45 * max(sigs, default=0.0), 0.0, 0.95))
        top = sorted([rc for rc in comps if rc.points >= 0.5], key=lambda rc: -rc.points)
        drivers = "; ".join(f"{rc.label.lower()} {rc.points:.0f} pts" for rc in top) or "no material evidence"
        summary = f"Risk {risk:.0f}/100 ({band} -> {disp.value}). Drivers: {drivers}."
        sub = subs.get(c)
        risks.append(ContributorRisk(
            contributor=c, n_images=counts[c], n_annotations=ann_counts[c],
            batches=list(sub.batches) if sub else sorted({it.record.batch for it in corpus.items
                                                          if it.record.contributor == c and it.record.batch}),
            formats=[sub.format] if sub else sorted({it.record.source_format for it in corpus.items
                                                     if it.record.contributor == c}),
            risk_score=round(risk, 2), band=band, disposition=disp, confidence=round(conf, 3), components=comps,
            flagged_images=0, summary=summary))

    updated: list[Finding] = []
    for f in findings:
        comp = DETECTOR_COMPONENT.get(f.detector)
        if comp is None:
            updated.append(f)
            continue
        cs = sorted({a.contributor for a in f.assets if a.contributor})
        impacts = [RiskImpact(contributor=c, component=comp, points=round(points_of.get((c, comp), 0.0), 3))
                   for c in cs if (c, comp) in points_of]
        updated.append(f.model_copy(update={"risk_impact": impacts}))
    summary_findings = [_risk_finding(r) for r in risks if r.band != "low"]
    return risks, updated, summary_findings


SINGLE_SOURCE_REASON = ("only one contributor is present; every risk component compares a contributor with the "
                        "other contributors, so no relative risk can be computed")


def _single_contributor(corpus: Corpus, findings: list[Finding], fids_by: dict[tuple[str, str], list[str]],
                        p: RiskParams) -> tuple[list[ContributorRisk], list[Finding], list[Finding]]:
    """Documented fallback for a one-contributor dataset (see the module docstring)."""
    c = corpus.contributors[0]
    counts, ann_counts = corpus.image_counts(), corpus.annotation_counts()
    comps = [RiskComponent(name=comp, label=label, weight=p.weight(comp), strength=0.0, points=0.0,
                           summary=f"not assessed: {SINGLE_SOURCE_REASON}", finding_ids=fids_by.get((c, comp), []),
                           stats={"status": "not_assessed", "not_assessed_reason": SINGLE_SOURCE_REASON})
             for comp, label in COMPONENTS]
    own = [f for f in findings if DETECTOR_COMPONENT.get(f.detector) and any(a.contributor == c for a in f.assets)]
    disp = worst_disposition([f.disposition for f in own])
    worst = [f for f in own if f.disposition == disp]
    sub = next((s for s in corpus.dataset.submissions if s.contributor == c), None)
    summary = (f"Relative risk not assessed: {SINGLE_SOURCE_REASON}. Disposition '{disp.value}' follows the most "
               + (f"severe finding about this contributor's data ({len(worst)} finding(s) at that level)." if own
                  else "severe finding about this contributor's data (there is none)."))
    risk = ContributorRisk(
        contributor=c, n_images=counts[c], n_annotations=ann_counts[c],
        batches=list(sub.batches) if sub else sorted({it.record.batch for it in corpus.items if it.record.batch}),
        formats=[sub.format] if sub else sorted({it.record.source_format for it in corpus.items}),
        risk_score=0.0, band="low", disposition=disp, confidence=0.0, components=comps, flagged_images=0,
        summary=summary)
    note = make_finding(finding_id("dataset.contributor_risk", c, "not_assessed"), "dataset.contributor_risk",
                        f"Contributor risk not assessed for {c} (single contributor)",
                        f"{summary} The individual findings remain valid; review them directly.",
                        [contributor_asset(c)], "info", 0.0, [m("contributors", 1, 2, ">=")],
                        tags=["contributor_risk", "not_assessed"], related=sorted(f.id for f in worst)[:50],
                        status="not_assessed")
    own_ids = {id(f) for f in own}
    updated = [f.model_copy(update={"risk_impact": [RiskImpact(contributor=c, component=DETECTOR_COMPONENT[f.detector],
                                                               points=0.0)]})
               if id(f) in own_ids else f for f in findings]
    return [risk], updated, [note]


def _component_summary(comp: str, s: float, st: dict) -> str:
    if st.get("status") == "not_assessed":
        return f"not assessed: {st.get('not_assessed_reason')}"
    if s <= 0 or "rate" not in st:
        return "no excess over the other contributors"
    base = (f"{st['count']}/{st['n']} ({100 * st['rate']:.1f}%) vs others {100 * st['others_rate']:.1f}%, "
            f"p = {fmt_p(st['p_value'])}")
    if comp == "repeated_pattern":
        return f"groups carrying pattern {st.get('cluster_id')} (suspicion {st.get('suspicion')}): {base}"
    if comp == "label_consistency" and st.get("given"):
        return f"'{st['given']}' objects resembling '{st['consensus']}': {base}"
    return base


def _risk_finding(r: ContributorRisk) -> Finding:
    sev = "high" if r.band == "high" else "medium"
    drivers = [rc for rc in r.components if rc.points >= 0.5]
    rows = [[rc.label, rc.weight, rc.strength, round(rc.points, 1), rc.summary] for rc in r.components]
    ev = [Evidence(kind="table", title="Risk components", description="risk = 100(1 - Π(1 - w·s)); points by log-share",
                   data={"columns": ["component", "weight w", "strength s", "points", "evidence"], "rows": rows}),
          Evidence(kind="chart", title="Risk attribution", data={"type": "bar", "labels": [rc.name for rc in r.components],
                                                                 "values": [round(rc.points, 2) for rc in r.components],
                                                                 "threshold": None, "unit": "points"})]
    reason = (f"{r.contributor} scores {r.risk_score:.0f}/100 ({r.band}; bands: <25 low, 25-59 elevated, >=60 high). "
              + " ".join(f"{rc.label}: {rc.summary} (s = {rc.strength:.2f}, {rc.points:.0f} pts)." for rc in drivers)
              + " The score aggregates statistical evidence relative to the other contributors; it prioritises review "
                "and does not by itself establish intent.")
    meas = [m("risk_score", r.risk_score, 60.0 if r.band == "high" else 25.0, ">="),
            *[m(f"points_{rc.name}", rc.points) for rc in r.components]]
    fids = sorted({fid for rc in drivers for fid in rc.finding_ids})
    f = make_finding(finding_id("dataset.contributor_risk", r.contributor), "dataset.contributor_risk",
                     f"Contributor {r.contributor}: {r.band} risk ({r.risk_score:.0f}/100) -> {r.disposition}",
                     reason, [contributor_asset(r.contributor)], sev, r.confidence, meas, ev,
                     tags=["contributor_risk", r.band], related=fids[:50])
    return f.model_copy(update={"risk_impact": [RiskImpact(contributor=r.contributor, component=rc.name,
                                                           points=round(rc.points, 3))
                                                for rc in r.components if rc.points > 0]})
