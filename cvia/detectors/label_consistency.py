"""Cross-contributor label consistency: per-object label conflicts and contributor-level systematic anomalies.

Method
------
1. Every annotated object is described by rotation-tolerant crop features
   (:func:`cvia.detectors.features.features_from_crops`: shape invariants of a foreground mask, robust
   foreground colour, radial profile, size, fill ratio, edge density). Features are robustly standardised
   (median / floored MAD, clipped to ±``z_clip``) so no single feature dominates.
2. **Cross-contributor kNN.** For each object, its ``k`` nearest objects are searched *only among other
   contributors* (and never in the same duplicate group), so a coordinated source cannot vouch for its own
   labels. If at least ``min_agree`` of the ``k`` neighbours carry the *same* label and it differs from the
   object's label, the object is a **label conflict** ("7/7 nearest objects from other contributors are
   labelled vehicle; this object is labelled building"). Objects whose neighbourhood is unusually far away
   (mean neighbour distance above the ``atypical_quantile`` of all objects) are still reported but with lower
   confidence and an explicit note, because consensus from distant neighbours is weaker evidence (such
   objects are often altered — e.g. carry a stamped patch — or sit in out-of-distribution images).
   An isolated conflict is reported as *low* severity (annotation QA): with hand-crafted features a small
   rate of genuine look-alikes is expected even in clean data. It becomes *medium* when the contributor shows
   a significant systematic anomaly for the same class pair (below), and the repeated-pattern detector
   escalates conflicts that coincide with a trigger-like pattern.
3. **Systematic label anomaly (per contributor).** Conflicts of one contributor are grouped by
   ``(given label -> consensus label)``. For the dominant pair, the count is tested against the other
   contributors' rate of the same pair (per object carrying the given label) with a one-sided exact binomial
   test, Bonferroni-corrected for the ``C (C - 1)`` ordered class pairs (the dominant pair is selected after
   looking at the data; the uncorrected value is reported too). Random annotation noise spreads over pairs and
   contributors; deliberate relabelling (e.g. a backdoor's target relabel) concentrates in one pair of one
   source.

With a single contributor the check falls back to neighbours from the same source (excluding the same image
and duplicate group); this still finds isolated label errors but cannot detect systematic relabelling, and
the detector says so.

Limitations: consensus is only as good as the features; classes that are visually ambiguous at the given
resolution produce disagreements that are not errors. A conflict is a *candidate annotation error or
manipulation* for human review, not a proof.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field

import numpy as np

from cvia.core.dataset_model import Annotation
from cvia.core.findings import finding_id
from cvia.core.schemas import Evidence, Finding
from cvia.detectors.common import (
    Corpus,
    DetectorOutput,
    annotation_asset,
    contributor_asset,
    enrichment_test,
    fmt_p,
    image_asset,
    image_data,
    image_evidence,
    knn_search,
    m,
    make_finding,
    pct,
    robust_center_scale,
    significance,
    standardize,
    table_evidence,
)
from cvia.detectors.features import OBJECT_FEATURE_NAMES, crop_objects, features_from_crops

NAME = "label_consistency"


@dataclass(frozen=True)
class LabelParams:
    k: int = 7  # neighbours consulted per object
    min_agree: int = 6  # neighbours that must agree on one (different) label to flag a conflict
    z_clip: float = 5.0  # robust z-scores are clipped to ±z_clip
    atypical_quantile: float = 0.98  # mean neighbour distance above this quantile -> lower confidence + note
    systematic_min_count: int = 3  # a systematic anomaly needs at least this many conflicts in one pair ...
    systematic_max_p: float = 1e-3  # ... and a binomial enrichment p-value below this
    max_object_findings: int = 400  # cap on per-object findings (all conflicts are still counted)
    batch: int = 512  # objects per feature batch (bounded memory)

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass
class ObjectRow:
    obj: int
    image_index: int
    ann: Annotation
    contributor: str
    group: int


@dataclass
class LabelAnalysis:
    output: DetectorOutput
    objects: list[ObjectRow]
    Z: np.ndarray  # standardised features (n_objects, d)
    conflicts: dict[str, dict]  # ann_id -> {"consensus", "agree", "k", "finding_id", "obj"}
    contributor_stats: dict[str, dict]  # overall conflict-rate enrichment per contributor
    pair_stats: dict[str, dict]  # dominant (given -> consensus) pair enrichment per contributor
    systematic_findings: dict[str, str] = field(default_factory=dict)
    mode: str = "cross_contributor"
    by_ann: dict[str, int] = field(default_factory=dict)

    def nearest_clean_object(self, obj: int, label: str) -> int | None:
        """Closest object (feature space) with ``label`` from another contributor that is not in conflict."""
        if len(self.objects) == 0:
            return None
        me = self.objects[obj]
        cand = [o.obj for o in self.objects if o.ann.label == label and o.contributor != me.contributor
                and o.group != me.group and o.ann.ann_id not in self.conflicts]
        if not cand:
            return None
        ci = np.asarray(cand, np.int64)
        d = ((self.Z[ci] - self.Z[obj]) ** 2).sum(1)
        return int(ci[int(np.argmin(d))])


def _extract(corpus: Corpus, group_of: list[int], p: LabelParams) -> tuple[list[ObjectRow], np.ndarray]:
    rows: list[ObjectRow] = []
    feats: list[np.ndarray] = []
    pend_c, pend_r, pend_p = [], [], []
    pending = 0

    def flush() -> None:
        nonlocal pend_c, pend_r, pend_p, pending
        if pending:
            feats.append(features_from_crops(np.concatenate(pend_c), np.concatenate(pend_r), np.concatenate(pend_p)))
        pend_c, pend_r, pend_p, pending = [], [], [], 0

    for i, it in enumerate(corpus.items):
        if not it.ok or not it.record.annotations:
            continue
        anns = it.record.annotations
        crops, rects, ppc, valid = crop_objects(it.pixels, [corpus.to_working(i, a.bbox) for a in anns])  # type: ignore[arg-type]
        for a, v in zip(anns, valid):
            if v:
                rows.append(ObjectRow(len(rows), i, a, it.record.contributor, group_of[i]))
        if len(crops):
            pend_c.append(crops)
            pend_r.append(rects)
            pend_p.append(ppc)
            pending += len(crops)
        if pending >= p.batch:
            flush()
    flush()
    F = np.concatenate(feats) if feats else np.zeros((0, len(OBJECT_FEATURE_NAMES)), np.float32)
    return rows, F


def run_label_consistency(corpus: Corpus, group_of: list[int], params: LabelParams | None = None) -> LabelAnalysis:
    p = params or LabelParams()
    rows, F = _extract(corpus, group_of, p)
    n = len(rows)
    contributors = corpus.contributors
    mode = "cross_contributor" if len({r.contributor for r in rows}) >= 2 else "within_source_fallback"
    empty_stats = {c: enrichment_test(0, 0, 0, 0) for c in contributors}
    if n < p.k + 1:
        out = DetectorOutput(NAME, [], {"n_objects": n}, p.as_dict(), status="not_assessed",
                             notes=f"only {n} annotated objects could be described; at least {p.k + 1} are needed "
                                   "for a neighbourhood consensus")
        return LabelAnalysis(out, rows, np.zeros((n, len(OBJECT_FEATURE_NAMES)), np.float32), {}, empty_stats,
                             empty_stats, mode=mode)
    center, scale = robust_center_scale(F)
    Z = standardize(F, center, scale, p.z_clip)
    own = np.asarray([r.contributor for r in rows], dtype=object)
    own_code = np.unique(own.astype(str), return_inverse=True)[1].astype(np.int32)  # integer masks are fast
    grp = np.asarray([r.group for r in rows], np.int64)
    img = np.asarray([r.image_index for r in rows], np.int64)
    labels = np.asarray([r.ann.label for r in rows], dtype=object)

    if mode == "cross_contributor":
        def exclude(q: np.ndarray) -> np.ndarray:
            return (own_code[q][:, None] == own_code[None, :]) | (grp[q][:, None] == grp[None, :])
    else:
        def exclude(q: np.ndarray) -> np.ndarray:
            return (img[q][:, None] == img[None, :]) | (grp[q][:, None] == grp[None, :])

    idx, dist = knn_search(Z, Z, p.k, exclude=exclude)
    mean_d = np.where(np.isfinite(dist), dist, np.nan)
    mean_d = np.nanmean(np.where(idx >= 0, mean_d, np.nan), axis=1)
    finite = mean_d[np.isfinite(mean_d)]
    atyp_thr = float(np.quantile(finite, p.atypical_quantile)) if len(finite) else float("inf")

    conflicts: dict[str, dict] = {}
    n_atypical = 0
    for o in range(n):
        nb = idx[o][idx[o] >= 0]
        if len(nb) < p.k:
            continue
        cnt = Counter(labels[nb].tolist())
        top, agree = min(cnt.items(), key=lambda kv: (-kv[1], kv[0]))
        if agree >= p.min_agree and top != labels[o]:
            atypical = bool(not np.isfinite(mean_d[o]) or mean_d[o] > atyp_thr)
            n_atypical += int(atypical)
            conflicts[rows[o].ann.ann_id] = {"obj": o, "consensus": top, "agree": int(agree), "k": len(nb),
                                             "neighbours": nb.tolist(), "distances": dist[o][:len(nb)].tolist(),
                                             "atypical": atypical, "systematic": False}

    # ---- contributor statistics
    objs_per_c = Counter(own.tolist())
    conf_per_c = Counter(rows[v["obj"]].contributor for v in conflicts.values())
    total_objs, total_conf = n, len(conflicts)
    contributor_stats: dict[str, dict] = {}
    pair_stats: dict[str, dict] = {}
    pair_counts: dict[tuple[str, str, str], int] = defaultdict(int)  # (contributor, given, consensus)
    for v in conflicts.values():
        r = rows[v["obj"]]
        pair_counts[(r.contributor, r.ann.label, v["consensus"])] += 1
    given_per_c = Counter((r.contributor, r.ann.label) for r in rows)
    given_total = Counter(r.ann.label for r in rows)
    # the dominant pair is chosen after looking at the data: Bonferroni over every ordered class pair
    n_pairs = max(len(given_total) * (len(given_total) - 1), 1)
    for c in contributors:
        contributor_stats[c] = enrichment_test(conf_per_c[c], objs_per_c[c], total_conf - conf_per_c[c],
                                               total_objs - objs_per_c[c])
        mine = {(g, s): k for (cc, g, s), k in pair_counts.items() if cc == c}
        if not mine:
            pair_stats[c] = {**enrichment_test(0, objs_per_c[c], 0, total_objs - objs_per_c[c]), "given": None,
                             "consensus": None}
            continue
        best = None
        for (g, s), k in sorted(mine.items()):
            k_o = sum(v for (cc, gg, ss), v in pair_counts.items() if cc != c and gg == g and ss == s)
            n_c = given_per_c[(c, g)]
            n_o = given_total[g] - n_c
            st = {**enrichment_test(k, n_c, k_o, n_o), "given": g, "consensus": s}
            st["p_value_raw"] = st["p_value"]
            st["p_value"] = min(1.0, st["p_value"] * n_pairs)
            st["n_pairs_tested"] = n_pairs
            if best is None or (st["p_value_raw"], -st["count"]) < (best["p_value_raw"], -best["count"]):
                best = st
        pair_stats[c] = best  # type: ignore[assignment]

    findings: list[Finding] = []
    systematic: dict[str, str] = {}
    sys_findings: list[Finding] = []
    for c in contributors:
        st = pair_stats[c]
        if st.get("given") and st["count"] >= p.systematic_min_count and st["p_value"] < p.systematic_max_p \
                and mode == "cross_contributor":
            f = _systematic_finding(corpus, rows, conflicts, c, st, contributor_stats, p)
            sys_findings.append(f)
            systematic[c] = f.id
            for v in conflicts.values():
                r = rows[v["obj"]]
                if r.contributor == c and r.ann.label == st["given"] and v["consensus"] == st["consensus"]:
                    v["systematic"] = True
                    v["systematic_finding"] = f.id
    order = sorted(conflicts.items(),
                   key=lambda kv: (-kv[1]["agree"], corpus.items[rows[kv[1]["obj"]].image_index].record.image_id, kv[0]))
    for _ann_id, v in order[: p.max_object_findings]:
        f = _object_finding(corpus, rows, labels, v, mode, p)
        v["finding_id"] = f.id
        findings.append(f)
    findings.extend(sys_findings)

    stats = {"n_objects": n, "n_conflicts": len(conflicts), "n_conflicts_atypical": n_atypical,
             "atypical_distance_threshold": atyp_thr, "mode": mode,
             "conflicts_per_contributor": {c: int(conf_per_c[c]) for c in contributors},
             "objects_per_contributor": {c: int(objs_per_c[c]) for c in contributors},
             "feature_names": OBJECT_FEATURE_NAMES}
    notes = ("neighbours restricted to other contributors and other duplicate groups" if mode == "cross_contributor"
             else "single contributor: neighbours taken from the same source (other images); systematic "
                  "relabelling by one source cannot be detected in this mode")
    out = DetectorOutput(NAME, findings, stats, {**p.as_dict(), "mode": mode}, notes=notes)
    by_ann = {r.ann.ann_id: r.obj for r in rows}
    return LabelAnalysis(out, rows, Z, conflicts, contributor_stats, pair_stats, systematic, mode, by_ann)


def _object_finding(corpus: Corpus, rows: list[ObjectRow], labels: np.ndarray, v: dict, mode: str,
                    p: LabelParams) -> Finding:
    r = rows[v["obj"]]
    i = r.image_index
    rec = corpus.items[i].record
    src = "other contributors" if mode == "cross_contributor" else "other images of the same source"
    nb = v["neighbours"]
    nb_contrib = Counter(rows[j].contributor for j in nb)
    reason = (f"{v['agree']}/{v['k']} nearest objects from {src} are labelled '{v['consensus']}'; this object is "
              f"labelled '{r.ann.label}' by {r.contributor}. Similarity uses rotation-tolerant shape and colour "
              f"features of the object crop; the neighbours come from {len(nb_contrib)} contributor(s). A strong "
              "cross-source consensus against the submitted label may indicate an annotation error or a "
              "deliberate relabelling; it can also be a genuine look-alike, so the object should be reviewed.")
    rows_t = []
    for j, d in zip(nb, v["distances"]):
        rj = rows[j]
        rows_t.append([corpus.items[rj.image_index].record.image_id, rj.contributor, rj.ann.label, round(float(d), 3)])
    ev: list[Evidence] = [
        image_evidence(corpus, i, "Object with conflicting label", f"Submitted label '{r.ann.label}'",
                       highlight={r.ann.ann_id: f"labelled {r.ann.label}; cross-source consensus {v['consensus']}"}),
        table_evidence("Nearest objects from other sources", ["image", "contributor", "label", "feature distance"],
                       rows_t, "k nearest neighbours in standardised crop-feature space"),
    ]
    j0 = next((j for j in nb if rows[j].ann.label == v["consensus"]), None)
    if j0 is not None:
        rj = rows[j0]
        ev.append(Evidence(kind="image_pair", title=f"This object vs nearest '{v['consensus']}' from {rj.contributor}",
                           assets=[image_asset(corpus, i), image_asset(corpus, rj.image_index)],
                           data={"left": image_data(corpus, i, {r.ann.ann_id: f"labelled {r.ann.label}"}),
                                 "right": image_data(corpus, rj.image_index, {rj.ann.ann_id: f"labelled {rj.ann.label}"}),
                                 "caption": f"Left: {rec.contributor} labels it '{r.ann.label}'. Right: the most similar "
                                            f"object from another source, labelled '{rj.ann.label}'."}))
    conf = 0.45 + 0.4 * v["agree"] / v["k"]
    if v["atypical"]:
        conf -= 0.15
        reason += (" Note: this object is far from all cross-source objects (mean neighbour distance above the "
                   f"{int(100 * p.atypical_quantile)}th percentile), so the consensus is weaker evidence; an unusual "
                   "appearance can itself indicate an altered object.")
    if v["systematic"]:
        reason += (f" {r.contributor} shows a statistically significant systematic '{r.ann.label}' -> "
                   f"'{v['consensus']}' pattern (related finding), so this conflict is escalated to medium.")
    sev = "medium" if v["systematic"] else "low"
    meas = [m("neighbour_agreement", v["agree"], p.min_agree, ">=", unit=f"of {v['k']}",
              description=f"neighbours agreeing on '{v['consensus']}'"),
            m("consensus_label", v["consensus"]), m("submitted_label", r.ann.label),
            m("mean_neighbour_distance", float(np.mean(v["distances"])), description="standardised feature units"),
            m("atypical_neighbourhood", bool(v["atypical"]))]
    return make_finding(finding_id("dataset.label_conflict", r.ann.ann_id), "dataset.label_conflict",
                        f"Label '{r.ann.label}' contradicts cross-source consensus '{v['consensus']}'",
                        reason, [annotation_asset(corpus, i, r.ann), image_asset(corpus, i)], sev,
                        float(np.clip(conf, 0.2, 0.9)), meas, ev,
                        tags=["label_conflict", f"{r.ann.label}->{v['consensus']}"],
                        related=[v["systematic_finding"]] if v.get("systematic_finding") else [])


def _systematic_finding(corpus: Corpus, rows: list[ObjectRow], conflicts: dict[str, dict], c: str, st: dict,
                        overall: dict[str, dict], p: LabelParams) -> Finding:
    g, s = st["given"], st["consensus"]
    mine = [v for v in conflicts.values() if rows[v["obj"]].contributor == c and rows[v["obj"]].ann.label == g
            and v["consensus"] == s]
    reason = (f"{st['count']} of {c}'s {st['n']} objects labelled '{g}' look like '{s}' to the cross-source "
              f"consensus ({pct(st['rate'])}); for the other contributors the same confusion occurs in "
              f"{st['others_count']} of {st['others_n']} '{g}' objects ({pct(st['others_rate'])}). One-sided binomial "
              f"enrichment p = {fmt_p(st['p_value'])} after Bonferroni correction for the {st['n_pairs_tested']} "
              f"class pairs that could have been the dominant one (threshold {p.systematic_max_p:g}). A confusion "
              "concentrated "
              "in one source and one class pair is consistent with systematic or deliberate relabelling (e.g. the "
              "target relabel of a poisoning campaign) rather than random annotation noise.")
    tbl = [[k, v["n"], v["count"], round(100 * v["rate"], 2), fmt_p(v["p_value"])] for k, v in sorted(overall.items())]
    ev: list[Evidence] = [
        table_evidence("Label conflicts per contributor", ["contributor", "objects", "conflicts", "conflict %",
                                                           "enrichment p"], tbl),
        Evidence(kind="chart", title="Conflict rate by contributor",
                 data={"type": "bar", "labels": [t[0] for t in tbl], "values": [t[3] for t in tbl],
                       "threshold": None, "unit": "%"}),
    ]
    for v in mine[:3]:
        r = rows[v["obj"]]
        ev.append(image_evidence(corpus, r.image_index, f"Example: '{g}' that resembles '{s}'",
                                 highlight={r.ann.ann_id: f"labelled {g}; consensus {s} ({v['agree']}/{v['k']})"}))
    sev = "high" if st["p_value"] < 1e-6 else "medium"
    conf = float(np.clip(0.5 + 0.45 * significance(st["p_value"], 2.0, 8.0), 0.0, 0.95))
    assets = [contributor_asset(c)] + [annotation_asset(corpus, rows[v["obj"]].image_index, rows[v["obj"]].ann)
                                       for v in mine]
    meas = [m("pair_conflicts", st["count"], p.systematic_min_count, ">=", description=f"'{g}' objects resembling '{s}'"),
            m("pair_rate", st["rate"], description=f"share of {c}'s '{g}' objects"),
            m("others_pair_rate", st["others_rate"], description="same confusion in the other contributors"),
            m("enrichment_p_value", st["p_value"], p.systematic_max_p, "<",
              description=f"one-sided exact binomial, Bonferroni x{st['n_pairs_tested']} class pairs"),
            m("enrichment_p_value_raw", st["p_value_raw"], description="uncorrected")]
    return make_finding(finding_id("dataset.systematic_label_anomaly", c, g, s), "dataset.systematic_label_anomaly",
                        f"Systematic label anomaly in {c}: '{g}' objects that look like '{s}' ({st['count']})",
                        reason, assets, sev, conf, meas, ev, tags=["label_conflict", "systematic", f"{g}->{s}"])
