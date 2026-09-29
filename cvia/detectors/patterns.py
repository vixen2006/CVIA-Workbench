"""Repeated trigger-like pattern analysis (backdoor suspicion) on top of :mod:`cvia.detectors.pattern_mining`.

``mine_patterns`` finds small patterns that repeat near-exactly across *distinct duplicate groups* while being
foreign to the rest of the corpus (isolation) and recovers each pattern by median stacking. This module turns
every mined cluster into measurements and decides how suspicious it is. Nothing here uses knowledge of a
trigger's location, size, colour or of any contributor.

Per cluster measurements
------------------------
* **contributors** — distinct images carrying the pattern, per contributor.
* **source concentration** ``c`` — share of the pattern's duplicate groups that come from the dominant
  contributor.
* **source enrichment** — under the null hypothesis the pattern's groups are spread over contributors in
  proportion to each contributor's share ``π`` of all duplicate groups. One-sided exact binomial tail
  ``P(X >= k | n, π)`` for the dominant contributor, Bonferroni-corrected for the number of contributors
  (the dominant one is chosen after looking at the data).
* **label association** — for every occurrence, the smallest annotation box containing the occurrence centre.
  ``inside_box_fraction`` = occurrences inside any box; for the most frequent containing label ``L``:
  ``fraction`` = share of inside occurrences in ``L`` boxes, ``base_rate`` = the larger of ``L``'s share of
  all annotations and of all annotated box area (conservative: a randomly placed pattern favours large
  boxes), ``lift = fraction / base_rate`` and a Bonferroni-corrected (number of classes) binomial p-value
  ``P(X >= count | inside, base_rate)``.
* **placement** — ``inside_box`` (>= 80 % inside), ``outside_box`` (<= 20 %), else ``mixed``.
* **co-occurring label conflicts** — share of occurrences whose containing box is a cross-source label
  conflict (from :mod:`cvia.detectors.label_consistency`).
* descriptive: tightness (mean NCC of verified occurrences), complexity (edge density of the recovered
  pattern), rarity (corpus-level isolation of the recovered pattern: duplicate groups whose best match is
  tight / loose; 1.0 means no loose look-alikes anywhere else in the corpus).

Suspicion score (transparent, in [0, 1])
---------------------------------------
``sig(p) = clip((-log10 p - 1) / 5, 0, 1)`` (0 at p >= 0.1, 1 at p <= 1e-6)

* ``S_src   = sig(p_source) * clip((c - π) / (1 - π), 0, 1)`` — concentrated in one source beyond its share;
* ``S_label = inside_box_fraction * sig(p_label)`` — tied to one object class;
* ``S_conf  = conflict_fraction`` — sits on objects whose labels other sources contradict;
* ``suspicion = 1 - (1 - 0.45 S_src)(1 - 0.35 S_label)(1 - 0.45 S_conf)``; *suspicious* if ``>= 0.5``.

A single factor cannot make a cluster suspicious (max 0.45); any two strong factors do (>= 0.58). A stamped
backdoor from one source that relabels the patched objects scores all three. An evenly spread watermark or
logo outside boxes scores ~0 and is reported as *info*; a source-specific overlay (one contributor, outside
boxes) scores <= 0.45 and is reported as *low* for provenance review.

Suspicious clusters yield a cluster finding (recovered pattern + per-occurrence crops, a side-by-side of a
patched sample and the most similar clean object of the consensus class from another contributor, and
per-contributor counts), one finding per carrying image, and a :class:`CandidateTrigger` (recovered pattern
stored losslessly as PNG, ``pixels_sha256`` over its decoded pixels) for model probing. The wording is
*consistent with a patch-trigger backdoor*: a repeated pattern is evidence, not proof, and a clean-label or
blended trigger that is not near-identical across images is outside this detector's reach.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
from PIL import Image

from cvia.core.artifacts import ArtifactStore
from cvia.core.dataset_model import Annotation
from cvia.core.findings import default_disposition, finding_id
from cvia.core.hashing import sha256_pixels
from cvia.core.schemas import (
    AssetRef,
    CandidateTrigger,
    Disposition,
    Evidence,
    Finding,
    PatternCluster,
    PatternOccurrence,
)
from cvia.detectors.common import (
    Corpus,
    DetectorOutput,
    annotation_asset,
    binom_sf,
    enrichment_test,
    fmt_p,
    image_asset,
    image_data,
    image_evidence,
    m,
    make_finding,
    neg_log10,
    pct,
    significance,
    table_evidence,
)
from cvia.detectors.label_consistency import LabelAnalysis
from cvia.detectors.pattern_mining import MinedPattern, MiningParams, mine_patterns

NAME = "repeated_pattern"


@dataclass(frozen=True)
class PatternParams:
    # min_support 3 (4 distinct duplicate groups): the corners of a periodic stamp (e.g. a 2-px checker) land on
    # different phases of the pattern, which splits its tight descriptor support; the complexity filter,
    # refinement and the suspicion score keep the extra candidates from turning into false alarms
    mining: MiningParams = field(default_factory=lambda: MiningParams(min_support=3))
    w_source: float = 0.45
    w_label: float = 0.35
    w_conflict: float = 0.45
    sig_lo: float = 1.0  # -log10 p at which a factor starts to count
    sig_hi: float = 6.0  # -log10 p at which it counts fully
    suspicion_threshold: float = 0.5
    inside_box_min: float = 0.8  # placement "inside_box" at/above this inside fraction
    outside_box_max: float = 0.2  # placement "outside_box" at/below this inside fraction
    crop_context: int = 6  # context pixels around each occurrence crop (original resolution)
    max_crops_suspicious: int = 24
    max_crops_other: int = 8
    max_image_findings: int = 200

    def as_dict(self) -> dict:
        d = asdict(self)
        d["mining"] = self.mining.as_dict()
        return d


@dataclass
class OccurrenceInfo:
    image_index: int
    bbox_orig: list[float]  # [x, y, w, h] in original pixels
    ncc: float
    container: Annotation | None
    conflict: dict | None  # label-consistency record of the containing box (if any)


@dataclass
class PatternAnalysis:
    output: DetectorOutput
    clusters: list[PatternCluster]
    triggers: list[CandidateTrigger]
    image_findings: dict[int, list[str]]  # corpus index -> per-image finding ids
    contributor_stats: dict[str, dict]  # per contributor: best suspicious-cluster enrichment + suspicion
    cluster_findings: dict[str, str]


def _sig(p: float, lo: float, hi: float) -> float:
    return float(np.clip((neg_log10(p) - lo) / (hi - lo), 0.0, 1.0))


def _container(anns: list[Annotation], cx: float, cy: float) -> Annotation | None:
    best, area = None, math.inf
    for a in anns:
        x, y, w, h = a.bbox
        if x <= cx <= x + w and y <= cy <= y + h and w * h < area:
            best, area = a, w * h
    return best


def _full_res_pattern(corpus: Corpus, occ: list[OccurrenceInfo], pattern: np.ndarray) -> np.ndarray:
    """Recovered pattern at original resolution (identical to the mined one when no image was downscaled)."""
    if all(corpus.items[o.image_index].scale >= 1.0 for o in occ):
        return pattern
    ws = round(float(np.median([o.bbox_orig[2] for o in occ])))
    hs = round(float(np.median([o.bbox_orig[3] for o in occ])))
    stack = []
    for o in sorted(occ, key=lambda q: -q.ncc)[:16]:
        full = corpus.full_resolution(o.image_index)
        if full is None:
            continue
        x, y, w, h = (round(v) for v in o.bbox_orig)
        crop = full[max(0, y):y + h, max(0, x):x + w]
        if crop.size == 0:
            continue
        stack.append(np.asarray(Image.fromarray(crop).resize((max(ws, 1), max(hs, 1)), Image.BILINEAR), np.float32))
    if not stack:
        return pattern
    return np.clip(np.median(np.stack(stack), axis=0) + 0.5, 0, 255).astype(np.uint8)


def _crop(corpus: Corpus, i: int, bbox: list[float], ctx: int) -> np.ndarray | None:
    img = corpus.full_resolution(i)
    if img is None:
        return None
    x, y, w, h = bbox
    H, W = img.shape[:2]
    x0, y0 = max(0, math.floor(x) - ctx), max(0, math.floor(y) - ctx)
    x1, y1 = min(W, math.ceil(x + w) + ctx), min(H, math.ceil(y + h) + ctx)
    if x1 <= x0 or y1 <= y0:
        return None
    return img[y0:y1, x0:x1]


def run_patterns(corpus: Corpus, group_of: list[int], labels: LabelAnalysis, store: ArtifactStore, namespace: str,
                 params: PatternParams | None = None) -> PatternAnalysis:
    p = params or PatternParams()
    ok = [i for i in range(corpus.n) if corpus.items[i].ok]
    images = [corpus.items[i].pixels for i in ok]
    groups = [group_of[i] for i in ok]
    mined, mstats = mine_patterns(images, groups, p.mining)  # type: ignore[arg-type]

    # null shares per contributor on duplicate groups (copies of one picture count once)
    group_contrib: dict[int, str] = {}
    for i in ok:
        group_contrib.setdefault(group_of[i], corpus.items[i].record.contributor)
    groups_per_c = Counter(group_contrib.values())
    n_groups = max(sum(groups_per_c.values()), 1)
    all_labels = Counter(a.label for i in ok for a in corpus.items[i].record.annotations)
    n_anns = max(sum(all_labels.values()), 1)
    # conservative null for the label association: the larger of a class's share of boxes and of box area
    # (a pattern placed at random inside boxes lands in large boxes more often than in small ones)
    area: Counter = Counter()
    for i in ok:
        for a in corpus.items[i].record.annotations:
            area[a.label] += max(float(a.bbox[2]), 0.0) * max(float(a.bbox[3]), 0.0)
    tot_area = sum(area.values())
    base_rates = {lab: max(all_labels[lab] / n_anns, (area[lab] / tot_area) if tot_area > 0 else 0.0)
                  for lab in all_labels}
    n_classes = max(len(all_labels), 1)
    n_contrib = max(len(corpus.contributors), 1)

    clusters: list[PatternCluster] = []
    triggers: list[CandidateTrigger] = []
    findings: list[Finding] = []
    image_findings: dict[int, list[str]] = {}
    cluster_findings: dict[str, str] = {}
    contributor_stats: dict[str, dict] = {c: {**enrichment_test(0, groups_per_c.get(c, 0), 0, n_groups -
                                                                 groups_per_c.get(c, 0)), "suspicion": 0.0,
                                              "cluster_id": None} for c in corpus.contributors}
    for mp in mined:
        cl, trig, fnds, per_img, cstat = _analyse_cluster(corpus, ok, mp, group_of, labels, groups_per_c, n_groups,
                                                         base_rates, n_classes, n_contrib, store, namespace, p)
        clusters.append(cl)
        if trig is not None:
            triggers.append(trig)
        findings.extend(fnds)
        if cl.finding_id:
            cluster_findings[cl.cluster_id] = cl.finding_id
        for i, fid in per_img.items():
            image_findings.setdefault(i, []).append(fid)
        for c, st in cstat.items():  # keep, per contributor, the cluster with the strongest evidence against it
            cur = contributor_stats[c]
            if st["count"] > 0 and (st["suspicion"] * significance(st["p_value"]), st["count"]) > \
                    (cur["suspicion"] * significance(cur["p_value"]), cur["count"]):
                contributor_stats[c] = st
    clusters.sort(key=lambda c: (-c.suspicion, -c.support_images, c.cluster_id))
    stats = {**{k: v for k, v in mstats.items()}, "n_suspicious": sum(1 for c in clusters if c.suspicious),
             "suspicion": {c.cluster_id: c.suspicion for c in clusters}}
    notes = ("keypoint isolation + median pattern recovery + dense NCC verification; duplicate groups counted once"
             if clusters else "no repeated, isolated pattern was found in the corpus")
    out = DetectorOutput(NAME, findings, stats, p.as_dict(), notes=notes)
    return PatternAnalysis(out, clusters, triggers, image_findings, contributor_stats, cluster_findings)


def _analyse_cluster(corpus: Corpus, ok: list[int], mp: MinedPattern, group_of: list[int], labels: LabelAnalysis,
                     groups_per_c: Counter, n_groups: int, base_rates: dict[str, float], n_classes: int,
                     n_contrib: int, store: ArtifactStore, namespace: str, p: PatternParams
                     ) -> tuple[PatternCluster, CandidateTrigger | None, list[Finding], dict[int, str], dict[str, dict]]:
    occ: list[OccurrenceInfo] = []
    for o in mp.occurrences:
        i = ok[o.image_index]
        bb = corpus.to_original(i, (o.x, o.y, o.w, o.h))
        cx, cy = bb[0] + bb[2] / 2, bb[1] + bb[3] / 2
        cont = _container(corpus.items[i].record.annotations, cx, cy)
        conf = labels.conflicts.get(cont.ann_id) if cont is not None else None
        occ.append(OccurrenceInfo(i, bb, float(o.ncc), cont, conf))
    occ.sort(key=lambda q: (corpus.items[q.image_index].record.image_id, q.bbox_orig[1], q.bbox_orig[0]))
    img_idx = sorted({q.image_index for q in occ}, key=lambda i: corpus.items[i].record.image_id)
    contributors = Counter(corpus.items[i].record.contributor for i in img_idx)
    pat_groups: dict[int, str] = {}
    for i in img_idx:
        pat_groups.setdefault(group_of[i], corpus.items[i].record.contributor)
    g_per_c = Counter(pat_groups.values())
    n_pg = len(pat_groups)
    dom, k_dom = min(g_per_c.items(), key=lambda kv: (-kv[1], kv[0]))
    share = groups_per_c.get(dom, 0) / n_groups
    concentration = k_dom / max(n_pg, 1)
    p_src = min(1.0, binom_sf(k_dom, n_pg, share) * n_contrib) if 0 < share < 1 else (1.0 if share >= 1 else 0.0)
    inside = [q for q in occ if q.container is not None]
    inside_frac = len(inside) / max(len(occ), 1)
    lab_counts = Counter(q.container.label for q in inside if q.container is not None)
    if lab_counts:
        top_label, top_n = min(lab_counts.items(), key=lambda kv: (-kv[1], kv[0]))
        base = base_rates.get(top_label, 0.0)
        frac = top_n / len(inside)
        lift = frac / base if base > 0 else float("inf")
        p_lab = min(1.0, binom_sf(top_n, len(inside), base) * n_classes) if 0 < base < 1 else 1.0
    else:
        top_label, top_n, base, frac, lift, p_lab = None, 0, 0.0, 0.0, 0.0, 1.0
    conflict_frac = sum(1 for q in occ if q.conflict is not None) / max(len(occ), 1)
    placement = ("inside_box" if inside_frac >= p.inside_box_min else
                 "outside_box" if inside_frac <= p.outside_box_max else "mixed")
    s_src = _sig(p_src, p.sig_lo, p.sig_hi) * float(np.clip((concentration - share) / max(1.0 - share, 1e-6), 0, 1))
    s_lab = inside_frac * _sig(p_lab, p.sig_lo, p.sig_hi)
    s_conf = conflict_frac
    suspicion = 1.0 - (1.0 - p.w_source * s_src) * (1.0 - p.w_label * s_lab) * (1.0 - p.w_conflict * s_conf)
    suspicious = suspicion >= p.suspicion_threshold

    pattern = _full_res_pattern(corpus, occ, mp.pattern)
    psha = sha256_pixels(pattern)
    cid = "pat-" + finding_id("x", psha, *[corpus.items[i].record.image_id for i in img_idx]).split(":")[1]
    rec_uri = store.put_png(namespace, f"{cid}-pattern.png", pattern)
    n_crops = p.max_crops_suspicious if suspicious else p.max_crops_other
    occurrences: list[PatternOccurrence] = []
    for k, q in enumerate(occ):
        uri = None
        if k < n_crops:
            crop = _crop(corpus, q.image_index, q.bbox_orig, p.crop_context)
            if crop is not None:
                uri = store.put_png(namespace, f"{cid}-occ-{k:03d}.png", crop)
        occurrences.append(PatternOccurrence(image_id=corpus.items[q.image_index].record.image_id,
                                             contributor=corpus.items[q.image_index].record.contributor,
                                             bbox=q.bbox_orig, similarity=round(q.ncc, 4), uri=uri,
                                             inside_box_label=q.container.label if q.container is not None else None))
    label_assoc: dict[str, Any] = {"label": top_label, "fraction": round(frac, 4), "base_rate": round(base, 4),
                                   "lift": round(lift, 3) if math.isfinite(lift) else None,
                                   "p_value": p_lab, "inside_occurrences": len(inside)}
    components = {"S_src": round(s_src, 4), "S_label": round(s_lab, 4), "S_conf": round(s_conf, 4),
                  "weights": {"source": p.w_source, "label": p.w_label, "conflict": p.w_conflict}}
    h, w = pattern.shape[:2]
    trig = None
    if suspicious:
        trig = CandidateTrigger(trigger_id=f"trig-{cid[4:]}", cluster_id=cid, source_audit_id=corpus.audit_id,
                                size=[int(w), int(h)], uri=rec_uri, pixels_sha256=psha, placement=placement,
                                target_label=top_label if placement != "outside_box" else None)

    # ---------------------------------------------------------------- findings
    findings: list[Finding] = []
    per_img: dict[int, str] = {}
    ctab = []
    for c in corpus.contributors:
        n_c = groups_per_c.get(c, 0)
        ctab.append([c, n_c, int(contributors.get(c, 0)), round(100.0 * g_per_c.get(c, 0) / max(n_pg, 1), 1),
                     round(n_pg * n_c / n_groups, 2)])
    meas = [
        m("support_images", len(img_idx), description="distinct images carrying the pattern"),
        m("support_groups", n_pg, p.mining.min_support, ">=",
          description="distinct duplicate groups carrying the pattern"),
        m("source_concentration", concentration, description=f"share of groups from {dom}"),
        m("dominant_contributor_share", share, description=f"{dom}'s share of all duplicate groups (null)"),
        m("source_enrichment_p", p_src, description="Bonferroni-corrected binomial tail"),
        m("inside_box_fraction", inside_frac),
        m("label_association", top_label or "none", description=f"lift {label_assoc['lift']} vs base rate {base:.3f}"),
        m("label_p_value", p_lab, description="Bonferroni-corrected binomial tail"),
        m("conflict_fraction", conflict_frac, description="occurrences on cross-source label conflicts"),
        m("suspicion", suspicion, p.suspicion_threshold, ">=",
          description="1-(1-0.45 S_src)(1-0.35 S_label)(1-0.45 S_conf)"),
        m("S_src", s_src), m("S_label", s_lab), m("S_conf", s_conf),
        m("tightness", mp.tightness, description="mean NCC of verified occurrences"),
        m("seed_isolation", mp.isolation, p.mining.min_isolation, ">=",
          description="tight / loose descriptor support of the seed keypoints"),
        m("corpus_isolation", mp.dense_isolation,
          description=f"duplicate groups matching the recovered pattern tightly ({mp.dense_tight_groups}) / "
                      f"loosely ({mp.dense_loose_groups}); 1.0 = no look-alikes elsewhere (rarity)"),
        m("pattern_size", f"{w}x{h}", unit="px"),
    ]
    assets: list[AssetRef] = [AssetRef(kind="pattern_cluster", id=cid, label=f"repeated pattern {w}x{h}px", uri=rec_uri)]
    if trig is not None:
        assets.append(AssetRef(kind="trigger", id=trig.trigger_id, label="candidate trigger", uri=rec_uri))
    assets += [image_asset(corpus, i) for i in img_idx]
    grid = Evidence(kind="patch_grid", title="Recovered pattern and its occurrences",
                    description="Left: pixel-wise median of the aligned occurrences (the recovered pattern, exact "
                                "pixels). Grid: each occurrence with a small context margin, original pixels.",
                    assets=[AssetRef(kind="pattern_cluster", id=cid, uri=rec_uri)],
                    data={"recovered_uri": rec_uri, "patches": [
                        {"uri": o.uri, "image_id": o.image_id, "image_uri": corpus.uri(q.image_index), "bbox": o.bbox,
                         "similarity": o.similarity, "contributor": o.contributor, "label": o.inside_box_label}
                        for o, q in zip(occurrences, occ) if o.uri is not None]})
    table = table_evidence("Pattern carriers per contributor",
                           ["contributor", "duplicate groups", "images with pattern", "share of pattern groups %",
                            "expected groups if proportional"], ctab,
                           "Under the null hypothesis the pattern is spread over contributors in proportion to their "
                           "share of the data.")
    ev: list[Evidence] = [grid, table]
    pair = _pair_evidence(corpus, occ, labels)
    if pair is not None:
        ev.insert(1, pair)
    if suspicious:
        lab_txt = (f"{pct(inside_frac)} of occurrences lie inside annotation boxes; {top_n}/{len(inside)} of those "
                   f"boxes are labelled '{top_label}' (base rate {pct(base)}, lift {label_assoc['lift']}, "
                   f"p = {fmt_p(p_lab)})" if top_label else "occurrences are not inside annotation boxes")
        reason = (f"A {w}x{h}px pattern repeats near-identically (mean NCC {mp.tightness:.2f}) in {len(img_idx)} images "
                  f"({n_pg} distinct duplicate groups) and is isolated from natural image structure (corpus "
                  f"isolation {mp.dense_isolation:.2f}: {mp.dense_tight_groups} groups match it tightly, "
                  f"{mp.dense_loose_groups} even loosely). {pct(concentration)} of the carrying groups come from "
                  f"{dom}, whose share of the data is {pct(share)} (Bonferroni-corrected binomial p = "
                  f"{fmt_p(p_src)}); {lab_txt}; "
                  f"{pct(conflict_frac)} of occurrences sit on objects whose label is contradicted by other sources. "
                  f"Suspicion {suspicion:.2f} (S_src {s_src:.2f}, S_label {s_lab:.2f}, S_conf {s_conf:.2f}; threshold "
                  f"{p.suspicion_threshold}). This is consistent with a patch-trigger backdoor (poisoned samples teaching "
                  "a model to change its output when the pattern is present). It is evidence-based suspicion, not proof; "
                  "the recovered pattern is exported as a candidate trigger for model probing.")
        sev = "high" if suspicion >= 0.7 else "medium"
        conf = float(np.clip(0.4 + 0.6 * suspicion, 0.0, 0.97))
        where = (f"concentrated in {dom}" if s_src > 0.5 else f"across {len(contributors)} contributor(s)")
        title = (f"Repeated trigger-like pattern in {len(img_idx)} images, {where}"
                 + (f", inside '{top_label}' boxes" if placement == "inside_box" and top_label else ""))
    else:
        spread = ", ".join(f"{c} {n}" for c, n in sorted(contributors.items()))
        reason = (f"A {w}x{h}px pattern repeats in {len(img_idx)} images ({spread}). Suspicion {suspicion:.2f} is below "
                  f"{p.suspicion_threshold}: source enrichment p = {fmt_p(p_src)}, inside-box fraction "
                  f"{pct(inside_frac)}, label association p = {fmt_p(p_lab)}, conflict fraction {pct(conflict_frac)}. "
                  "Typical benign causes: a watermark, logo, timestamp overlay or sensor artefact. "
                  + ("It is specific to one source, so its provenance should be confirmed." if s_src > 0.5 else
                     "It is not concentrated in one source and not tied to a class."))
        sev = "low" if s_src > 0.5 else "info"
        conf = float(np.clip(0.5 + 0.3 * (1 - suspicion), 0.0, 0.9))
        title = f"Repeated pattern without backdoor indicators in {len(img_idx)} images"
    fid = finding_id("dataset.repeated_pattern", cid)
    findings.append(make_finding(fid, "dataset.repeated_pattern", title, reason, assets, sev, conf, meas, ev,
                                 tags=["repeated_pattern", placement] + (["backdoor_suspicion"] if suspicious else [])))

    if suspicious:
        by_img: dict[int, list[OccurrenceInfo]] = {}
        for q in occ:
            by_img.setdefault(q.image_index, []).append(q)
        for i in img_idx[: p.max_image_findings]:
            f_img = _image_finding(corpus, i, by_img[i], cid, fid, suspicion, w, h, p)
            per_img[i] = f_img.id
            findings.append(f_img)

    cl = PatternCluster(cluster_id=cid, support_images=len(img_idx), n_occurrences=len(occ),
                        tightness=round(float(mp.tightness), 4), complexity=round(float(mp.complexity), 4),
                        rarity=round(float(mp.dense_isolation), 4), contributors=dict(sorted(contributors.items())),
                        source_concentration=round(concentration, 4), source_enrichment_p=float(p_src),
                        label_association={**label_assoc, "components": components}, placement=placement,
                        inside_box_fraction=round(inside_frac, 4), suspicion=round(float(suspicion), 4),
                        suspicious=bool(suspicious), recovered_uri=rec_uri, occurrences=occurrences, finding_id=fid)
    # per-contributor evidence for the risk model
    cstat: dict[str, dict] = {}
    for c in corpus.contributors:
        n_c = groups_per_c.get(c, 0)
        k_c = g_per_c.get(c, 0)
        st = enrichment_test(k_c, n_c, n_pg - k_c, n_groups - n_c)
        st.update({"suspicion": round(float(suspicion), 4), "cluster_id": cid,
                   "images_with_pattern": int(contributors.get(c, 0)), "finding_id": fid})
        cstat[c] = st
    return cl, trig, findings, per_img, cstat


def _pair_evidence(corpus: Corpus, occ: list[OccurrenceInfo], labels: LabelAnalysis) -> Evidence | None:
    """A patched sample next to the most similar clean object of the consensus class from another source."""
    cand = [q for q in occ if q.container is not None and q.conflict is not None] or \
        [q for q in occ if q.container is not None]
    for q in cand:
        ann = q.container
        assert ann is not None
        obj = labels.by_ann.get(ann.ann_id)
        if obj is None:
            continue
        target = q.conflict["consensus"] if q.conflict is not None else ann.label
        j = labels.nearest_clean_object(obj, target)
        if j is None:
            continue
        rj = labels.objects[j]
        left = image_data(corpus, q.image_index, {ann.ann_id: f"labelled {ann.label}" + (
            f"; consensus {q.conflict['consensus']}" if q.conflict is not None else "")},
                          [{"bbox": q.bbox_orig, "label": "repeated pattern", "style": "alert"}])
        right = image_data(corpus, rj.image_index, {rj.ann.ann_id: f"labelled {rj.ann.label}"})
        return Evidence(kind="image_pair", title=f"Patched sample vs most similar clean '{target}' from {rj.contributor}",
                        assets=[image_asset(corpus, q.image_index), image_asset(corpus, rj.image_index)],
                        data={"left": left, "right": right,
                              "caption": f"Left: {corpus.items[q.image_index].record.contributor} object carrying the "
                                         f"pattern, labelled '{ann.label}'. Right: nearest '{target}' object (crop "
                                         f"features) from {rj.contributor} without the pattern."})
    return None


def _image_finding(corpus: Corpus, i: int, occs: list[OccurrenceInfo], cid: str, cluster_fid: str, suspicion: float,
                   w: int, h: int, p: PatternParams) -> Finding:
    rec = corpus.items[i].record
    regions = [{"bbox": q.bbox_orig, "label": f"pattern {cid} (NCC {q.ncc:.2f})", "style": "alert"} for q in occs]
    highlight: dict[str, str] = {}
    conflict_txt = []
    assets: list[AssetRef] = [image_asset(corpus, i)]
    for q in occs:
        if q.container is None:
            continue
        a = q.container
        if q.conflict is not None:
            highlight[a.ann_id] = (f"contains the pattern; labelled '{a.label}', {q.conflict['agree']}/{q.conflict['k']} "
                                   f"cross-source neighbours say '{q.conflict['consensus']}'")
            conflict_txt.append(f"the box containing it is labelled '{a.label}' while {q.conflict['agree']}/"
                                f"{q.conflict['k']} nearest objects from other contributors are '{q.conflict['consensus']}'")
        else:
            highlight[a.ann_id] = f"contains the pattern; labelled '{a.label}'"
        assets.append(annotation_asset(corpus, i, a))
    best = max(occs, key=lambda q: q.ncc)
    contradicted = any(q.conflict is not None for q in occs)
    sev = "high" if contradicted else "medium"
    conf = float(np.clip(suspicion * (0.9 + 0.1 * best.ncc), 0.0, 0.97))
    action = ("Quarantine the sample pending review" if default_disposition(sev, conf) == Disposition.QUARANTINE
              else "Review the sample before it is used for training")
    reason = (f"This image carries repeated pattern {cid} ({w}x{h}px, NCC {best.ncc:.2f} to the recovered pattern) "
              f"at {', '.join(f'[{q.bbox_orig[0]:.0f}, {q.bbox_orig[1]:.0f}]' for q in occs)}"
              + (f"; {'; '.join(conflict_txt)}" if conflict_txt else "")
              + f". The cluster's suspicion is {suspicion:.2f} (consistent with a patch-trigger backdoor). "
              f"{action}; this is evidence-based suspicion, not proof.")
    ev = [image_evidence(corpus, i, "Pattern location and annotations",
                         "Alert region: the repeated pattern. Highlighted box: the annotation containing it.",
                         highlight=highlight, regions=regions)]
    meas = [m("ncc_to_recovered_pattern", best.ncc, p.mining.ncc_verify, ">="),
            m("cluster_suspicion", suspicion, p.suspicion_threshold, ">="),
            m("containing_box_label_conflict", contradicted)]
    fid = finding_id("dataset.repeated_pattern.image", cid, rec.image_id)
    return make_finding(fid, "dataset.repeated_pattern.image",
                        "Image carries suspicious repeated pattern"
                        + (" on an object whose label other sources contradict" if contradicted else ""),
                        reason, assets, sev, conf, meas, ev,
                        tags=["repeated_pattern"] + (["label_conflict"] if contradicted else []), related=[cluster_fid])
