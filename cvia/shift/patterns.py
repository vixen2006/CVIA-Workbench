"""Repeated localised patterns that are *novel with respect to the declared clean reference*.

Purpose: a patch-trigger insertion (the same small digital pattern stamped into a share of the frames of an
incoming batch) barely moves global image statistics, so the distribution score cannot see it. It is visible
as a *repeated, isolated* local pattern that the reference never contains.

Method (the keypoint/descriptor primitives and thresholds are those of
:mod:`cvia.detectors.pattern_mining`, so both analyses see patterns the same way):

1. **Descriptors.** Shi-Tomasi keypoints and mean/contrast-normalised 7x7 colour patches
   (``pattern_mining.keypoints`` / ``descriptors``); the dot product of two descriptors is their normalised
   cross-correlation (NCC).
2. **Isolation within the batch.** For every descriptor, the number of *other duplicate groups* (near-duplicate
   frames count once) holding a tight match (NCC >= ``tau_hi``) and a loose match (NCC >= ``tau_lo``).
   Natural structure forms a continuum (``tight << loose``); a stamped digital pattern is a near-exact repeat
   that is otherwise foreign (``tight / loose`` close to 1). Seeds need isolation >= 0.85 (measured on the
   bundled data: natural repeated texture that is also new relative to the reference — e.g. tree crowns on
   snow — stayed below 0.80; the stamped pattern reached 1.0).
3. **Novelty against the reference.** For every candidate seed, the share of reference images holding a loose
   match. Structures that the clean reference also contains (tree crowns, roof corners, tank rims) are
   discarded *before* any expensive work — this keeps the cost bounded on hazy, noisy or new-terrain batches,
   where natural textures repeat.
4. **Recovery.** Seeds are clustered; 21x21 windows around the member keypoints are aligned (+-2 px), and the
   pixel-wise median / MAD separates the consistent pattern from the varying background (Otsu split of the
   MAD, rectangle grown from the centre).
5. **Dense verification** of the recovered template in every batch image (FFT NCC via
   ``pattern_mining.ncc_map``, vectorised non-maximum suppression, a cap on occurrences per image) and
   **reference prevalence**: the share of reference images whose best NCC reaches the same threshold.
   Prevalence is searched lazily by the assessor, largest cluster first, and a scan stops once a cluster is
   clearly common in the reference (dense NCC over the reference is the dominant cost).

A cluster is *novel* when its reference prevalence is at most ``max(1 image, novelty_ratio x batch
support)``. The shift indicator is the batch support fraction of the largest novel cluster.

Shared view: when the frames show one scene (content coherence above its reference threshold with a shared
layout fraction >= 0.1, see :mod:`cvia.shift.indicators`), every static scene structure repeats at the same
position in every frame. A
novel pattern whose best occurrences sit at one position (:func:`position_locked_share` >= 0.8) in such a batch
is attributed to static scene structure and not counted; a trigger stamped at a *fixed* position into frames
of one view is therefore not detected (documented blind spot). Near-duplicate frames count once throughout.

Why not ``pattern_mining.mine_patterns`` directly: that detector serves the dataset audit, where contributor
concentration and label association separate natural repetition from an inserted pattern, so it accepts
seeds from isolation 0.65 and has no notion of a reference. An incoming batch has neither contributor nor
label context. Measured on the bundled data (current ``mine_patterns``, default ``MiningParams``): no cluster on
the reference or on the nominal, haze, low-light, sensor and perturbation batches; the stamped trigger in
19 of the 21 stamped frames of the patch batch (no false carrier); but also a natural 17x14 px structure in
63 of 64 frames of the new-terrain (snow) batch (259 occurrences, corpus isolation 0.84), which as a shift
indicator would be a false manipulation alarm. The search here therefore requires near-exact repeats
(isolation >= 0.85) and novelty with respect to the declared reference, measured before the expensive
recovery and again densely afterwards (a complete 64-frame shift assessment, this search included, took
1-3 s on the 8-core development machine once the reference was calibrated). The underlying principle and
primitives are the same as the dataset detector's.

Limits: targets *opaque, high-contrast* repeated patterns of roughly 4-21 px at the working resolution.
Blended / low-opacity triggers, patterns that vary per frame (warped, scaled, colour-jittered), semantic
triggers (a real object used as trigger) and patterns that also occur in the reference are not detected by
this indicator. Benign overlays that are new relative to the reference (watermarks, HUD symbology, burnt-in
timestamps, lens contamination) are detected and must be dismissed by review.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from cvia.detectors.pattern_mining import MiningParams, descriptors, edge_density, keypoints, ncc_map

__all__ = [
    "DescriptorSet",
    "NovelPattern",
    "PatternOccurrence",
    "PatternSearchParams",
    "allowed_reference_hits",
    "describe",
    "find_repeated_patterns",
    "measure_reference_prevalence",
    "peaks",
    "position_locked_share",
]


@dataclass(frozen=True)
class PatternSearchParams:
    """Settings of the novel-pattern search (descriptor settings come from ``MiningParams``)."""

    mining: MiningParams = field(default_factory=MiningParams)
    # near-exact repeats only: stricter than the dataset detector's 0.65, because here there is no
    # contributor / label context to separate natural repeated texture from an inserted pattern
    min_isolation: float = 0.85
    seed_max_reference_fraction: float = 0.10  # seed discarded if >10 % of reference images loosely match it
    novelty_ratio: float = 0.10  # final: reference prevalence <= max(1 image, 10 % of batch support)
    max_clusters: int = 4
    max_seed_trials: int = 256  # unassigned seeds tried (strongest first) before the search stops (CPU bound)
    max_occurrences_per_image: int = 3
    align_radius: int = 2

    def as_dict(self) -> dict:
        d = {k: v for k, v in self.__dict__.items() if k != "mining"}
        d["mining"] = self.mining.as_dict()
        return d


@dataclass
class DescriptorSet:
    """Keypoint descriptors of a set of images (sorted by duplicate group for distinct-group counting)."""

    desc: np.ndarray  # (D, dim) float32, unit norm
    owner: np.ndarray  # (D,) image index
    loc: np.ndarray  # (D, 2) keypoint (y, x)
    group: np.ndarray  # (D,) duplicate group of the owner
    starts: np.ndarray  # start offsets of each group run in the sorted order
    n_images: int
    n_groups: int


@dataclass
class PatternOccurrence:
    image_index: int
    x: int
    y: int
    w: int
    h: int
    ncc: float


@dataclass
class NovelPattern:
    template: np.ndarray  # (h, w, 3) uint8 recovered median pattern
    occurrences: list[PatternOccurrence]
    support_images: int
    support_groups: int
    support_fraction: float  # support_groups / n_groups of the searched set
    seed_support: int  # distinct groups tightly matching the seed descriptor
    isolation: float
    reference_seed_fraction: float  # share of reference images loosely matching the seed descriptor
    reference_hits: int | None = None  # reference images whose best dense NCC >= ncc_verify
    reference_prevalence: float | None = None
    reference_scanned: int | None = None  # reference images searched (a scan stops once the pattern is common)
    complexity: float = 0.0
    tightness: float = 0.0
    novel: bool = False

    def image_set(self) -> set[int]:
        return {o.image_index for o in self.occurrences}


# ---------------------------------------------------------------------------------------------- descriptors


def describe(images: list[np.ndarray], groups: list[int] | None, p: MiningParams) -> DescriptorSet:
    descs, owners, locs = [], [], []
    for i, im in enumerate(images):
        k = keypoints(im, p)
        d, ok = descriptors(im, k, p)
        descs.append(d[ok])
        owners.append(np.full(int(ok.sum()), i, np.int64))
        locs.append(k[ok])
    dim = p.patch * p.patch * 3
    D = np.concatenate(descs) if descs else np.zeros((0, dim), np.float32)
    O = np.concatenate(owners) if owners else np.zeros(0, np.int64)
    L = np.concatenate(locs) if locs else np.zeros((0, 2), np.int32)
    g_arr = np.asarray(groups if groups is not None else list(range(len(images))), np.int64)
    G = g_arr[O] if len(O) else np.zeros(0, np.int64)
    order = np.argsort(G, kind="stable")
    D, O, L, G = D[order], O[order], L[order], G[order]
    starts = np.r_[0, np.nonzero(np.diff(G))[0] + 1] if len(G) else np.zeros(0, np.int64)
    return DescriptorSet(D.astype(np.float32), O, L, G, starts.astype(np.int64), len(images),
                         len(np.unique(g_arr)) if len(images) else 0)


def _distinct_support(q: np.ndarray, ds: DescriptorSet, taus: tuple[float, ...],
                      chunk_elems: int = 4_000_000) -> list[np.ndarray]:
    """Per query descriptor and threshold: number of distinct groups of ``ds`` holding a match with NCC >= tau.

    One similarity block per chunk serves every threshold (the similarity product dominates the cost).
    """
    out = [np.zeros(len(q), np.int32) for _ in taus]
    if len(ds.desc) == 0 or len(q) == 0:
        return out
    chunk = max(1, chunk_elems // len(ds.desc))
    for s in range(0, len(q), chunk):
        sim = q[s:s + chunk] @ ds.desc.T
        for o, tau in zip(out, taus):
            o[s:s + chunk] = np.logical_or.reduceat(sim >= tau, ds.starts, axis=1).sum(axis=1)
    return out


# ---------------------------------------------------------------------------------------------- recovery


def _otsu(values: np.ndarray, bins: int = 128) -> float:
    v = values.ravel().astype(np.float64)
    lo, hi = float(v.min()), float(v.max())
    if hi - lo < 1e-9:
        return hi
    hist, edges = np.histogram(v, bins=bins, range=(lo, hi))
    centers = 0.5 * (edges[1:] + edges[:-1])
    w0 = np.cumsum(hist)
    w1 = w0[-1] - w0
    m0 = np.cumsum(hist * centers)
    mt = m0[-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        between = (mt * w0 / w0[-1] - m0) ** 2 / (w0 * w1)
    between[~np.isfinite(between)] = -1.0
    return float(edges[int(np.argmax(between)) + 1])


def _grow_rectangle(mad: np.ndarray, cy: int, cx: int, thr: float) -> tuple[int, int, int, int] | None:
    """Grow an axis-aligned rectangle from (cy, cx) while each added edge line stays consistent (MAD < thr)."""
    H, W = mad.shape
    y0, y1, x0, x1 = max(cy - 1, 0), min(cy + 2, H), max(cx - 1, 0), min(cx + 2, W)
    if mad[y0:y1, x0:x1].mean() >= thr:
        return None
    while True:
        cands = []
        if y0 > 0:
            cands.append((float(mad[y0 - 1, x0:x1].mean()), 0))
        if y1 < H:
            cands.append((float(mad[y1, x0:x1].mean()), 1))
        if x0 > 0:
            cands.append((float(mad[y0:y1, x0 - 1].mean()), 2))
        if x1 < W:
            cands.append((float(mad[y0:y1, x1].mean()), 3))
        cands = [c for c in cands if c[0] < thr]
        if not cands:
            return y0, y1, x0, x1
        side = min(cands)[1]
        if side == 0:
            y0 -= 1
        elif side == 1:
            y1 += 1
        elif side == 2:
            x0 -= 1
        else:
            x1 += 1


def _aligned_windows(images: list[np.ndarray], anchors: list[tuple[int, int, int]], c: int, r: int) -> np.ndarray:
    """Windows of side 2c+1 around the anchors, each re-centred (+-r px) on the best NCC with the median core."""
    wins = np.stack([images[i][y - c:y + c + 1, x - c:x + c + 1].astype(np.float32) for i, y, x in anchors])
    core = np.median(wins, axis=0)[c - 4:c + 5, c - 4:c + 5].ravel()
    core = core - core.mean()
    core /= np.linalg.norm(core) + 1e-6
    out = wins.copy()
    for k, (i, y, x) in enumerate(anchors):
        im = images[i]
        # all candidate cores of the (2r+1)^2 shifts at once
        ys = np.arange(-r, r + 1)
        cands, pos = [], []
        for dy in ys:
            for dx in ys:
                yy, xx = y + dy, x + dx
                if yy - c < 0 or xx - c < 0 or yy + c + 1 > im.shape[0] or xx + c + 1 > im.shape[1]:
                    continue
                cands.append(im[yy - 4:yy + 5, xx - 4:xx + 5].astype(np.float32).ravel())
                pos.append((yy, xx))
        if not cands:
            continue
        a = np.stack(cands)
        a = a - a.mean(axis=1, keepdims=True)
        a /= np.linalg.norm(a, axis=1, keepdims=True) + 1e-6
        yy, xx = pos[int(np.argmax(a @ core))]
        out[k] = im[yy - c:yy + c + 1, xx - c:xx + c + 1].astype(np.float32)
    return out


def _recover_template(images: list[np.ndarray], anchors: list[tuple[int, int, int]],
                      p: PatternSearchParams) -> np.ndarray | None:
    mp = p.mining
    c = mp.context
    wins = _aligned_windows(images, anchors, c, p.align_radius)
    med = np.median(wins, axis=0)
    mad = np.median(np.abs(wins - med), axis=0).max(-1)
    thr = float(np.clip(_otsu(mad), 6.0, mp.consistency_mad))
    rect = _grow_rectangle(mad, c, c, thr)
    if rect is not None and (rect[1] - rect[0]) >= mp.min_pattern_side and (rect[3] - rect[2]) >= mp.min_pattern_side:
        y0, y1, x0, x1 = rect
    else:
        h = mp.patch // 2
        y0, y1, x0, x1 = c - h, c + h + 1, c - h, c + h + 1
    tpl = np.clip(np.round(med[y0:y1, x0:x1]), 0, 255).astype(np.uint8)
    if min(tpl.shape[:2]) < mp.min_pattern_side or float(tpl.astype(np.float32).std()) < mp.min_patch_std:
        return None
    return tpl


# ---------------------------------------------------------------------------------------------- verification


def _max_filter(a: np.ndarray, r: int) -> np.ndarray:
    h, w = a.shape
    p = np.pad(a, r, constant_values=-np.inf)
    rows = p[:, 0:w].copy()
    for k in range(1, 2 * r + 1):
        np.maximum(rows, p[:, k:k + w], out=rows)
    out = rows[0:h].copy()
    for k in range(1, 2 * r + 1):
        np.maximum(out, rows[k:k + h], out=out)
    return out


def peaks(m: np.ndarray, thr: float, min_dist: int, max_n: int) -> list[tuple[int, int, float]]:
    """Up to ``max_n`` local maxima >= thr, pairwise >= min_dist apart (Chebyshev), strongest first."""
    if m.size == 0 or float(m.max()) < thr:
        return []
    mx = _max_filter(m, max(1, min_dist // 2))
    ys, xs = np.nonzero((m >= thr) & (m >= mx))
    order = np.argsort(-m[ys, xs], kind="stable")
    picked: list[tuple[int, int, float]] = []
    for o in order:
        y, x = int(ys[o]), int(xs[o])
        if all(abs(y - py) >= min_dist or abs(x - px) >= min_dist for py, px, _ in picked):
            picked.append((y, x, float(m[y, x])))
            if len(picked) >= max_n:
                break
    return picked


def _verify(images: list[np.ndarray], tpl: np.ndarray, p: PatternSearchParams) -> list[PatternOccurrence]:
    th, tw = tpl.shape[:2]
    occ: list[PatternOccurrence] = []
    for i, im in enumerate(images):
        if im.shape[0] < th or im.shape[1] < tw:
            continue
        for y, x, v in peaks(ncc_map(im, tpl), p.mining.ncc_verify, max(th, tw), p.max_occurrences_per_image):
            occ.append(PatternOccurrence(i, x, y, tw, th, v))
    return occ


def _same_occurrences(a: list[PatternOccurrence], b: list[PatternOccurrence]) -> bool:
    """True if at least half of ``a`` lies within 8 px of an occurrence of ``b`` in the same image."""
    if not a or not b:
        return False
    by_img: dict[int, list[tuple[int, int]]] = {}
    for o in b:
        by_img.setdefault(o.image_index, []).append((o.x, o.y))
    hits = 0
    for o in a:
        pts = by_img.get(o.image_index)
        if pts and min(max(abs(o.x - x), abs(o.y - y)) for x, y in pts) <= 8:
            hits += 1
    return hits >= 0.5 * len(a)


def _anchors_covered(anchors: list[tuple[int, int, int]], found: list[NovelPattern], margin: int = 2) -> bool:
    """True if most anchor keypoints lie inside occurrences of an already verified pattern (same image)."""
    boxes: dict[int, list[tuple[int, int, int, int]]] = {}
    for q in found:
        for o in q.occurrences:
            boxes.setdefault(o.image_index, []).append((o.x - margin, o.y - margin, o.x + o.w + margin,
                                                        o.y + o.h + margin))
    inside = sum(1 for i, y, x in anchors
                 if any(x0 <= x <= x1 and y0 <= y <= y1 for x0, y0, x1, y1 in boxes.get(i, ())))
    return inside >= 0.5 * len(anchors)


# ---------------------------------------------------------------------------------------------- search


def find_repeated_patterns(images: list[np.ndarray], groups: list[int] | None, p: PatternSearchParams,
                           ref: DescriptorSet | None = None) -> tuple[list[NovelPattern], dict]:
    """Isolated repeated patterns in ``images``.

    With ``ref`` given, seeds that loosely match more than ``seed_max_reference_fraction`` of the reference
    images are discarded (novelty pre-filter). Reference prevalence of the recovered templates is measured
    separately (:func:`measure_reference_prevalence`).
    """
    mp = p.mining
    ds = describe(images, groups, mp)
    g_arr = np.asarray(groups if groups is not None else list(range(len(images))), np.int64)
    stats: dict = {"n_images": len(images), "n_descriptors": len(ds.desc), "n_groups": ds.n_groups}
    if len(ds.desc) == 0:
        stats.update(n_seeds=0, n_clusters=0)
        return [], stats
    sup_hi, sup_lo = _distinct_support(ds.desc, ds, (mp.tau_hi, mp.tau_lo))
    sup_hi, sup_lo = sup_hi - 1, sup_lo - 1  # the descriptor's own group
    iso = sup_hi / np.maximum(sup_lo, 1)
    cand = (sup_hi >= mp.min_support) & (iso >= p.min_isolation)
    ref_frac = np.zeros(len(ds.desc), np.float64)
    if ref is not None and ref.n_images > 0 and cand.any():
        idx = np.nonzero(cand)[0]
        ref_frac[idx] = _distinct_support(ds.desc[idx], ref, (mp.tau_lo,))[0] / float(max(ref.n_groups, 1))
        seed_mask = cand & (ref_frac <= p.seed_max_reference_fraction)
    else:
        seed_mask = cand
    stats.update(n_isolated_candidates=int(cand.sum()), n_seeds=int(seed_mask.sum()),
                 n_rejected_as_common_in_reference=int((cand & ~seed_mask).sum()))

    seeds = np.nonzero(seed_mask)[0]
    seeds = seeds[np.lexsort((-iso[seeds], -sup_hi[seeds]))]
    assigned = np.zeros(len(ds.desc), bool)
    clusters: list[tuple[int, np.ndarray]] = []
    trials = 0
    for sd in seeds:
        if assigned[sd]:
            continue
        if trials >= p.max_seed_trials:  # bounded cost on inputs with very many isolated seeds
            stats["seed_trials_capped"] = True
            break
        trials += 1
        members = np.nonzero(((ds.desc @ ds.desc[sd]) >= mp.tau_hi) & ~assigned)[0]
        assigned[members] = True
        if len(np.unique(ds.group[members])) >= mp.min_support:
            clusters.append((int(sd), members))
        if len(clusters) >= p.max_clusters:
            break
    stats["seed_trials"] = trials

    c = mp.context
    found: list[NovelPattern] = []
    for sd, members in clusters:
        seed_vec = ds.desc[sd]
        best: dict[int, int] = {}
        for mbr in members:
            i = int(ds.owner[mbr])
            if i not in best or float(ds.desc[mbr] @ seed_vec) > float(ds.desc[best[i]] @ seed_vec):
                best[i] = int(mbr)
        anchors = []
        for i, mbr in best.items():
            y, x = int(ds.loc[mbr][0]), int(ds.loc[mbr][1])
            im = images[i]
            margin = c + p.align_radius
            if y - margin < 0 or x - margin < 0 or y + margin + 1 > im.shape[0] or x + margin + 1 > im.shape[1]:
                continue
            anchors.append((i, y, x))
        if len(anchors) < 3 or (found and _anchors_covered(anchors, found)):
            continue  # too few usable members, or another part (corner) of a pattern already verified
        tpl = _recover_template(images, anchors, p)
        if tpl is None:
            continue
        occ = _verify(images, tpl, p)
        if not occ or any(_same_occurrences(occ, q.occurrences) for q in found):
            continue
        img_set = {o.image_index for o in occ}
        grp_set = {int(g_arr[i]) for i in img_set}
        found.append(NovelPattern(
            template=tpl, occurrences=occ, support_images=len(img_set), support_groups=len(grp_set),
            support_fraction=len(grp_set) / max(ds.n_groups, 1), seed_support=int(sup_hi[sd]),
            isolation=float(iso[sd]), reference_seed_fraction=float(ref_frac[sd]),
            complexity=edge_density(tpl), tightness=float(np.mean([o.ncc for o in occ])),
        ))
    found.sort(key=lambda q: -q.support_groups)
    stats["n_clusters"] = len(found)
    return found, stats


def position_locked_share(pattern: NovelPattern, radius: int | None = None) -> float:
    """Share of carrier images whose best occurrence lies within ``radius`` px (Chebyshev) of the median position.

    In frames that show one scene view, static scene structure repeats at the same position in every frame;
    a pattern inserted at varying positions does not. ``radius`` defaults to ``max(3, side // 4)``.
    """
    best: dict[int, PatternOccurrence] = {}
    for o in pattern.occurrences:
        if o.image_index not in best or o.ncc > best[o.image_index].ncc:
            best[o.image_index] = o
    if not best:
        return 0.0
    xs = np.array([o.x for o in best.values()], np.float64)
    ys = np.array([o.y for o in best.values()], np.float64)
    r = radius if radius is not None else max(3, max(pattern.template.shape[:2]) // 4)
    near = (np.abs(xs - np.median(xs)) <= r) & (np.abs(ys - np.median(ys)) <= r)
    return float(near.mean())


def allowed_reference_hits(support_fraction: float, n_reference: int, novelty_ratio: float) -> int:
    """Reference images a *novel* pattern may match: max(1, novelty_ratio x batch support x N_ref)."""
    return int(max(1, np.floor(novelty_ratio * support_fraction * n_reference)))


def measure_reference_prevalence(patterns: list[NovelPattern], ref_images: list[np.ndarray],
                                 p: PatternSearchParams, stop_early: bool = True) -> None:
    """Fill ``reference_hits`` / ``reference_prevalence`` / ``novel`` by dense search in the reference.

    A pattern is novel when at most :func:`allowed_reference_hits` reference images contain it. With
    ``stop_early`` the scan of a pattern stops as soon as that allowance is exceeded (it is then not novel and
    ``reference_hits`` is a lower bound; ``reference_scanned`` says how many images were searched). Novel
    patterns are always scanned completely, so their counts are exact.
    """
    n_ref = len(ref_images)
    for q in patterns:
        allowed = allowed_reference_hits(q.support_fraction, n_ref, p.novelty_ratio) if n_ref else 0
        th, tw = q.template.shape[:2]
        hits = scanned = 0
        for im in ref_images:
            scanned += 1
            if im.shape[0] >= th and im.shape[1] >= tw and float(ncc_map(im, q.template).max()) >= p.mining.ncc_verify:
                hits += 1
                if stop_early and hits > allowed:
                    break
        q.reference_hits = hits
        q.reference_scanned = scanned
        q.reference_prevalence = hits / n_ref if n_ref else 0.0
        q.novel = n_ref > 0 and hits <= allowed
