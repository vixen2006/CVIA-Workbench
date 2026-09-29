"""Repeated trigger-like pattern mining — the pixel-level core of the backdoor-suspicion detector.

Principle (no knowledge of the trigger, its location, colour, size or the contributor is used):

1. **Keypoint-anchored descriptors.** Corner-like keypoints (Shi–Tomasi minimum eigenvalue, NMS) are found
   in every image; a small colour patch around each is mean/contrast normalised (so the dot product of two
   descriptors is their normalised cross-correlation).
2. **Isolation.** Natural structure (edges, blobs, roofs, tanks) forms a *continuum*: a descriptor that
   matches many images tightly also matches many more loosely. A stamped digital pattern is a near-exact
   repeat that is otherwise *foreign* to the corpus: its tight-match support is close to its loose-match
   support. ``isolation = support(ncc >= tau_hi) / support(ncc >= tau_lo)`` measures this.
   Support counts distinct *duplicate groups*, so near-duplicate images cannot vouch for each other.
   Seeds are processed **most isolated first**, so a small but perfectly isolated pattern is never crowded
   out by frequent natural structure.
3. **Pattern recovery.** Seeds are clustered; windows around the aligned member keypoints are stacked and the
   pixel-wise median / MAD separates the consistent pattern (low MAD) from varying context (high MAD).
   Patterns without internal sharp edges (edge density < ``min_complexity``) are rejected: repetition of a
   smooth blob (e.g. a tree crown or shadow) is not distinguishable from natural structure. With few aligned
   samples the uniform surround of a stamp can look as consistent as the stamp and dilute its edges; such a
   template is trimmed to the bounding box of its internal edges, and the trimmed core is kept only if it is
   at least a descriptor patch in size, isolated corpus-wide after verification and loosely matched in at most
   twice as many duplicate groups as its seed cluster (so a generic edge cannot pass as a pattern).
   Only dense verification is costly, so ``max_seed_clusters`` bounds the number of *verified* seed clusters;
   clusters rejected by the cheap checks do not use it up (``max_seed_candidates`` bounds those).
4. **Dense verification.** The recovered pattern is searched in every image by normalised cross-correlation
   (FFT-based), recovering occurrences that the keypoint stage missed and giving exact locations for evidence.
5. **Refinement.** The pattern is re-estimated from *all* verified occurrences (many more aligned samples than
   the seed cluster, so the consistent region is sharper) and verified again; the refined version is kept
   only if it is supported by at least as many duplicate groups. Seed clusters that fall inside an already
   recovered pattern (other corners of the same stamp) are skipped; duplicates are merged only on *mutual*
   occurrence overlap, keeping the better-supported version.

Per pattern the corpus-level isolation of the recovered template is also reported (duplicate groups whose best
match is >= ``tau_hi`` vs >= ``tau_lo``).

Limitations: the stamp must be (nearly) pixel-identical across images at the analysis resolution and contain
internal edges; blended/low-alpha, warped, scaled or semantic (physical-object) triggers, and patterns present
in fewer than ``min_support + 1`` distinct duplicate groups (checked for the seed cluster *and* again after
dense verification), are outside this detector's reach. Cost is dominated by the descriptor similarity pass,
O(D^2) in the number of descriptors (processed in bounded-memory blocks). ``D`` is capped at
``max_descriptors`` by lowering the keypoints per image on large corpora (down to
``min_keypoints_per_image``); with fewer keypoints a small stamp is less likely to be seeded, so very large
collections are better audited in partitions (e.g. per batch) than in one pass.

The output is a set of *repeated-pattern clusters* with measurements. Whether a cluster is suspicious is
decided by the caller from source concentration and label association (see :mod:`cvia.detectors.patterns`).
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field, replace

import numpy as np


@dataclass(frozen=True)
class MiningParams:
    max_keypoints: int = 32
    nms_radius: int = 3
    patch: int = 7  # descriptor patch side (odd)
    min_patch_std: float = 10.0  # skip flat patches (intensity std, 0-255 scale)
    tau_hi: float = 0.93  # tight match (normalised cross-correlation)
    tau_lo: float = 0.80  # loose match
    min_support: int = 4  # distinct duplicate-groups a seed must tightly match (besides its own); the dataset
    #                       detector uses 3 (see cvia.detectors.patterns.PatternParams)
    pca_dims: int = 48
    min_isolation: float = 0.65
    max_seed_clusters: int = 8  # seed clusters that may reach dense verification (the costly step)
    max_seed_candidates: int = 64  # seed clusters formed at all (cheap checks: coverage, consistency, complexity)
    context: int = 10  # half-size of the alignment window used for pattern recovery (21x21)
    consistency_mad: float = 22.0  # pixels with MAD below this (0-255) are "consistent" across occurrences
    ncc_verify: float = 0.82  # dense verification threshold
    min_pattern_side: int = 4
    border: int = 6
    similarity_block_mb: int = 16  # memory bound for one block of the descriptor similarity matrix
    max_occurrences_per_image: int = 16  # a stamped pattern appears a few times per image at most
    refine_rounds: int = 1  # re-estimate the pattern from all verified occurrences, then re-verify
    max_estimation_windows: int = 64  # aligned windows used for one median estimate (bounded cost)
    min_complexity: float = 0.05  # recovered patterns without internal sharp edges (edge density below this)
    #                              are indistinguishable from smooth natural structure (blobs, shadows)
    max_descriptors: int = 60000  # CPU bound of the O(D^2) similarity pass: above n_images * max_keypoints >
    #                              this budget, keypoints per image are reduced (never below
    #                              min_keypoints_per_image); corpora up to ~1900 images are unaffected
    min_keypoints_per_image: int = 8

    def as_dict(self) -> dict:
        return dict(self.__dict__)


@dataclass
class Occurrence:
    image_index: int
    x: int
    y: int
    w: int
    h: int
    ncc: float


@dataclass
class MinedPattern:
    pattern: np.ndarray  # recovered median pattern (h, w, 3) uint8
    occurrences: list[Occurrence]
    seed_support: int
    seed_support_loose: int
    isolation: float
    tightness: float  # mean NCC of verified occurrences
    complexity: float  # edge density of the recovered pattern in [0, 1]
    consistency: float  # share of the alignment window that is consistent across occurrences
    support_groups: int = 0
    notes: list[str] = field(default_factory=list)
    dense_tight_groups: int = 0  # duplicate groups whose best match to the recovered pattern is >= tau_hi
    dense_loose_groups: int = 0  # ... >= tau_lo
    dense_isolation: float = 0.0  # dense_tight_groups / dense_loose_groups (corpus-level isolation)
    image_peaks: np.ndarray | None = None  # best NCC of the recovered pattern in every image


# ----------------------------------------------------------------------------------------------- primitives


def _box_mean(a: np.ndarray, r: int) -> np.ndarray:
    """(2r+1)x(2r+1) mean filter with edge replication (separable running sums)."""
    k = 2 * r + 1
    H, W = a.shape[-2:]
    p = np.pad(a.astype(np.float32), [(0, 0)] * (a.ndim - 2) + [(r, r), (r, r)], mode="edge")
    rows = p[..., 0:H, :].copy()
    for d in range(1, k):
        rows += p[..., d:d + H, :]
    out = rows[..., 0:W].copy()
    for d in range(1, k):
        out += rows[..., d:d + W]
    return out / np.float32(k * k)


def _max_filter(a: np.ndarray, r: int) -> np.ndarray:
    """Separable (2r+1)x(2r+1) maximum filter with -inf padding."""
    p = np.pad(a, r, constant_values=-np.inf)
    rows = p[:, 0:a.shape[1]].copy()
    for k in range(1, 2 * r + 1):
        np.maximum(rows, p[:, k:k + a.shape[1]], out=rows)
    out = rows[0:a.shape[0]].copy()
    for k in range(1, 2 * r + 1):
        np.maximum(out, rows[k:k + a.shape[0]], out=out)
    return out


def keypoints(img: np.ndarray, p: MiningParams) -> np.ndarray:
    """Top-K Shi–Tomasi corners, (N, 2) array of (y, x)."""
    f = img.astype(np.float32)
    g = (f[..., 0] + f[..., 1] + f[..., 2]) / np.float32(3.0)
    gx = np.zeros_like(g)
    gy = np.zeros_like(g)
    gx[:, 1:-1] = (g[:, 2:] - g[:, :-2]) * 0.5
    gy[1:-1] = (g[2:] - g[:-2]) * 0.5
    ixx, iyy, ixy = _box_mean(np.stack([gx * gx, gy * gy, gx * gy]), 1)
    lam = (ixx + iyy) * 0.5 - np.sqrt(((ixx - iyy) * 0.5) ** 2 + ixy ** 2)
    b = max(p.border, p.patch // 2 + 1)
    lam[:b] = 0
    lam[-b:] = 0
    lam[:, :b] = 0
    lam[:, -b:] = 0
    mx = _max_filter(lam, p.nms_radius)
    peaks = np.argwhere((lam >= mx) & (lam > 1.0))
    if len(peaks) == 0:
        return np.zeros((0, 2), np.int32)
    vals = lam[peaks[:, 0], peaks[:, 1]]
    return peaks[np.argsort(-vals, kind="stable")[: p.max_keypoints]].astype(np.int32)


def descriptors(img: np.ndarray, kps: np.ndarray, p: MiningParams) -> tuple[np.ndarray, np.ndarray]:
    h = p.patch // 2
    dim = p.patch * p.patch * 3
    if len(kps) == 0:
        return np.zeros((0, dim), np.float32), np.zeros(0, bool)
    f = img.astype(np.float32)
    off = np.arange(-h, h + 1)
    ys = kps[:, 0][:, None, None] + off[None, :, None]
    xs = kps[:, 1][:, None, None] + off[None, None, :]
    v = f[ys, xs].reshape(len(kps), dim)
    ok = v.std(axis=1) >= p.min_patch_std
    v = v - v.mean(axis=1, keepdims=True)
    v /= np.linalg.norm(v, axis=1, keepdims=True) + 1e-6
    return v.astype(np.float32), ok


def _window_sum(a: np.ndarray, th: int, tw: int) -> np.ndarray:
    """Sum of ``a`` over every valid ``th x tw`` window (float64 summed-area table with a zero first row/column)."""
    c = np.zeros((a.shape[0] + 1, a.shape[1] + 1), np.float64)
    np.cumsum(a, 0, dtype=np.float64, out=c[1:, 1:])
    np.cumsum(c[1:, 1:], 1, out=c[1:, 1:])
    return c[th:, tw:] - c[:-th, tw:] - c[th:, :-tw] + c[:-th, :-tw]


class _TemplateSpectra:
    """Conjugate spectra of one zero-mean template, cached per image size (reused across the corpus)."""

    def __init__(self, tpl: np.ndarray):
        t = tpl.astype(np.float32)
        self.t = np.ascontiguousarray(np.moveaxis(t - t.mean(), -1, 0))  # (3, th, tw)
        self.th, self.tw = tpl.shape[:2]
        self.norm = float(np.sqrt((self.t.astype(np.float64) ** 2).sum())) + 1e-6
        self._cache: dict[tuple[int, int], np.ndarray] = {}

    def conj_spectrum(self, H: int, W: int) -> np.ndarray:
        key = (H, W)
        if key not in self._cache:
            tp = np.zeros((3, H, W), np.float32)
            tp[:, :self.th, :self.tw] = self.t
            self._cache[key] = np.conj(np.fft.rfft2(tp))
            if len(self._cache) > 8:  # bounded: mixed-size corpora
                self._cache.pop(next(iter(self._cache)))
        return self._cache[key]


def ncc_map(img: np.ndarray, tpl: np.ndarray, spectra: _TemplateSpectra | None = None) -> np.ndarray:
    """Dense colour normalised cross-correlation of ``tpl`` over ``img`` (valid positions only).

    The numerator (correlation with the zero-mean template) is computed in the Fourier domain: the circular
    cross-correlation equals the linear one at every *valid* offset because the template never wraps there.
    Local energy terms use summed-area tables. Equivalent to the direct sum up to float rounding.
    """
    sp = spectra or _TemplateSpectra(tpl)
    th, tw = sp.th, sp.tw
    H, W = img.shape[:2]
    oh, ow = H - th + 1, W - tw + 1
    planes = np.ascontiguousarray(np.moveaxis(img, -1, 0)).astype(np.float32)
    prod = np.fft.rfft2(planes) * sp.conj_spectrum(H, W)
    num = np.fft.irfft2(prod[0] + prod[1] + prod[2], s=(H, W))[:oh, :ow]
    n = th * tw * 3
    # channel sums / sums of squares of 8-bit values are exact in float32 (< 2^24); the running sums are float64
    s1 = _window_sum(planes[0] + planes[1] + planes[2], th, tw)
    s2 = _window_sum(planes[0] * planes[0] + planes[1] * planes[1] + planes[2] * planes[2], th, tw)
    var = np.maximum(s2 - s1 * s1 / n, 1e-6)
    return (num / (np.sqrt(var) * sp.norm)).astype(np.float32)


def _local_maxima(m: np.ndarray, thr: float, min_dist: int, max_peaks: int = 64) -> list[tuple[int, int, float]]:
    """Peaks ``>= thr`` that are maxima of their ``(2 min_dist - 1)``-wide neighbourhood, greedily separated by
    ``min_dist`` (Chebyshev), strongest first, at most ``max_peaks``. Vectorised candidate search keeps the
    cost linear in the map size even when a generic template correlates with large areas."""
    cand = m >= thr
    if not cand.any():
        return []
    r = max(min_dist - 1, 1)
    mx = _max_filter(np.where(cand, m, -np.inf).astype(np.float32), r)
    ys, xs = np.nonzero(cand & (m >= mx))
    vals = m[ys, xs]
    order = np.argsort(-vals, kind="stable")
    picked: list[tuple[int, int, float]] = []
    for o in order:
        y, x = int(ys[o]), int(xs[o])
        if all(abs(y - py) >= min_dist or abs(x - px) >= min_dist for py, px, _ in picked):
            picked.append((y, x, float(vals[o])))
            if len(picked) >= max_peaks:
                break
    return picked


def _otsu(values: np.ndarray) -> float:
    v = np.sort(values.ravel())
    if len(v) < 4 or v[0] == v[-1]:
        return float(v[-1]) if len(v) else 0.0
    best_t, best = float(v[0]), -1.0
    csum = np.cumsum(v)
    n = len(v)
    for k in range(1, n):
        w0, w1 = k / n, (n - k) / n
        m0, m1 = csum[k - 1] / k, (csum[-1] - csum[k - 1]) / (n - k)
        between = w0 * w1 * (m0 - m1) ** 2
        if between > best:
            best, best_t = between, float((v[k - 1] + v[k]) / 2)
    return best_t


def _grow_rectangle(mad: np.ndarray, cy: int, cx: int, thr: float) -> tuple[int, int, int, int] | None:
    """Grow an axis-aligned rectangle from (cy, cx) while each added edge line stays consistent."""
    H, W = mad.shape
    y0, y1, x0, x1 = max(cy - 1, 0), min(cy + 2, H), max(cx - 1, 0), min(cx + 2, W)
    if mad[y0:y1, x0:x1].mean() >= thr:
        return None
    while True:
        cands = []
        if y0 > 0:
            cands.append((mad[y0 - 1, x0:x1].mean(), "t"))
        if y1 < H:
            cands.append((mad[y1, x0:x1].mean(), "b"))
        if x0 > 0:
            cands.append((mad[y0:y1, x0 - 1].mean(), "l"))
        if x1 < W:
            cands.append((mad[y0:y1, x1].mean(), "r"))
        cands = [c for c in cands if c[0] < thr]
        if not cands:
            return y0, y1, x0, x1
        _, side = min(cands)
        if side == "t":
            y0 -= 1
        elif side == "b":
            y1 += 1
        elif side == "l":
            x0 -= 1
        else:
            x1 += 1


def _window(im: np.ndarray, y: int, x: int, c: int) -> np.ndarray:
    """(2c+1)^2 float32 window centred on (y, x); pixels outside the image are edge-replicated."""
    H, W = im.shape[:2]
    y0, y1, x0, x1 = y - c, y + c + 1, x - c, x + c + 1
    if y0 >= 0 and x0 >= 0 and y1 <= H and x1 <= W:
        return im[y0:y1, x0:x1].astype(np.float32)
    ys = np.clip(np.arange(y0, y1), 0, H - 1)
    xs = np.clip(np.arange(x0, x1), 0, W - 1)
    return im[np.ix_(ys, xs)].astype(np.float32)


def _refine_alignment(images: list[np.ndarray], anchors: list[tuple[int, int, int]], c: int, r: int = 2
                      ) -> tuple[np.ndarray, list[tuple[int, int, int]]]:
    """Windows around ``anchors``, each re-centred (+-r px) on the position that best matches their median.

    Windows near the image border are edge-replicated (so corner watermarks remain recoverable); the caller
    clips the recovered pattern to the region that is inside every image. Returns (windows, final centres).
    """
    wins = [_window(images[i], y, x, c) for i, y, x in anchors]
    med = np.median(np.stack(wins), axis=0)
    core = med[c - 4:c + 5, c - 4:c + 5]
    b = core.ravel() - core.mean()
    nb = float(np.linalg.norm(b))
    out, centres = [], []
    for (i, y, x), w in zip(anchors, wins):
        best, best_w, best_c = -2.0, w, (i, y, x)
        im = images[i]
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                yy, xx = y + dy, x + dx
                if not (0 <= yy < im.shape[0] and 0 <= xx < im.shape[1]):
                    continue
                cand = _window(im, yy, xx, c)
                a = cand[c - 4:c + 5, c - 4:c + 5].ravel()
                a = a - a.mean()
                v = float(a @ b / (np.linalg.norm(a) * nb + 1e-6))
                if v > best:
                    best, best_w, best_c = v, cand, (i, yy, xx)
        out.append(best_w)
        centres.append(best_c)
    return np.stack(out), centres


def edge_density(pat: np.ndarray) -> float:
    g = pat.astype(np.float32).mean(-1)
    if g.shape[0] < 3 or g.shape[1] < 3:
        return 0.0
    gx = np.abs(np.diff(g, axis=1))
    gy = np.abs(np.diff(g, axis=0))
    return float(((gx > 40).mean() + (gy > 40).mean()) / 2)


def _estimate_pattern(images: list[np.ndarray], anchors: list[tuple[int, int, int]], p: MiningParams
                      ) -> tuple[np.ndarray, np.ndarray, list[str]] | None:
    """Median pattern of aligned windows around ``anchors`` (image, y, x) and its consistent rectangle.

    At most ``max_estimation_windows`` anchors are used (the caller orders them best first). The rectangle is
    clipped to the part of the window that lies inside every contributing image.
    """
    c = p.context
    anchors = anchors[: p.max_estimation_windows]
    if len(anchors) < 3:
        return None
    W, centres = _refine_alignment(images, anchors, c)
    med = np.median(W, axis=0)
    mad = np.median(np.abs(W - med), axis=0).max(-1)
    # consistent pattern pixels vs. varying context: data-driven (Otsu) threshold, capped
    thr = float(np.clip(_otsu(mad), 6.0, p.consistency_mad))
    rect = _grow_rectangle(mad, c, c, thr)
    notes: list[str] = []
    if rect is not None and (rect[1] - rect[0]) >= p.min_pattern_side and (rect[3] - rect[2]) >= p.min_pattern_side:
        y0, y1, x0, x1 = rect
    else:
        h = p.patch // 2
        y0, y1, x0, x1 = c - h, c + h + 1, c - h, c + h + 1
        notes.append("consistent region too small; using descriptor patch")
    # window row k maps to image row y - c + k: keep only rows/columns that exist in every image
    vy0 = max(max(c - y for _, y, _ in centres), 0)
    vx0 = max(max(c - x for _, _, x in centres), 0)
    vy1 = min(min(images[i].shape[0] - y + c for i, y, _ in centres), 2 * c + 1)
    vx1 = min(min(images[i].shape[1] - x + c for i, _, x in centres), 2 * c + 1)
    y0, y1, x0, x1 = max(y0, vy0), min(y1, vy1), max(x0, vx0), min(x1, vx1)
    if y1 - y0 < p.min_pattern_side or x1 - x0 < p.min_pattern_side:
        return None
    comp = np.zeros_like(mad, dtype=bool)
    comp[y0:y1, x0:x1] = True
    return np.clip(med[y0:y1, x0:x1], 0, 255).astype(np.uint8), comp, notes


def _covered(anchors: list[tuple[int, int, int]], patterns: list[MinedPattern], margin: int = 3) -> int:
    """Number of seed anchors (image, y, x) lying inside an occurrence of an already accepted pattern."""
    boxes: dict[int, list[tuple[int, int, int, int]]] = {}
    for q in patterns:
        for o in q.occurrences:
            boxes.setdefault(o.image_index, []).append((o.x - margin, o.y - margin, o.x + o.w + margin,
                                                        o.y + o.h + margin))
    return sum(1 for i, y, x in anchors
               if any(x0 <= x <= x1 and y0 <= y <= y1 for x0, y0, x1, y1 in boxes.get(i, ())))


def _acceptable(tpl: np.ndarray, p: MiningParams) -> bool:
    return (tpl.shape[0] >= p.min_pattern_side and tpl.shape[1] >= p.min_pattern_side
            and float(tpl.astype(np.float32).std()) >= p.min_patch_std and edge_density(tpl) >= p.min_complexity)


def _trim_to_structure(tpl: np.ndarray, p: MiningParams, margin: int = 1) -> np.ndarray | None:
    """Crop a recovered template to the bounding box of its internal sharp edges (+ ``margin`` px).

    With few aligned samples the smooth surround of a stamp (uniform grass, sand, water) is as consistent as the
    stamp itself, so the consistent rectangle can grow to the whole alignment window and dilute the stamp's
    edges below ``min_complexity``. Returns None when the template has no sharp edge at all.
    """
    g = tpl.astype(np.float32).mean(-1)
    ex = np.zeros(g.shape, bool)
    ex[:, 1:] |= np.abs(np.diff(g, axis=1)) > 40
    ex[:, :-1] |= np.abs(np.diff(g, axis=1)) > 40
    ex[1:, :] |= np.abs(np.diff(g, axis=0)) > 40
    ex[:-1, :] |= np.abs(np.diff(g, axis=0)) > 40
    ys, xs = np.nonzero(ex)
    if len(ys) == 0:
        return None
    y0, y1 = max(int(ys.min()) - margin, 0), min(int(ys.max()) + margin + 1, g.shape[0])
    x0, x1 = max(int(xs.min()) - margin, 0), min(int(xs.max()) + margin + 1, g.shape[1])
    if y1 - y0 < p.min_pattern_side or x1 - x0 < p.min_pattern_side:
        return None
    return np.ascontiguousarray(tpl[y0:y1, x0:x1])


def _usable(tpl: np.ndarray, p: MiningParams) -> tuple[np.ndarray, bool] | None:
    """``(template, trimmed)`` if the template (or, failing the complexity check, its edge-trimmed core) is
    acceptable, else None. A trimmed core must be at least a descriptor patch in size and must additionally prove,
    after verification, corpus-level isolation and loose support of at most twice the seed cluster's duplicate
    groups (see :func:`mine_patterns`)."""
    if _acceptable(tpl, p):
        return tpl, False
    t2 = _trim_to_structure(tpl, p)
    if (t2 is not None and t2.shape != tpl.shape and min(t2.shape[:2]) >= p.patch  # smaller cores are generic edges
            and _acceptable(t2, p)):
        return t2, True
    return None


def _verify(images: list[np.ndarray], tpl: np.ndarray, p: MiningParams) -> tuple[list[Occurrence], np.ndarray]:
    """Dense NCC search of ``tpl`` in every image: occurrences >= ``ncc_verify`` and each image's best NCC."""
    occ: list[Occurrence] = []
    th, tw = tpl.shape[:2]
    spectra = _TemplateSpectra(tpl)
    peaks = np.full(len(images), -1.0, np.float32)
    for i, im in enumerate(images):
        if im.shape[0] < th or im.shape[1] < tw:
            continue
        m = ncc_map(im, tpl, spectra)
        peaks[i] = float(m.max())
        for y, x, v in _local_maxima(m, p.ncc_verify, max(th, tw), p.max_occurrences_per_image):
            occ.append(Occurrence(i, x, y, tw, th, v))
    return occ, peaks


# ----------------------------------------------------------------------------------------------- mining


def mine_patterns(images: list[np.ndarray], groups: list[int] | None = None,
                  params: MiningParams | None = None) -> tuple[list[MinedPattern], dict]:
    """Mine repeated, isolated patterns.

    ``images``: list of HxWx3 uint8 arrays. ``groups``: duplicate-group id per image (near-duplicates share a
    group and are counted once). Returns (patterns, stats).
    """
    p = params or MiningParams()
    n = len(images)
    groups_arr = np.asarray(groups if groups is not None else list(range(n)), np.int64)
    kp_cap = p.max_keypoints
    if n * p.max_keypoints > p.max_descriptors:
        kp_cap = max(p.min_keypoints_per_image, min(p.max_keypoints, p.max_descriptors // max(n, 1)))
    pk = p if kp_cap == p.max_keypoints else replace(p, max_keypoints=kp_cap)

    descs, owners, locs = [], [], []
    for i, im in enumerate(images):
        k = keypoints(im, pk)
        d, ok = descriptors(im, k, p)
        descs.append(d[ok])
        owners.append(np.full(int(ok.sum()), i, np.int64))
        locs.append(k[ok])
    D = np.concatenate(descs) if descs else np.zeros((0, p.patch * p.patch * 3), np.float32)
    O = np.concatenate(owners) if owners else np.zeros(0, np.int64)
    L = np.concatenate(locs) if locs else np.zeros((0, 2), np.int32)
    G = groups_arr[O] if len(O) else np.zeros(0, np.int64)
    stats = {"n_images": n, "n_descriptors": len(D), "n_groups": len(np.unique(groups_arr)) if n else 0,
             "keypoints_per_image": kp_cap}
    if len(D) == 0:
        return [], stats

    # order descriptors by duplicate-group so distinct-group counts are a reduceat over contiguous runs
    order = np.argsort(G, kind="stable")
    D, O, L, G = D[order], O[order], L[order], G[order]
    starts = np.r_[0, np.nonzero(np.diff(G))[0] + 1]
    # first pass in a PCA subspace (captures most descriptor energy; exact scores used for clustering)
    Dm = D - D.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(Dm[:: max(1, len(D) // 4000)], full_matrices=False)
    P = D @ vt[: p.pca_dims].T
    P /= np.linalg.norm(P, axis=1, keepdims=True) + 1e-6
    sup_hi = np.zeros(len(D), np.int32)
    sup_lo = np.zeros(len(D), np.int32)
    # similarity rows per block so one float32 block stays within similarity_block_mb (bounded memory)
    chunk = int(max(64, min(1024, p.similarity_block_mb * 1024 * 1024 // (4 * max(len(D), 1)))))
    for s in range(0, len(D), chunk):
        S = P[s:s + chunk] @ P.T
        sup_lo[s:s + chunk] = np.logical_or.reduceat(S >= p.tau_lo, starts, axis=1).sum(axis=1) - 1
        sup_hi[s:s + chunk] = np.logical_or.reduceat(S >= p.tau_hi, starts, axis=1).sum(axis=1) - 1
    iso = sup_hi / np.maximum(sup_lo, 1)
    seed_mask = (sup_hi >= p.min_support) & (iso >= p.min_isolation)
    stats.update({"n_seed_descriptors": int(seed_mask.sum()),
                  "max_isolation_nonseed": float(iso[(sup_hi >= p.min_support) & ~seed_mask].max())
                  if ((sup_hi >= p.min_support) & ~seed_mask).any() else 0.0})

    # greedy seed clustering: most isolated first (the defining property of a stamped pattern), then support;
    # this keeps a small but perfectly isolated pattern from being crowded out by frequent natural structure
    # Clusters are formed lazily in that order. Only the dense verification is costly, so the budget
    # max_seed_clusters counts *verified* seed clusters: clusters rejected by the cheap checks (already covered,
    # no consistent pattern, too smooth) must not use it up, or frequent smooth natural structure could crowd a
    # trigger out. max_seed_candidates bounds the number of clusters formed at all.
    seeds = np.nonzero(seed_mask)[0]
    seeds = seeds[np.lexsort((-sup_hi[seeds], -iso[seeds]))]
    assigned = np.zeros(len(D), bool)

    def seed_clusters() -> Iterator[np.ndarray]:
        for sd in seeds:
            if assigned[sd]:
                continue
            sims = D @ D[sd]
            members = np.nonzero((sims >= p.tau_hi) & ~assigned)[0]
            assigned[members] = True
            if len(np.unique(G[members])) >= p.min_support:
                yield members

    patterns: list[MinedPattern] = []
    n_formed = 0
    n_verifications = 0
    n_low_support = 0
    n_trim_not_isolated = 0
    n_low_complexity = 0
    n_refined = 0
    n_covered = 0
    for members in seed_clusters():
        if n_formed >= p.max_seed_candidates or n_verifications >= p.max_seed_clusters:
            break
        n_formed += 1
        # one member per image (the best-matching one) for alignment
        seed_vec = D[members[0]]
        best: dict[int, int] = {}
        for m in members:
            i = int(O[m])
            if i not in best or float(D[m] @ seed_vec) > float(D[best[i]] @ seed_vec):
                best[i] = m
        anchors = [(i, int(L[m][0]), int(L[m][1])) for i, m in best.items()]
        if patterns and _covered(anchors, patterns) >= 0.5 * len(anchors):
            n_covered += 1  # another corner of an already recovered pattern: skip the costly verification
            continue
        est = _estimate_pattern(images, anchors, p)
        if est is None:
            continue
        tpl, comp, notes = est
        use = _usable(tpl, p)
        if use is None:
            n_low_complexity += int(edge_density(tpl) < p.min_complexity)
            continue
        tpl, trimmed = use
        if trimmed:
            notes = notes + ["consistent region trimmed to its internal edges (uniform surround)"]
        n_verifications += 1
        occ, peaks = _verify(images, tpl, p)
        if not occ:
            continue
        # refinement: re-estimate the pattern from every verified occurrence (many more aligned samples than
        # the seed cluster), then verify again; adopted only if it is supported by at least as many groups
        for _ in range(p.refine_rounds):
            by_img: dict[int, Occurrence] = {}
            for o in occ:
                if o.image_index not in by_img or o.ncc > by_img[o.image_index].ncc:
                    by_img[o.image_index] = o
            if len(by_img) < 3:
                break
            ranked = sorted(by_img.values(), key=lambda o: (-o.ncc, o.image_index))
            est2 = _estimate_pattern(images, [(o.image_index, o.y + o.h // 2, o.x + o.w // 2) for o in ranked], p)
            use2 = _usable(est2[0], p) if est2 is not None else None
            if est2 is None or use2 is None:
                break
            occ2, peaks2 = _verify(images, use2[0], p)
            g_old = len({int(groups_arr[o.image_index]) for o in occ})
            g_new = len({int(groups_arr[o.image_index]) for o in occ2})
            if not occ2 or g_new < g_old:
                break
            tpl, comp, trimmed = use2[0], est2[1], use2[1]
            notes = est2[2] + [f"re-estimated from {len(by_img)} verified occurrences"] + (
                ["consistent region trimmed to its internal edges (uniform surround)"] if trimmed else [])
            occ, peaks = occ2, peaks2
            n_refined += 1
        # corpus-level isolation of the recovered template: best match per duplicate group
        gpeak: dict[int, float] = {}
        for i in range(n):
            g = int(groups_arr[i])
            gpeak[g] = max(gpeak.get(g, -1.0), float(peaks[i]))
        gp = np.fromiter(gpeak.values(), np.float32, len(gpeak))
        n_tight, n_loose = int((gp >= p.tau_hi).sum()), int((gp >= p.tau_lo).sum())
        dense_iso = n_tight / max(n_loose, 1)
        sg = len({int(groups_arr[o.image_index]) for o in occ})
        if sg < p.min_support + 1:  # the verified pattern must repeat as often as a seed had to
            n_low_support += 1
            continue
        # a trimmed edge core must be as foreign to the corpus as a seed, and dense verification must confirm the
        # seed cluster instead of spreading to generic look-alikes elsewhere
        if trimmed and (dense_iso < p.min_isolation or n_loose > 2 * len(np.unique(G[members]))):
            n_trim_not_isolated += 1
            continue
        cand = MinedPattern(
            pattern=tpl, occurrences=occ, seed_support=len(np.unique(G[members])),
            seed_support_loose=int(np.median(sup_lo[members])), isolation=float(np.median(iso[members])),
            tightness=float(np.mean([o.ncc for o in occ])), complexity=edge_density(tpl),
            consistency=float(comp.mean()), support_groups=sg, notes=notes,
            dense_tight_groups=n_tight, dense_loose_groups=n_loose, dense_isolation=float(dense_iso),
            image_peaks=peaks,
        )
        # the same pattern reached from several seeds (e.g. several corners): overlap must be mutual, so a small
        # pattern is never swallowed by a large generic one; the better-supported version is kept
        dup_idx = None
        for k, q in enumerate(patterns):
            qset = {(o.image_index, o.x // 4, o.y // 4) for o in q.occurrences}
            hits = sum(1 for o in occ if any((o.image_index, (o.x + dx) // 4, (o.y + dy) // 4) in qset
                                                for dx in range(-8, 9, 4) for dy in range(-8, 9, 4)))
            if hits >= 0.5 * len(occ) and hits >= 0.5 * len(q.occurrences):
                dup_idx = k
                break
        if dup_idx is None:
            patterns.append(cand)
        elif (cand.support_groups, cand.tightness) > (patterns[dup_idx].support_groups, patterns[dup_idx].tightness):
            patterns[dup_idx] = cand
    stats["n_refined"] = n_refined
    stats["n_seed_clusters_covered"] = n_covered
    stats["n_seed_clusters"] = n_formed
    stats["n_seed_clusters_verified"] = n_verifications
    stats["n_rejected_low_complexity"] = n_low_complexity
    stats["n_rejected_low_verified_support"] = n_low_support
    stats["n_rejected_trimmed_not_isolated"] = n_trim_not_isolated
    stats["n_clusters"] = len(patterns)
    return patterns, stats
