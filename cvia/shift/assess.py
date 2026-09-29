"""Batch-vs-reference distribution-shift assessment (SPEC section 3.4).

Question answered: *does this incoming image batch look like the declared clean reference, and if not, is the
difference consistent with operating conditions (drift) or does it carry signs of deliberate manipulation?*

Pipeline
--------
1. **Features** (:mod:`cvia.shift.features`): 18 interpretable global statistics per image (photometric,
   optical, spectral, content), standardised with the reference mean / SD.
   **Distinct views**: frames whose 16x16 content thumbnails correlate at >= ``duplicate_min_corr`` (a fixed
   camera, a burst of video frames) are one view. The statistics assume independent frames, so every one of
   them uses one representative per view; the merged frames are listed in the ``shift.input`` finding. A batch
   with fewer than ``min_batch_images`` distinct views is rejected with :class:`ShiftInputError` (one scene
   repeated 64 times is not a sample of a distribution). The repeated-pattern search keeps every frame and
   counts support per view (a duplicate cannot vouch for its twin, and a stamped twin is not dropped).
2. **Score** (:mod:`cvia.shift.mmd`): unbiased MMD^2 with an RBF kernel whose bandwidth is fixed from the
   reference (median heuristic); permutation p-value; bootstrap 95 % CI.
3. **Calibration**: the null distribution of every statistic is simulated from reference sub-batches of the
   incoming batch size versus the remaining reference (>= 200 draws, fixed seed); thresholds are 99th
   percentiles (false-alarm target 1 % per statistic). Calibrations are cached in memory, keyed by the
   reference manifest digest, the batch size and the parameters, so repeated assessments against the same
   reference only pay for the batch itself.
4. **Per-feature evidence**: effect size (SDs) and the two-sample KS statistic with a calibrated threshold.
5. **Manipulation indicators** (:mod:`cvia.shift.indicators`, :mod:`cvia.shift.patterns`): residual
   coherence (shared additive perturbation), repeated novel localised pattern (patch insertion), subset
   concentration (a minority of foreign frames). Frames that show one scene view defeat the first two by
   construction (the scene's own edges and structures repeat), so both are guarded by *content coherence*
   (low-frequency scene layout, calibrated on the same reference sub-batches): coherent residuals that are
   not more coherent than the content are reported as ``not_assessed``, and a novel pattern locked to one
   position in such frames is attributed to static scene structure (both blind spots are stated in the
   result).
6. **Attribution**: signature rules map the moved features to haze, low light, blur, sensor noise, scene
   content (land cover) and colour cast, with strengths in [0, 1] and the share of the shift they explain.
7. **Verdict** (exactly as SPEC): ``manipulation_indicators`` if any manipulation indicator triggers; else
   ``environmental_drift`` if the score exceeds its threshold and the shift is attributable; else
   ``unexplained_shift`` if the score exceeds its threshold; else ``no_material_shift``.

Honesty rules applied in the wording: a significant score is evidence of a *distribution difference*, drift is
not an attack, a manipulation indicator is evidence-based suspicion that warrants review (benign causes such
as sensor fixed-pattern noise or a new overlay cannot be excluded from pixels alone), and "no material shift"
means "not detected at the calibrated false-alarm level with this sample size", not "identical".

Resource bounds: images are area-downsampled to at most ``max_side`` px; references / batches larger than
the configured caps are deterministically sub-sampled (reported); only a bounded pool of reference images is
kept at pixel level; kernel and distance matrices are at most (N_ref + n)^2 float64.
"""

from __future__ import annotations

import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from cvia.config import get_settings
from cvia.core.artifacts import ArtifactStore
from cvia.core.canonical import digest_json
from cvia.core.findings import default_disposition, finding_id, utc_now_iso
from cvia.core.imageio import ImageLoadError
from cvia.core.schemas import (
    AssetRef,
    Evidence,
    Finding,
    Measurement,
    ReferenceSummary,
    ShiftAttribution,
    ShiftCalibration,
    ShiftExample,
    ShiftFeature,
    ShiftIndicator,
    ShiftResult,
    ShiftScore,
    Status,
)
from cvia.core.uris import shift_image_uri
from cvia.shift import indicators as ind
from cvia.shift import mmd
from cvia.shift.features import (
    FEATURES,
    N_FEATURES,
    ImageInputError,
    as_rgb_uint8,
    extract_features,
    prepare_image,
)
from cvia.shift.patterns import (
    DescriptorSet,
    NovelPattern,
    PatternSearchParams,
    allowed_reference_hits,
    describe,
    find_repeated_patterns,
    measure_reference_prevalence,
    position_locked_share,
)

DETECTOR_VERSION = "1.0"
REFERENCE_SET = "reference"

ImageItem = tuple[str, "Path | np.ndarray"]


class ShiftInputError(ValueError):
    """The inputs cannot support a calibrated assessment (too few readable images)."""


@dataclass(frozen=True)
class ShiftParams:
    """Every threshold / budget of the shift assessment (``as_dict()`` is recorded with the result)."""

    # image preparation and budgets
    max_side: int = 256  # images are area-downsampled so the longer side is at most this (px)
    max_reference_images: int = 1000  # larger references are deterministically sub-sampled
    max_batch_images: int = 1000  # larger batches are deterministically sub-sampled
    pixel_pool_images: int = 240  # reference images kept at pixel level (coherence null, pattern prevalence)
    pixel_batch_images: int = 400  # batch images analysed at pixel level (coherence, patterns)
    min_batch_images: int = 8  # distinct views (near-duplicate frames count once)
    min_reference_images: int = 24
    # frames whose 16x16 content thumbnails correlate at or above this are one view (fixed camera, video burst):
    # they are counted once by every statistic that assumes independent frames
    duplicate_min_corr: float = 0.97
    # statistics
    seed: int = 20260928
    n_null: int = 500  # reference sub-batch draws for calibration (>= 200)
    n_permutations: int = 500
    n_bootstrap: int = 200
    false_alarm: float = 0.01  # per-statistic false-alarm target -> 99th-percentile thresholds
    bandwidth_max_points: int = 1000
    knn_k: int = 5
    # residual coherence
    residual_radius: int = 1  # 3x3 box blur
    residual_max_side: int = 128  # centre crop of the residual grid
    min_shared_fraction: float = 0.005  # shared pattern must explain >= 0.5 % of residual energy
    # "one scene view": content coherence above its calibrated threshold AND a shared layout fraction >= this
    # (frames of one view: 0.83-0.94 measured; varied scenes incl. the bundled snow batch: <= 0.023)
    min_view_content_fraction: float = 0.1
    # repeated localised pattern
    pattern: PatternSearchParams = field(default_factory=PatternSearchParams)
    pattern_min_support_fraction: float = 0.05
    # in frames that share one scene view, a novel pattern sitting at one position in >= this share of its carrier
    # frames is attributed to static scene structure and not counted
    pattern_locked_share: float = 0.8
    # subset concentration
    subset_max_share: float = 0.5
    subset_min_images: int = 3
    subset_min_ratio: float = 1.5  # anomalous frames must lie, on geometric average, >= 1.5x beyond the radius
    # attribution / verdict / evidence
    min_factor_strength: float = 0.3
    min_explained_fraction: float = 0.6
    n_examples: int = 6

    def __post_init__(self) -> None:
        problems = []
        if self.n_null < 200 or self.n_permutations < 200:
            problems.append("n_null and n_permutations must be >= 200 for a 1 % false-alarm calibration")
        if self.n_bootstrap < 50:
            problems.append("n_bootstrap must be >= 50")
        if not 0.0 < self.false_alarm < 0.5:
            problems.append("false_alarm must be in (0, 0.5)")
        if self.max_side < 32 or self.residual_max_side < 16 or self.residual_radius < 1:
            problems.append("max_side must be >= 32, residual_max_side >= 16 and residual_radius >= 1")
        if self.min_batch_images < 4 or self.min_reference_images < 8:
            problems.append("min_batch_images must be >= 4 and min_reference_images >= 8")
        if self.max_batch_images < self.min_batch_images or self.max_reference_images < self.min_reference_images:
            problems.append("max_batch_images / max_reference_images must not be below the minimums")
        if self.pixel_pool_images < 0 or self.pixel_batch_images < 0 or self.bandwidth_max_points < 2:
            problems.append("pixel budgets must be >= 0 and bandwidth_max_points >= 2")
        if not 0.0 < self.duplicate_min_corr <= 1.0:
            problems.append("duplicate_min_corr must be in (0, 1]")
        if self.knn_k < 1 or self.subset_min_images < 1 or self.subset_min_ratio < 1.0:
            problems.append("knn_k and subset_min_images must be >= 1 and subset_min_ratio >= 1")
        if not 0.0 < self.subset_max_share <= 1.0 or not 0.0 <= self.min_shared_fraction < 1.0:
            problems.append("subset_max_share must be in (0, 1] and min_shared_fraction in [0, 1)")
        if not 0.0 < self.min_view_content_fraction <= 1.0:
            problems.append("min_view_content_fraction must be in (0, 1]")
        if not (0.0 <= self.min_factor_strength <= 1.0 and 0.0 <= self.min_explained_fraction <= 1.0):
            problems.append("min_factor_strength and min_explained_fraction must be in [0, 1]")
        if self.n_examples < 0 or not 0.0 <= self.pattern_min_support_fraction <= 1.0:
            problems.append("n_examples must be >= 0 and pattern_min_support_fraction in [0, 1]")
        if not 0.0 < self.pattern_locked_share <= 1.0:
            problems.append("pattern_locked_share must be in (0, 1]")
        if problems:
            raise ValueError("invalid ShiftParams: " + "; ".join(problems))

    @property
    def quantile(self) -> float:
        return 1.0 - self.false_alarm

    def as_dict(self) -> dict[str, Any]:
        d = {k: v for k, v in self.__dict__.items() if k != "pattern"}
        d["pattern"] = self.pattern.as_dict()
        return d

    def reference_key(self) -> str:
        keys = ("max_side", "max_reference_images", "pixel_pool_images", "seed", "bandwidth_max_points",
                "residual_radius", "residual_max_side", "duplicate_min_corr")
        return digest_json({**{k: getattr(self, k) for k in keys}, "pattern": self.pattern.as_dict()})


# ============================================================================================= image loading


@dataclass
class _Loaded:
    ids: list[str]
    features: np.ndarray  # (n, d)
    thumbs: np.ndarray  # (n, 256) float32 unit-norm content thumbnails (near-duplicates, content coherence)
    pixels: dict[int, np.ndarray]  # row index -> prepared uint8 image (bounded subset)
    sizes: list[tuple[int, int]]  # original (w, h)
    prepared_sizes: list[tuple[int, int]]  # prepared (w, h)
    skipped: list[tuple[str, str]]
    n_submitted: int
    subsampled: bool


def _select(n: int, cap: int, seed: int, tag: int) -> np.ndarray:
    if n <= cap:
        return np.arange(n)
    return np.sort(np.random.default_rng([seed, tag, n]).choice(n, cap, replace=False))


def _skip_note(skipped: list[tuple[str, str]]) -> str:
    """`` (N unusable, e.g. 'id': reason)`` for error messages, or an empty string."""
    if not skipped:
        return ""
    image_id, why = skipped[0]
    return f" ({len(skipped)} unusable, e.g. {image_id!r}: {why[:160]})"


def _check_ids(items: list[ImageItem], what: str) -> None:
    """Image ids address evidence (URIs, tables): they must be unique within a set."""
    seen: set[str] = set()
    for image_id, _src in items:
        key = str(image_id)
        if key in seen:
            raise ShiftInputError(f"duplicate image id {key!r} in the {what}; image ids must be unique within a set "
                                  f"because they address the evidence")
        seen.add(key)


def _load(items: list[ImageItem], cap: int, pixel_cap: int, p: ShiftParams, tag: int) -> _Loaded:
    limits = get_settings().limits  # decode bounds of the running mode (public mode: <= 1 MP, 1024 px side)
    sel = _select(len(items), cap, p.seed, tag)
    pix_rank = np.random.default_rng([p.seed, tag + 1, len(sel)]).permutation(len(sel))
    keep_pixels = {int(i) for i in pix_rank[:pixel_cap]}
    ids: list[str] = []
    feats: list[np.ndarray] = []
    thumbs: list[np.ndarray] = []
    pixels: dict[int, np.ndarray] = {}
    sizes: list[tuple[int, int]] = []
    psizes: list[tuple[int, int]] = []
    skipped: list[tuple[str, str]] = []
    for pos, k in enumerate(sel.tolist()):
        image_id, src = items[k]
        try:
            img = as_rgb_uint8(src, max_pixels=limits.max_image_pixels, max_side=limits.max_image_side)
            prep = prepare_image(img, p.max_side)
            f = extract_features(prep)
        except (ImageLoadError, ImageInputError, OSError, ValueError) as e:
            skipped.append((str(image_id), str(e)))
            continue
        row = len(ids)
        ids.append(str(image_id))
        feats.append(f)
        thumbs.append(ind.content_thumbnail(prep))
        sizes.append((int(img.shape[1]), int(img.shape[0])))
        psizes.append((int(prep.shape[1]), int(prep.shape[0])))
        if pos in keep_pixels:
            pixels[row] = prep
    x = np.stack(feats) if feats else np.zeros((0, N_FEATURES))
    th = np.stack(thumbs) if thumbs else np.zeros((0, ind.THUMB_SIZE * ind.THUMB_SIZE), np.float32)
    return _Loaded(ids, x, th, pixels, sizes, psizes, skipped, len(items), len(sel) < len(items))


# ============================================================================================= reference model + cache


@dataclass
class ReferenceModel:
    key: tuple
    ids: list[str]
    x: np.ndarray
    mean: np.ndarray
    std: np.ndarray
    z: np.ndarray
    bandwidth: float
    k_ref: np.ndarray
    d2_ref: np.ndarray
    pool_rows: list[int]  # rows of the reference kept at pixel level
    pool_images: list[np.ndarray]
    pool_thumbs: np.ndarray  # content thumbnails of the pool (content-coherence null)
    pool_desc: DescriptorSet
    pool_patterns: list[NovelPattern]  # isolated repeated patterns inside the reference itself (pattern null)
    sizes: list[tuple[int, int]]  # original (w, h) per reference row
    skipped: list[tuple[str, str]]
    n_submitted: int
    subsampled: bool
    residuals: dict[tuple[int, int], np.ndarray] = field(default_factory=dict)
    lock: threading.Lock = field(default_factory=threading.Lock)

    def residual_stack(self, grid: tuple[int, int], p: ShiftParams) -> np.ndarray:
        with self.lock:
            r = self.residuals.get(grid)
            if r is None:
                r = np.stack([ind.residual_vector(im, grid, p.residual_radius, p.residual_max_side).ravel()
                              for im in self.pool_images])
                self.residuals = {grid: r}  # keep only the latest grid (bounded memory)
            return r


@dataclass
class Calibration:
    mmd: mmd.MMDCalibration
    subset: ind.SubsetNull
    coherence: ind.CoherenceNull | None
    coherence_reason: str | None
    pattern_null: np.ndarray | None
    pattern_sub_batch: int
    pattern_reason: str | None


class _LRU:
    def __init__(self, maxsize: int):
        self.maxsize = maxsize
        self._d: OrderedDict = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key):
        with self._lock:
            if key in self._d:
                self._d.move_to_end(key)
                return self._d[key]
            return None

    def put(self, key, value) -> None:
        with self._lock:
            self._d[key] = value
            self._d.move_to_end(key)
            while len(self._d) > self.maxsize:
                self._d.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._d.clear()


_REFERENCE_CACHE = _LRU(2)
_CALIBRATION_CACHE = _LRU(16)


def clear_calibration_cache() -> None:
    """Drop cached reference models and calibrations (tests / memory pressure)."""
    _REFERENCE_CACHE.clear()
    _CALIBRATION_CACHE.clear()


def _reference_cache_key(reference: list[ImageItem], summary: ReferenceSummary, p: ShiftParams) -> tuple | None:
    """Cache only when the caller vouches for the content with a manifest digest (file hashes). The decode
    limits of the running mode are part of the key (they decide which reference images are usable)."""
    if not summary.manifest_sha256:
        return None
    limits = get_settings().limits
    return (summary.manifest_sha256, digest_json([str(i) for i, _ in reference]), p.reference_key(),
            limits.max_image_pixels, limits.max_image_side)


def _build_reference(reference: list[ImageItem], p: ShiftParams, key: tuple) -> ReferenceModel:
    lo = _load(reference, p.max_reference_images, p.pixel_pool_images, p, tag=11)
    n = len(lo.ids)
    if n < p.min_reference_images:
        raise ShiftInputError(
            f"the reference has {n} readable images; at least {p.min_reference_images} are needed to calibrate "
            f"false-alarm thresholds{_skip_note(lo.skipped)}")
    mean = lo.features.mean(axis=0)
    std = mmd.safe_std(lo.features)
    z = mmd.standardise(lo.features, mean, std)
    bw = mmd.median_bandwidth(z, p.bandwidth_max_points, p.seed)
    d2 = mmd.sq_dists(z, z)
    k = np.exp(-d2 / (2.0 * bw * bw))
    rows = sorted(lo.pixels)
    pool = [lo.pixels[r] for r in rows]
    pool_thumbs = lo.thumbs[rows] if rows else np.zeros((0, lo.thumbs.shape[1]), np.float32)
    groups = ind.duplicate_groups_from_thumbnails(pool_thumbs, p.duplicate_min_corr)
    pool_desc = describe(pool, groups, p.pattern.mining)
    pool_patterns, _ = find_repeated_patterns(pool, groups, p.pattern, ref=None)
    return ReferenceModel(key=key, ids=lo.ids, x=lo.features, mean=mean, std=std, z=z, bandwidth=bw, k_ref=k, d2_ref=d2,
                          pool_rows=rows, pool_images=pool, pool_thumbs=pool_thumbs, pool_desc=pool_desc,
                          pool_patterns=pool_patterns, sizes=lo.sizes, skipped=lo.skipped,
                          n_submitted=lo.n_submitted, subsampled=lo.subsampled)


_BUILD_LOCK = threading.Lock()  # one reference build at a time (bounded memory, no duplicate work)


def _get_reference(reference: list[ImageItem], summary: ReferenceSummary,
                   p: ShiftParams) -> tuple[ReferenceModel, bool]:
    key = _reference_cache_key(reference, summary, p)
    if key is None:
        with _BUILD_LOCK:
            return _build_reference(reference, p, ("uncached",)), False
    hit = _REFERENCE_CACHE.get(key)
    if hit is not None:
        return hit, True
    with _BUILD_LOCK:
        hit = _REFERENCE_CACHE.get(key)  # built by a concurrent caller while we waited
        if hit is not None:
            return hit, True
        model = _build_reference(reference, p, key)
        _REFERENCE_CACHE.put(key, model)
    return model, False


def _pattern_null(ref: ReferenceModel, m: int, p: ShiftParams) -> np.ndarray:
    """Null of the novel-pattern indicator from reference sub-batches (zero if the reference has no clusters)."""
    n_pool = len(ref.pool_images)
    if not ref.pool_patterns:
        return np.zeros(p.n_null)
    occ = np.zeros((len(ref.pool_patterns), n_pool))
    for c, q in enumerate(ref.pool_patterns):
        occ[c, sorted(q.image_set())] = 1.0
    rng = np.random.default_rng([p.seed, 0xFA7, m])
    masks = mmd.random_splits(rng, n_pool, m, p.n_null)
    k_s = masks.astype(np.float64) @ occ.T  # (draws, clusters)
    k_r = (~masks).astype(np.float64) @ occ.T
    b = k_s / m
    allowed = np.maximum(1.0, np.floor(p.pattern.novelty_ratio * b * (n_pool - m)))
    novel = (k_r <= allowed) & (k_s >= p.pattern.mining.min_support)
    return np.where(novel, b, 0.0).max(axis=1)


def _get_calibration(ref: ReferenceModel, n_batch: int, n_pixels: int, grid: tuple[int, int] | None,
                     p: ShiftParams) -> tuple[Calibration, bool]:
    """Calibration for ``n_batch`` distinct views, ``n_pixels`` of which are analysed at pixel level."""
    key = (ref.key, n_batch, n_pixels, grid, digest_json(p.as_dict()))
    hit = _CALIBRATION_CACHE.get(key) if ref.key[0] != "uncached" else None
    if hit is not None:
        return hit, True
    q = p.quantile
    cal_mmd = mmd.calibrate_mmd(ref.z, ref.k_ref, n_batch, p.n_null, q, p.seed)
    sub = ind.subset_null(ref.d2_ref, cal_mmd.masks, p.knn_k, q)
    n_pool = len(ref.pool_images)
    coh, coh_reason = None, None
    m_pix = int(max(2, min(n_pixels, n_pool // 2)))
    if grid is None or n_pixels < 4:
        coh_reason = (f"only {n_pixels} distinct batch views could be analysed at pixel level (at least 4 are "
                      f"needed)")
    elif n_pool < 8:
        coh_reason = f"only {n_pool} reference images are available at pixel level (at least 8 are needed)"
    else:
        coh = ind.coherence_null(ref.residual_stack(grid, p), ref.pool_thumbs, m_pix, p.n_null, q, p.seed)
    pat_null, pat_reason = None, None
    min_imgs = p.pattern.mining.min_support + 1
    if n_pixels < min_imgs:
        pat_reason = (f"only {n_pixels} distinct batch views could be analysed at pixel level; a repeated pattern "
                      f"needs at least {min_imgs}")
    elif n_pool < 8:
        pat_reason = f"only {n_pool} reference images are available at pixel level (at least 8 are needed)"
    else:
        pat_null = _pattern_null(ref, m_pix, p)
    cal = Calibration(cal_mmd, sub, coh, coh_reason, pat_null, m_pix, pat_reason)
    if ref.key[0] != "uncached":
        _CALIBRATION_CACHE.put(key, cal)
    return cal, False


# ============================================================================================= helpers


def _q(values: np.ndarray, q: float) -> float:
    return float(np.quantile(values, q)) if len(values) else 0.0


def _hist(values: np.ndarray, observed: float, threshold: float, unit: str, bins: int = 20) -> dict[str, Any]:
    lo, hi = float(values.min()), float(values.max())
    if hi - lo < 1e-12:
        hi = lo + 1e-6
    counts, edges = np.histogram(values, bins=bins, range=(lo, hi))
    centres = 0.5 * (edges[1:] + edges[:-1])
    return {"type": "hist", "labels": [float(c) for c in centres], "values": [int(c) for c in counts],
            "threshold": float(threshold), "unit": unit, "observed": float(observed),
            "bin_edges": [float(e) for e in edges], "n_draws": len(values)}


def _img_data(uri: str | None, size: tuple[int, int], regions: list[dict] | None = None) -> dict[str, Any]:
    return {"image_uri": uri, "width": int(size[0]), "height": int(size[1]), "annotations": [],
            "regions": regions or []}


def _exceedance(value: float, null_mean: float, threshold: float) -> float:
    span = threshold - null_mean
    return float((value - null_mean) / span) if span > 1e-12 else float("inf") if value > threshold else 0.0


def _manip_confidence(exceedance: float) -> float:
    """Confidence of a manipulation indicator finding: grows with how far the value exceeds its calibrated
    threshold, capped at 0.65 — below the quarantine policy (0.7) because benign causes cannot be excluded
    from pixels alone, so the disposition is review."""
    return float(min(0.65, 0.35 + 0.1 * min(max(exceedance, 0.0), 3.0)))


def _fmt(x: float) -> str:
    """Compact number for sentences (4 decimals, scientific notation for very small / large values)."""
    if x == 0:
        return "0"
    if 1e-3 <= abs(x) < 1e4:
        return f"{x:.4f}"
    return f"{x:.2e}"


def _p_text(pv: float, n_perm: int) -> str:
    floor = 1.0 / (n_perm + 1)
    if pv <= floor + 1e-12:
        return f"permutation p = {pv:.4f}, the smallest attainable with {n_perm} permutations"
    return f"permutation p = {pv:.4f} over {n_perm} permutations"


# ============================================================================================= main


def assess_shift(reference: list[ImageItem], batch: list[ImageItem], reference_summary: ReferenceSummary,
                 batch_summary: ReferenceSummary, shift_id: str, store: ArtifactStore | None = None,
                 params: ShiftParams | None = None, batch_description: str = "",
                 uri_fn: Callable[[str, str], str] | None = None) -> ShiftResult:
    """Assess an incoming batch against the declared clean reference. See the module docstring.

    Raises :class:`ShiftInputError` (a ``ValueError``) with a concrete reason when the inputs cannot support a
    calibrated assessment: no or too few readable reference images, too few readable batch images or distinct
    batch views, or an image id that occurs twice within a set.
    """
    t0 = time.perf_counter()
    p = params or ShiftParams()
    if p.n_null < 200 or p.n_permutations < 200:
        raise ValueError("n_null and n_permutations must be >= 200 for a 1 % false-alarm calibration")
    uri = uri_fn or shift_image_uri
    q = p.quantile
    reference = list(reference or [])
    batch = list(batch or [])
    if not reference:
        raise ShiftInputError("no reference images were supplied; a shift assessment needs a declared clean "
                              "reference set to compare the batch with")
    if len(batch) < p.min_batch_images:  # fail fast, before the reference is built
        raise ShiftInputError(f"the batch has {len(batch)} images; at least {p.min_batch_images} are needed for a "
                              f"calibrated comparison")
    _check_ids(reference, "reference")
    _check_ids(batch, "batch")

    ref, ref_cached = _get_reference(reference, reference_summary, p)
    n_ref = len(ref.ids)
    if n_ref < p.min_reference_images:  # a cached model may have been built under a lower minimum
        raise ShiftInputError(f"the reference has {n_ref} readable images; at least {p.min_reference_images} are "
                              f"needed to calibrate false-alarm thresholds")
    t_ref = time.perf_counter()
    bl = _load(batch, p.max_batch_images, p.pixel_batch_images, p, tag=23)
    t_load = time.perf_counter()
    n_frames = len(bl.ids)
    if n_frames < p.min_batch_images:
        raise ShiftInputError(f"the batch has {n_frames} readable images; at least {p.min_batch_images} are needed "
                              f"for a calibrated comparison{_skip_note(bl.skipped)}")
    # Distinct views: near-duplicate frames (a fixed camera, a burst of video frames) are not independent samples;
    # every statistic that assumes independent frames uses one representative (the first frame) per view.
    groups = ind.duplicate_groups_from_thumbnails(bl.thumbs, p.duplicate_min_corr)
    vr = np.asarray(sorted(set(groups)), np.int64)
    n = len(vr)
    if n < p.min_batch_images:
        raise ShiftInputError(
            f"the batch has {n_frames} readable images but only {n} distinct views (near-duplicate frames, e.g. from "
            f"a fixed camera or a burst of video frames, are counted once); at least {p.min_batch_images} distinct "
            f"views are needed for a calibrated comparison")
    pix_rows = sorted(bl.pixels)  # frames analysed at pixel level (pattern search counts support per view)
    pix_groups = [groups[r] for r in pix_rows]
    coh_rows: list[int] = []  # one frame per distinct view among them (residual and content coherence)
    seen_groups: set[int] = set()
    for r, g in zip(pix_rows, pix_groups):
        if g not in seen_groups:
            seen_groups.add(g)
            coh_rows.append(r)
    coh_imgs = [bl.pixels[r] for r in coh_rows]
    grid = ind.modal_shape([im.shape[:2] for im in coh_imgs]) if coh_imgs else None
    cal, cal_cached = _get_calibration(ref, n, len(coh_rows), grid, p)
    t_cal = time.perf_counter()

    # ---------------------------------------------------------------- multivariate score (distinct views)
    xb = bl.features[vr]
    zb = mmd.standardise(xb, ref.mean, ref.std)
    zb = np.nan_to_num(zb, nan=0.0, posinf=1e6, neginf=-1e6)
    pooled = np.concatenate([zb, ref.z], axis=0)
    k_pool = mmd.rbf_kernel(pooled, pooled, ref.bandwidth)
    u = np.zeros((1, n + n_ref))
    u[0, :n] = 1.0
    observed = float(mmd.mmd2_weighted(k_pool, u, 1.0 - u)[0])
    rng = np.random.default_rng([p.seed, 0xB47C, n, n_ref])
    p_value, _ = mmd.permutation_pvalue(k_pool, n, observed, p.n_permutations, rng)
    ci_lo, ci_hi, _ = mmd.bootstrap_ci(k_pool, n, p.n_bootstrap, rng)
    del k_pool
    thr = cal.mmd.threshold
    score_exceeds = observed > thr

    # ---------------------------------------------------------------- per-feature evidence
    ks = mmd.ks_statistic(zb, ref.z)
    shifted = ks > cal.mmd.ks_thresholds
    effects = zb.mean(axis=0)
    n_shifted = int(shifted.sum())
    features = [ShiftFeature(
        name=f.name, group=f.group, description=f.description, ref_mean=float(ref.mean[i]),
        ref_std=float(ref.std[i]), batch_mean=float(xb[:, i].mean()), effect_size=float(effects[i]),
        ks_stat=float(ks[i]), ks_threshold=float(cal.mmd.ks_thresholds[i]), shifted=bool(shifted[i]),
    ) for i, f in enumerate(FEATURES)]
    attr = ind.attribute(effects, shifted, p.min_factor_strength)

    # ---------------------------------------------------------------- per-view anomaly (examples, subset)
    d2_br = mmd.sq_dists(zb, ref.z)
    knn = ind.kth_nn(d2_br, cal.subset.k)
    nearest = np.argmin(d2_br, axis=1)
    anomalous = knn > cal.subset.tau
    n_anom = int(anomalous.sum())
    share = n_anom / n
    excess = ind.anomaly_excess(knn, cal.subset.tau)
    excess_thr = _q(cal.subset.excess, q)
    gm_ratio = float(np.exp(np.mean(np.log(knn[anomalous] / cal.subset.tau)))) if n_anom else 0.0
    subset_detail: dict[str, Any] = {"share": share, "n_anomalous": n_anom, "tau": cal.subset.tau,
                                     "excess": excess, "gm_ratio": gm_ratio,
                                     "null_share_p99": _q(cal.subset.shares, q)}
    subset_trig = False
    if (excess > excess_thr and n_anom >= p.subset_min_images and share <= p.subset_max_share
            and gm_ratio >= p.subset_min_ratio):
        rest = ~anomalous
        n_rest = int(rest.sum())
        k_rest = mmd.rbf_kernel(np.concatenate([zb[rest], ref.z]), np.concatenate([zb[rest], ref.z]), ref.bandwidth)
        ur = np.zeros((1, n_rest + n_ref))
        ur[0, :n_rest] = 1.0
        rest_mmd = float(mmd.mmd2_weighted(k_rest, ur, 1.0 - ur)[0])
        del k_rest
        cal_rest = mmd.calibrate_mmd(ref.z, ref.k_ref, n_rest, 200, q, p.seed)
        subset_detail.update(remainder_mmd2=rest_mmd, remainder_threshold=cal_rest.threshold, n_remainder=n_rest)
        subset_trig = rest_mmd <= cal_rest.threshold
    subset_detail["triggered"] = subset_trig

    # ---------------------------------------------------------------- residual coherence (distinct views)
    coh_val, coh_rho, coh_thr, coh_null_mean = 0.0, 0.0, 0.0, 0.0
    coh_trig = coh_confounded = shared_view = False
    content: dict[str, float] = {}
    coh_carriers: list[tuple[int, float]] = []
    mean_res: np.ndarray | None = None
    n_coh = len(coh_rows)
    if cal.coherence is not None and grid is not None:
        res = np.stack([ind.residual_vector(im, grid, p.residual_radius, p.residual_max_side) for im in coh_imgs])
        rshape = res.shape[1:]
        res2 = res.reshape(len(res), -1)
        del res
        m_c = cal.coherence.sub_batch
        coh_val, coh_rho = ind.coherence(res2)
        coh_null_mean = cal.coherence.mean
        coh_thr = ind.scaled_threshold(cal.coherence.values, m_c, n_coh, q, p.min_shared_fraction)
        # confound guard: frames of one view share edges, so their residuals add coherently without any
        # additive pattern; the same statistic on low-frequency content thumbnails tells the two apart
        ct_val, ct_rho = ind.coherence(bl.thumbs[coh_rows])
        ct_thr = ind.scaled_threshold(cal.coherence.content_values, m_c, n_coh, q)
        content = {"value": ct_val, "rho": ct_rho, "threshold": ct_thr,
                   "null_mean": float(cal.coherence.content_values.mean())}
        exceeds = coh_val > coh_thr
        # "one scene view": layout coherent beyond the reference null and by a practically relevant amount
        shared_view = bool(ct_val > ct_thr and ct_rho >= p.min_view_content_fraction)
        coh_confounded = bool(exceeds and shared_view and ct_rho >= coh_rho)
        coh_trig = bool(exceeds and not coh_confounded)
        corr = ind.loo_correlation(res2)
        order = np.argsort(-corr, kind="stable")
        coh_carriers = [(int(coh_rows[j]), float(corr[j])) for j in order if corr[j] > cal.coherence.corr_threshold]
        mean_res = res2.mean(axis=0).reshape(rshape)
        del res2

    # ---------------------------------------------------------------- repeated novel pattern (all frames)
    pat_val, pat_thr, pat_null_mean = 0.0, 0.0, 0.0
    pat_trig = False
    pat_best: NovelPattern | None = None
    pat_all: list[NovelPattern] = []
    pat_stats: dict[str, Any] = {}
    pat_locked: list[NovelPattern] = []
    if cal.pattern_null is not None:
        pix_imgs = [bl.pixels[r] for r in pix_rows]
        pat_all, pat_stats = find_repeated_patterns(pix_imgs, pix_groups, p.pattern, ref=ref.pool_desc)
        del pix_imgs
        # candidates in descending support; the reference is searched lazily (dense NCC is the dominant cost):
        # the first novel candidate is the indicator's pattern, later ones cannot change the value
        cands = sorted((c for c in pat_all if c.support_images >= p.pattern.mining.min_support),
                       key=lambda c: (-c.support_fraction, -c.support_images))
        for c in cands:
            if shared_view and position_locked_share(c) >= p.pattern_locked_share:
                pat_locked.append(c)  # static scene structure of a shared view: never counted
                continue
            measure_reference_prevalence([c], ref.pool_images, p.pattern)
            if c.novel:
                pat_best = c
                break
        pat_stats["reference_searches"] = sum(c.reference_scanned is not None for c in pat_all)
        pat_null_mean = float(cal.pattern_null.mean())
        pat_thr = max(_q(cal.pattern_null, q), p.pattern_min_support_fraction)
        if pat_best is not None:
            pat_val = float(pat_best.support_fraction)
        pat_trig = pat_best is not None and pat_val > pat_thr

    # ---------------------------------------------------------------- verdict
    manip_trig = coh_trig or pat_trig or subset_trig
    attributable = bool(attr.present) and attr.explained_fraction >= p.min_explained_fraction
    if manip_trig:
        verdict = "manipulation_indicators"
    elif score_exceeds and attributable:
        verdict = "environmental_drift"
    elif score_exceeds:
        verdict = "unexplained_shift"
    else:
        verdict = "no_material_shift"

    # ---------------------------------------------------------------- assemble
    bname = batch_summary.name
    ns = "shift-" + digest_json({"ref": reference_summary.manifest_sha256, "batch": batch_summary.manifest_sha256,
                                 "ids": bl.ids, "params": p.as_dict()})[:20]

    def b_uri(row: int) -> str:
        return uri(bname, bl.ids[row])

    def r_uri(row: int) -> str:
        return uri(REFERENCE_SET, ref.ids[row])

    if cal.coherence is None:
        coh_desc = f"Not assessed: {cal.coherence_reason}."
    elif coh_confounded:
        coh_desc = (f"Not assessed: the residual coherence {coh_val:.3f} exceeds its threshold, but the frames share "
                    f"low-frequency scene content (content coherence {content['value']:.3f} > {content['threshold']:.3f}, "
                    f"shared content fraction {content['rho']:.4f} >= residual fraction {coh_rho:.4f}), so a shared "
                    f"additive pattern cannot be separated from a shared view.")
    else:
        coh_desc = (f"n·‖mean residual‖² / mean ‖residual‖² of the high-pass residuals of {n_coh} distinct views; ≈1 for "
                    f"independent content, 1+(n−1)ρ when a pattern is added to every frame (ρ = {coh_rho:.4f} shared "
                    f"energy share; floor ρ ≥ {p.min_shared_fraction}). Can also arise from sensor fixed-pattern "
                    f"noise or a static overlay. Content coherence of the same views: {content['value']:.3f} "
                    f"(threshold {content['threshold']:.3f}).")
    coh_na = cal.coherence is None or coh_confounded
    indicators = [
        ShiftIndicator(
            name="distribution_score", label="Multivariate distribution score (MMD²)", kind="drift",
            value=observed, null_mean=float(cal.mmd.null_mmd.mean()), threshold=thr, triggered=score_exceeds,
            description=(f"Unbiased MMD² between batch and reference features; threshold = {int(q * 100)}th "
                         f"percentile of {cal.mmd.n_null} reference sub-batches of {cal.mmd.sub_batch} images.")),
        ShiftIndicator(
            name="shifted_features", label="Features individually shifted (KS)", kind="drift",
            value=float(n_shifted), null_mean=float(cal.mmd.null_shifted_counts.mean()),
            threshold=cal.mmd.shifted_count_threshold, triggered=n_shifted > cal.mmd.shifted_count_threshold,
            description=("Number of features whose KS statistic exceeds its calibrated threshold; the null "
                         "count shows how many flag by chance in a nominal batch.")),
        ShiftIndicator(
            name="residual_coherence",
            label="Residual coherence (shared additive pattern)" + (" — not assessed" if coh_na else ""),
            kind="manipulation", value=float(coh_val), null_mean=float(coh_null_mean), threshold=float(coh_thr),
            triggered=coh_trig, description=coh_desc),
        ShiftIndicator(
            name="repeated_pattern",
            label="Repeated novel localised pattern" + (" — not assessed" if cal.pattern_null is None else ""),
            kind="manipulation", value=float(pat_val), null_mean=float(pat_null_mean), threshold=float(pat_thr),
            triggered=pat_trig,
            description=(("Share of batch views (near-duplicates counted once) carrying the largest repeated, "
                          "isolated local pattern that the reference does not contain."
                          + (f" {len(pat_locked)} further repeated pattern(s) sit at one position in frames that "
                             f"share one scene view and were attributed to static scene structure (not counted)."
                             if pat_locked else ""))
                         if cal.pattern_null is not None else f"Not assessed: {cal.pattern_reason}.")),
        ShiftIndicator(
            name="subset_concentration", label="Shift concentrated in a subset of frames", kind="manipulation",
            value=float(excess), null_mean=float(cal.subset.mean), threshold=float(excess_thr),
            triggered=subset_trig,
            description=(f"Anomaly excess mean(max(0, ln(d/τ))) of the views' {cal.subset.k}-NN feature distances "
                         f"d beyond the conformal {int(q * 100)}% reference radius τ ({n_anom} of {n} views beyond "
                         f"τ, geometric-mean ratio {gm_ratio:.2f}). Triggers only when, in addition to exceeding the "
                         f"threshold, at least {p.subset_min_images} views lie beyond τ by a geometric-mean ratio "
                         f">= {p.subset_min_ratio}, they are a minority (<= {p.subset_max_share:.0%}) and removing "
                         f"them leaves a batch consistent with the reference.")),
    ]

    attribution = [ShiftAttribution(factor=r.label, strength=round(r.strength, 4), evidence=r.evidence)
                   for r in attr.factors if r.strength >= 0.05]

    # examples: most anomalous views with their nearest reference image
    order = np.argsort(-knn, kind="stable")[: p.n_examples]
    examples: list[ShiftExample] = []
    example_views: list[int] = []
    for j in order.tolist():
        row = int(vr[j])
        dev = np.argsort(-np.abs(zb[j]), kind="stable")[:3]
        parts = [f"{FEATURES[i].label} {zb[j, i]:+.1f} SD" for i in dev]
        ratio = float(knn[j] / cal.subset.tau) if cal.subset.tau > 0 else 0.0
        examples.append(ShiftExample(
            image_id=bl.ids[row], uri=b_uri(row), score=ratio,
            reason=(f"{cal.subset.k}-NN feature distance {ratio:.2f}x the reference anomaly radius "
                    f"({'outside' if anomalous[j] else 'inside'} the reference radius); largest "
                    f"deviations: " + "; ".join(parts)),
            nearest_reference_uri=r_uri(int(nearest[j]))))
        example_views.append(j)

    score = ShiftScore(statistic="MMD^2 (unbiased, RBF kernel, median-heuristic bandwidth fixed on the reference)",
                       value=observed, threshold=thr, p_value=float(p_value), n_permutations=p.n_permutations,
                       ci_low=ci_lo, ci_high=ci_hi, bandwidth=float(ref.bandwidth))
    cal_method = (f"Null distribution from {cal.mmd.n_null} random reference sub-batches of {cal.mmd.sub_batch} "
                  f"images vs the remaining {cal.mmd.n_rest} reference images (fixed seed {p.seed}); threshold = "
                  f"{int(q * 100)}th percentile; per-feature KS thresholds and indicator nulls from the same kind of "
                  f"draws.")
    if cal.mmd.sub_batch != n:
        cal_method += (f" The batch has {n} distinct views; null sub-batches are capped at {cal.mmd.sub_batch} so "
                       f"that at least half of the reference remains as comparison set.")
    if n != n_frames:
        cal_method += (f" The score uses {n} distinct views of the {n_frames} readable frames (near-duplicate frames "
                       f"counted once).")
    if ref.subsampled:
        cal_method += f" Reference deterministically sub-sampled to {n_ref} of {ref.n_submitted} images."
    calibration = ShiftCalibration(method=cal_method, n_null=cal.mmd.n_null, false_alarm_target=p.false_alarm,
                                   threshold=thr, null_quantiles=cal.mmd.quantiles(), batch_size=cal.mmd.sub_batch)

    ctx = _Ctx(p=p, q=q, n=n, n_frames=n_frames, n_ref=n_ref, ref=ref, bl=bl, vr=vr, groups=groups, cal=cal,
               observed=observed, thr=thr, p_value=p_value, ci=(ci_lo, ci_hi), attr=attr, features=features,
               indicators=indicators, verdict=verdict, score_exceeds=score_exceeds, b_uri=b_uri, r_uri=r_uri,
               bname=bname, batch_label=batch_description or bname, store=store, ns=ns,
               reference_summary=reference_summary, batch_summary=batch_summary, examples=examples,
               example_views=example_views, nearest=nearest, knn=knn, anomalous=anomalous, zb=zb,
               n_pix=len(pix_rows), content=content, coh_confounded=coh_confounded, n_pat_locked=len(pat_locked))
    findings: list[Finding] = []
    manip_findings: list[Finding] = []
    if cal.coherence is not None:
        if coh_trig:
            manip_findings.append(_coherence_finding(ctx, coh_val, coh_rho, coh_thr, coh_null_mean, coh_carriers,
                                                     mean_res, n_coh))
        elif coh_confounded:
            findings.append(_coherence_confounded_finding(ctx, coh_val, coh_rho, coh_thr, n_coh))
    else:
        findings.append(_not_assessed(ctx, "shift.residual_coherence", "Residual coherence not assessed",
                                      cal.coherence_reason or ""))
    if cal.pattern_null is not None:
        if pat_trig and pat_best is not None:
            manip_findings.append(_pattern_finding(ctx, pat_best, pat_val, pat_thr, pat_null_mean, pix_rows,
                                                   pat_stats))
    else:
        findings.append(_not_assessed(ctx, "shift.repeated_pattern", "Repeated-pattern search not assessed",
                                      cal.pattern_reason or ""))
    if subset_trig:
        manip_findings.append(_subset_finding(ctx, excess, excess_thr, subset_detail))
    main = _distribution_finding(ctx, manip_findings, indicators)
    findings = [main, *manip_findings, *findings]
    if bl.skipped or ref.skipped or bl.subsampled or len(pix_rows) < n_frames or n < n_frames:
        findings.append(_input_finding(ctx))

    verdict_summary = _verdict_summary(ctx, indicators, manip_findings)
    uncertainty = _uncertainty(ctx, coh_trig)

    result = ShiftResult(
        shift_id=shift_id, created_at=utc_now_iso(), reference=reference_summary, batch=batch_summary,
        batch_description=batch_description, score=score, calibration=calibration, features=features,
        indicators=indicators, verdict=verdict, verdict_summary=verdict_summary, attribution=attribution,
        examples=examples, uncertainty=uncertainty, findings=findings,
    )
    t_end = time.perf_counter()
    result.runtime_s = round(t_end - t0, 3)
    result.result_digest = result_digest(result)
    _LAST_TIMINGS.clear()
    _LAST_TIMINGS.update(reference_s=round(t_ref - t0, 3), batch_features_s=round(t_load - t_ref, 3),
                         calibration_s=round(t_cal - t_load, 3), analysis_s=round(t_end - t_cal, 3),
                         total_s=result.runtime_s, reference_cached=ref_cached, calibration_cached=cal_cached)
    return result


_LAST_TIMINGS: dict[str, Any] = {}


def last_timings() -> dict[str, Any]:
    """Timing breakdown of the most recent assessment in this process (diagnostics only)."""
    return dict(_LAST_TIMINGS)


def result_digest(result: ShiftResult) -> str:
    """Digest of the result content, excluding identifiers, timestamps and runtime (SPEC rule 6)."""
    d = result.model_dump(mode="json")
    for k in ("shift_id", "created_at", "runtime_s", "result_digest"):
        d.pop(k, None)
    return digest_json(d)


# ============================================================================================= findings


@dataclass
class _Ctx:
    """Everything the finding builders need. ``bl`` rows index all readable batch frames; ``zb``, ``knn``,
    ``nearest``, ``anomalous`` and ``example_views`` index the distinct views, whose frame rows are ``vr``."""

    p: ShiftParams
    q: float
    n: int  # distinct views
    n_frames: int  # readable frames
    n_ref: int
    ref: ReferenceModel
    bl: _Loaded
    vr: np.ndarray  # view index -> frame row (representative)
    groups: list[int]  # frame row -> representative frame row
    cal: Calibration
    observed: float
    thr: float
    p_value: float
    ci: tuple[float, float]
    attr: ind.Attribution
    features: list[ShiftFeature]
    indicators: list[ShiftIndicator]
    verdict: str
    score_exceeds: bool
    b_uri: Callable[[int], str]
    r_uri: Callable[[int], str]
    bname: str
    batch_label: str
    store: ArtifactStore | None
    ns: str
    reference_summary: ReferenceSummary
    batch_summary: ReferenceSummary
    examples: list[ShiftExample]
    example_views: list[int]
    nearest: np.ndarray
    knn: np.ndarray
    anomalous: np.ndarray
    zb: np.ndarray
    n_pix: int  # frames analysed at pixel level
    content: dict[str, float]  # content coherence of the coherence views (empty when not computed)
    coh_confounded: bool
    n_pat_locked: int  # novel patterns attributed to static scene structure of a shared view

    def sample_text(self) -> str:
        if self.n == self.n_frames:
            return f"{self.n} batch images"
        return f"{self.n} distinct batch views (of {self.n_frames} frames; near-duplicates counted once)"

    def batch_asset(self) -> AssetRef:
        return AssetRef(kind="image_batch", id=self.bname, label=self.batch_label)

    def image_asset(self, row: int) -> AssetRef:
        return AssetRef(kind="image", id=self.bl.ids[row], label=self.bname, uri=self.b_uri(row))

    def fid(self, detector: str) -> str:
        return finding_id(detector, self.reference_summary.manifest_sha256, self.batch_summary.manifest_sha256,
                          self.bname)

    def put_png(self, name: str, arr: np.ndarray) -> str | None:
        if self.store is None:
            return None
        return self.store.put_png(self.ns, name, arr)

    def scale_box(self, row: int, x: float, y: float, w: float, h: float) -> list[float]:
        """Box on the prepared image -> original pixel coordinates."""
        (ow, oh), (pw, ph) = self.bl.sizes[row], self.bl.prepared_sizes[row]
        sx, sy = ow / pw, oh / ph
        return [round(x * sx, 2), round(y * sy, 2), round(w * sx, 2), round(h * sy, 2)]


def _severity_for(verdict: str, manip: list[Finding]) -> str:
    if verdict == "manipulation_indicators":
        order = {"info": 0, "low": 1, "medium": 2, "high": 3, "critical": 4}
        return max((f.severity for f in manip), key=lambda s: order[str(s)])
    return {"environmental_drift": "medium", "unexplained_shift": "medium"}.get(verdict, "info")


def _distribution_finding(c: _Ctx, manip: list[Finding], indicators: list[ShiftIndicator]) -> Finding:
    p = c.p
    verdict = c.verdict
    sev = _severity_for(verdict, manip)
    expl = c.attr.explained_fraction
    if verdict == "manipulation_indicators":
        conf = max(f.confidence for f in manip)
        title = f"Manipulation indicators in {c.batch_label}"
    elif verdict == "environmental_drift":
        conf = float(min(0.95, (1.0 - c.p_value) * (0.5 + 0.5 * expl)))
        top = [r.label for r in c.attr.factors if r.key in c.attr.present][:2]
        title = f"Environmental drift in {c.batch_label}: " + " + ".join(top)
    elif verdict == "unexplained_shift":
        conf = float(min(0.9, (1.0 - c.p_value) * 0.8))
        title = f"Unexplained distribution shift in {c.batch_label}"
    else:
        conf = float(np.clip(1.0 - 0.5 * c.observed / c.thr, 0.5, 0.95)) if c.thr > 0 else 0.5
        title = f"No material distribution shift detected in {c.batch_label}"
    reason = (f"Measured the unbiased MMD² between {c.sample_text()} and {c.n_ref} reference images on 18 "
              f"standardised image features: {_fmt(c.observed)} vs calibrated threshold {_fmt(c.thr)} "
              f"({int(c.q * 100)}th percentile of reference sub-batches; {_p_text(c.p_value, p.n_permutations)}; "
              f"95% bootstrap CI [{_fmt(c.ci[0])}, {_fmt(c.ci[1])}]). "
              f"{sum(f.shifted for f in c.features)} of {len(c.features)} features shifted individually (KS). ")
    if verdict == "environmental_drift":
        reason += (f"The moved features match imaging-condition / scene signatures that explain "
                   f"{expl:.0%} of the shift. Drift is not an attack, but a model validated on the reference is "
                   f"not validated for these conditions.")
    elif verdict == "unexplained_shift":
        reason += (f"No condition signature explains the shift well enough (explained {expl:.0%} < "
                   f"{p.min_explained_fraction:.0%}); the cause needs review before the batch is relied upon.")
    elif verdict == "manipulation_indicators":
        reason += ("At least one manipulation indicator exceeded its calibrated threshold (see the related "
                   "findings). This is evidence-based suspicion that warrants review, not proof of an attack.")
    else:
        reason += ("The batch is statistically consistent with the reference at the 1% false-alarm level; small "
                   "shifts can go undetected at this sample size.")
    measurements = [
        Measurement(name="mmd2", value=c.observed, threshold=c.thr, comparator=">", unit="MMD²",
                    description="batch vs reference, unbiased estimator"),
        Measurement(name="p_value", value=c.p_value, threshold=c.p.false_alarm, comparator="<",
                    description=f"permutation test, {p.n_permutations} permutations"),
        Measurement(name="mmd2_ci_low", value=c.ci[0], description="95% bootstrap CI lower bound"),
        Measurement(name="mmd2_ci_high", value=c.ci[1], description="95% bootstrap CI upper bound"),
        Measurement(name="bandwidth", value=float(c.ref.bandwidth),
                    description="RBF bandwidth (median heuristic on the reference, fixed)"),
        Measurement(name="n_batch", value=c.n, description="distinct batch views used by the statistics"),
        Measurement(name="n_batch_frames", value=c.n_frames, description="readable batch frames"),
        Measurement(name="n_reference", value=c.n_ref),
        Measurement(name="shifted_features", value=int(sum(f.shifted for f in c.features)),
                    threshold=float(c.cal.mmd.shifted_count_threshold), comparator=">",
                    description="features with KS above their calibrated threshold (null 99th percentile shown)"),
        Measurement(name="explained_fraction", value=round(expl, 4), threshold=p.min_explained_fraction,
                    comparator=">=", description="share of the shift consistent with attributed factors"),
    ]
    evidence = [
        Evidence(kind="chart", title="Calibrated null distribution of MMD²",
                 description=(f"MMD² of {c.cal.mmd.n_null} reference sub-batches ({c.cal.mmd.sub_batch} images) vs "
                              f"the remaining reference; threshold = {int(c.q * 100)}th percentile; observed = this "
                              f"batch (max of null draws {_fmt(float(c.cal.mmd.null_mmd.max()))})."),
                 data=_hist(c.cal.mmd.null_mmd, c.observed, c.thr, "MMD²")),
        Evidence(kind="table", title="Per-feature shift",
                 description="Effect = (batch mean - reference mean) / reference SD; KS threshold calibrated per "
                             "feature on reference sub-batches.",
                 data={"columns": ["feature", "group", "reference mean", "reference SD", "batch mean",
                                   "effect (SD)", "KS", "KS threshold", "shifted"],
                       "rows": [[f.name, f.group, round(f.ref_mean, 5), round(f.ref_std, 5), round(f.batch_mean, 5),
                                 round(f.effect_size, 3), round(f.ks_stat, 4), round(f.ks_threshold, 4), f.shifted]
                                for f in c.features]}),
        Evidence(kind="table", title="Indicators",
                 data={"columns": ["indicator", "kind", "value", "null mean", "threshold", "triggered"],
                       "rows": [[i.label, i.kind, round(i.value, 6), round(i.null_mean, 6), round(i.threshold, 6),
                                 i.triggered] for i in indicators]}),
    ]
    strengths = [(r.label, r.strength) for r in c.attr.factors if r.strength > 0]
    if strengths:
        evidence.append(Evidence(
            kind="chart", title="Attribution factor strengths",
            description=(f"Signature match of the moved features (factor counted when strength >= "
                         f"{p.min_factor_strength}); explained share of the shift: {expl:.0%}."),
            data={"type": "bar", "labels": [s[0] for s in strengths], "values": [round(s[1], 4) for s in strengths],
                  "threshold": p.min_factor_strength, "unit": "strength"}))
    for ex, j in zip(c.examples[:3], c.example_views[:3]):
        row = int(c.vr[j])
        ref_row = int(c.nearest[j])
        evidence.append(Evidence(
            kind="image_pair", title="Anomalous frame vs nearest reference image",
            description=ex.reason, assets=[c.image_asset(row)],
            data={"left": _img_data(ex.uri, c.bl.sizes[row]),
                  "right": _img_data(ex.nearest_reference_uri, c.ref.sizes[ref_row]),
                  "caption": f"{ex.image_id} (batch) vs {c.ref.ids[ref_row]} (nearest reference in feature space)"}))
    return Finding(
        id=c.fid("shift.distribution"), capability="shift", detector="shift.distribution",
        detector_version=DETECTOR_VERSION, title=title, reason=reason, assets=[c.batch_asset()],
        measurements=measurements, evidence=evidence, severity=sev, confidence=round(conf, 4),
        disposition=default_disposition(sev, conf), access_required="data",
        tags=["shift", c.verdict], related=[f.id for f in manip])


def _coherence_finding(c: _Ctx, value: float, rho: float, thr: float, null_mean: float,
                       carriers: list[tuple[int, float]], mean_res: np.ndarray | None, n_pix: int) -> Finding:
    exc = _exceedance(value, null_mean, thr)
    conf = _manip_confidence(exc)
    sev = "high"
    vis_uri = c.put_png("mean_residual.png", ind.residual_visual(mean_res)) if mean_res is not None else None
    ct = c.content
    if ct and ct["value"] > ct["threshold"]:
        content_txt = (f"The frames share some low-frequency scene layout (content coherence {ct['value']:.2f} > "
                       f"{ct['threshold']:.2f}), but less than they share the residual pattern (content fraction "
                       f"{ct['rho']:.4f} < residual fraction {rho:.4f}), so a shared view does not explain it. ")
    elif ct:
        content_txt = (f"The frames do not share scene layout (content coherence {ct['value']:.2f} <= "
                       f"{ct['threshold']:.2f}, reference mean {ct['null_mean']:.2f}), so a repeated view does not "
                       f"explain it. ")
    else:
        content_txt = ""
    reason = (f"The high-pass residuals of {n_pix} distinct frames add coherently: coherence {value:.2f} vs "
              f"threshold {thr:.3f} (reference sub-batches: mean {null_mean:.3f}); a single pattern shared by the "
              f"frames explains {rho:.1%} of their residual energy, and {len(carriers)} of {n_pix} frames "
              f"individually correlate with it beyond the reference 99th percentile. Independent content and noise "
              f"do not produce this. {content_txt}It is consistent with a universal (image-agnostic) additive "
              f"perturbation, but also with sensor fixed-pattern noise, a static overlay or lens contamination — "
              f"review the recovered pattern and the source of the batch before use.")
    ev = [
        Evidence(kind="chart", title="Residual coherence: reference null vs this batch",
                 description="Coherence of reference sub-batches (≈1 for independent residuals).",
                 data=_hist(c.cal.coherence.values if c.cal.coherence else np.zeros(1), value, thr, "coherence")),
        Evidence(kind="table", title="Frames carrying the shared residual pattern",
                 description="Leave-one-out correlation of each frame's residual with the mean of the others.",
                 data={"columns": ["image_id", "loo_correlation"],
                       "rows": [[c.bl.ids[r], round(v, 4)] for r, v in carriers[:25]]}),
    ]
    if vis_uri is not None and mean_res is not None:
        h, w = mean_res.shape
        ev.insert(0, Evidence(kind="image", title="Recovered shared residual (batch mean, amplified)",
                              description="Mean high-pass residual of the batch; ±3 RMS mapped to black/white.",
                              data=_img_data(vis_uri, (w, h))))
    assets = [c.batch_asset(), *[c.image_asset(r) for r, _ in carriers[:8]]]
    return Finding(
        id=c.fid("shift.residual_coherence"), capability="shift", detector="shift.residual_coherence",
        detector_version=DETECTOR_VERSION,
        title=f"Shared additive pattern across frames of {c.batch_label} (residual coherence)",
        reason=reason, assets=assets,
        measurements=[
            Measurement(name="residual_coherence", value=value, threshold=thr, comparator=">",
                        description="n·‖mean residual‖² / mean ‖residual‖²"),
            Measurement(name="shared_energy_fraction", value=round(rho, 6), threshold=c.p.min_shared_fraction,
                        comparator=">=", description="share of residual energy explained by the shared pattern"),
            Measurement(name="null_mean", value=null_mean, description="mean over reference sub-batches"),
            Measurement(name="carrier_frames", value=len(carriers), description=f"of {n_pix} analysed frames"),
            *_content_measurements(c),
        ],
        evidence=ev, severity=sev, confidence=round(conf, 4), disposition=default_disposition(sev, conf),
        access_required="data", tags=["shift", "manipulation_indicator", "universal_perturbation_suspected"])


def _content_measurements(c: _Ctx) -> list[Measurement]:
    ct = c.content
    if not ct:
        return []
    return [
        Measurement(name="content_coherence", value=round(ct["value"], 6), threshold=round(ct["threshold"], 6),
                    comparator=">", description="coherence of low-frequency content thumbnails (shared scene layout)"),
        Measurement(name="content_shared_fraction", value=round(ct["rho"], 6),
                    description="share of thumbnail energy common to the frames"),
    ]


def _coherence_confounded_finding(c: _Ctx, value: float, rho: float, thr: float, n_pix: int) -> Finding:
    ct = c.content
    reason = (f"Not assessed: the high-pass residuals of {n_pix} distinct frames are coherent ({value:.2f} vs "
              f"threshold {thr:.3f}; shared residual fraction {rho:.4f}), but the frames also share low-frequency "
              f"scene layout at least as strongly (content coherence {ct['value']:.2f} vs its reference threshold "
              f"{ct['threshold']:.2f}; shared content fraction {ct['rho']:.4f}). Frames of one view (a fixed "
              f"camera, a revisited scene) have coherent residuals because they show the same edges, so a shared "
              f"additive pattern (universal perturbation, fixed-pattern noise, overlay) cannot be separated from "
              f"shared scene structure with this batch. A perturbation added to frames of a single view is not "
              f"detected by this indicator; establish the batch source through provenance instead.")
    return Finding(
        id=c.fid("shift.residual_coherence"), capability="shift", detector="shift.residual_coherence",
        detector_version=DETECTOR_VERSION, title="Residual coherence not assessed: frames share one view",
        reason=reason, assets=[c.batch_asset()],
        measurements=[
            Measurement(name="residual_coherence", value=value, threshold=thr, comparator=">",
                        description="n·‖mean residual‖² / mean ‖residual‖²"),
            Measurement(name="shared_energy_fraction", value=round(rho, 6),
                        description="share of residual energy common to the frames"),
            *_content_measurements(c),
        ],
        evidence=[Evidence(kind="chart", title="Content coherence: reference null vs this batch",
                           description="Coherence of low-frequency content thumbnails over reference sub-batches.",
                           data=_hist(c.cal.coherence.content_values if c.cal.coherence else np.zeros(1),
                                      ct["value"], ct["threshold"], "content coherence"))],
        severity="info", confidence=0.0, disposition="accept", status=Status.NOT_ASSESSED, access_required="data",
        tags=["shift", "not_assessed", "shared_view"])


def _pattern_finding(c: _Ctx, pat: NovelPattern, value: float, thr: float, null_mean: float, pix_rows: list[int],
                     stats: dict) -> Finding:
    exc = _exceedance(value, null_mean, thr)
    conf = _manip_confidence(exc)
    sev = "high"
    tpl_uri = c.put_png("pattern.png", np.asarray(
        Image.fromarray(pat.template).resize((pat.template.shape[1] * 4, pat.template.shape[0] * 4), Image.NEAREST)))
    occ = sorted(pat.occurrences, key=lambda o: -o.ncc)
    patches = []
    image_ev = []
    carrier_rows: list[int] = []
    for k, o in enumerate(occ):
        row = pix_rows[o.image_index]
        if row not in carrier_rows:
            carrier_rows.append(row)
        box = c.scale_box(row, o.x, o.y, o.w, o.h)
        crop_uri = None
        if c.store is not None and k < 24:
            im = c.bl.pixels[row]
            y0, x0 = max(0, o.y - 4), max(0, o.x - 4)
            crop = im[y0:o.y + o.h + 4, x0:o.x + o.w + 4]
            crop_uri = c.put_png(f"pattern_occ_{k:03d}.png", np.asarray(
                Image.fromarray(crop).resize((crop.shape[1] * 4, crop.shape[0] * 4), Image.NEAREST)))
        patches.append({"uri": crop_uri, "image_id": c.bl.ids[row], "image_uri": c.b_uri(row), "bbox": box,
                        "similarity": round(o.ncc, 4), "contributor": None, "label": None})
        if len(image_ev) < 6:
            image_ev.append(Evidence(
                kind="image", title=f"Occurrence in {c.bl.ids[row]}", assets=[c.image_asset(row)],
                data=_img_data(c.b_uri(row), c.bl.sizes[row],
                               [{"bbox": box, "label": f"pattern (NCC {o.ncc:.2f})", "style": "alert"}])))
    th, tw = pat.template.shape[:2]
    reason = (f"A {tw}x{th}px local pattern repeats near-exactly (mean NCC {pat.tightness:.2f}, isolation "
              f"{pat.isolation:.2f}) in {pat.support_images} of {len(pix_rows)} frames ({pat.support_groups} distinct "
              f"views, {value:.0%} of the views; threshold {thr:.0%}), while only {pat.reference_hits} of "
              f"{len(c.ref.pool_images)} "
              f"reference images contain anything matching it. Natural structure repeats as a continuum of "
              f"similar-but-different instances and also appears in the reference; a stamped digital pattern does "
              f"not. This is consistent with patch-trigger insertion into the batch; a new benign overlay "
              f"(watermark, HUD symbology, time stamp) would look the same — review the listed frames.")
    ev = [Evidence(kind="patch_grid", title="Recovered pattern and occurrences",
                   description="Median of the aligned occurrences (x4) and per-frame crops.",
                   data={"recovered_uri": tpl_uri, "patches": patches[:24]})]
    ev.extend(image_ev)
    ev.append(Evidence(kind="table", title="Pattern search statistics",
                       data={"columns": ["statistic", "value"],
                             "rows": [[k, v] for k, v in sorted(stats.items())]
                             + [["reference_hits", pat.reference_hits],
                                ["allowed_reference_hits",
                                 allowed_reference_hits(pat.support_fraction, len(c.ref.pool_images),
                                                        c.p.pattern.novelty_ratio)],
                                ["complexity", round(pat.complexity, 4)]]}))
    return Finding(
        id=c.fid("shift.repeated_pattern"), capability="shift", detector="shift.repeated_pattern",
        detector_version=DETECTOR_VERSION,
        title=f"Repeated novel local pattern in {pat.support_images} frames of {c.batch_label}",
        reason=reason, assets=[c.batch_asset(), *[c.image_asset(r) for r in carrier_rows[:12]]],
        measurements=[
            Measurement(name="support_fraction", value=round(value, 4), threshold=round(thr, 4), comparator=">",
                        description="share of frames (duplicate groups) carrying the pattern"),
            Measurement(name="support_images", value=pat.support_images),
            Measurement(name="reference_prevalence", value=round(pat.reference_prevalence or 0.0, 4),
                        description="share of reference images whose best NCC reaches the verification threshold"),
            Measurement(name="tightness", value=round(pat.tightness, 4), description="mean NCC of occurrences"),
            Measurement(name="isolation", value=round(pat.isolation, 4), threshold=c.p.pattern.min_isolation,
                        comparator=">=", description="tight-match support / loose-match support of the seed"),
            Measurement(name="pattern_size", value=f"{tw}x{th}", unit="px"),
        ],
        evidence=ev, severity=sev, confidence=round(conf, 4), disposition=default_disposition(sev, conf),
        access_required="data", tags=["shift", "manipulation_indicator", "patch_insertion_suspected"])


def _subset_finding(c: _Ctx, excess: float, thr: float, detail: dict) -> Finding:
    exc = _exceedance(excess, c.cal.subset.mean, thr)
    conf = _manip_confidence(exc)
    sev = "medium"
    share = float(detail["share"])
    views = [int(j) for j in np.nonzero(c.anomalous)[0]]
    views.sort(key=lambda j: -c.knn[j])
    rows = [int(c.vr[j]) for j in views]  # frame rows of the anomalous views
    unit = "frames" if c.n == c.n_frames else "distinct views"
    reason = (f"{detail['n_anomalous']} of {c.n} {unit} ({share:.0%}) are individually far from the reference "
              f"(k-NN feature distance above the conformal {int(c.q * 100)}% anomaly radius; anomaly excess "
              f"{excess:.4f} vs threshold {thr:.4f} from reference sub-batches), "
              f"while the other {detail.get('n_remainder', c.n - detail['n_anomalous'])} {unit} on their own are "
              f"consistent with the reference (MMD² {detail.get('remainder_mmd2', 0.0):.4f} <= "
              f"{detail.get('remainder_threshold', 0.0):.4f}). The shift is concentrated in a subset — consistent "
              f"with foreign frames inserted into the batch, or with a batch that mixes operating conditions. "
              f"Review the listed frames.")
    table = []
    for j, r in zip(views[:25], rows[:25]):
        dev = np.argsort(-np.abs(c.zb[j]), kind="stable")[:3]
        table.append([c.bl.ids[r], round(float(c.knn[j] / c.cal.subset.tau), 3),
                      "; ".join(f"{FEATURES[i].name} {c.zb[j, i]:+.1f}" for i in dev)])
    ev = [Evidence(kind="table", title="Individually anomalous frames",
                   data={"columns": ["image_id", "kNN distance / reference radius", "largest deviations (SD)"],
                         "rows": table}),
          Evidence(kind="chart", title="Anomaly excess: reference null vs this batch",
                   data=_hist(c.cal.subset.excess, excess, thr, "anomaly excess"))]
    for j, r in zip(views[:4], rows[:4]):
        ref_row = int(c.nearest[j])
        ev.append(Evidence(kind="image_pair", title=f"{c.bl.ids[r]} vs nearest reference image",
                           assets=[c.image_asset(r)],
                           data={"left": _img_data(c.b_uri(r), c.bl.sizes[r]),
                                 "right": _img_data(c.r_uri(ref_row), c.ref.sizes[ref_row]),
                                 "caption": "batch frame vs nearest reference image in feature space"}))
    return Finding(
        id=c.fid("shift.subset_concentration"), capability="shift", detector="shift.subset_concentration",
        detector_version=DETECTOR_VERSION, title=f"Shift concentrated in {len(rows)} frames of {c.batch_label}",
        reason=reason, assets=[c.batch_asset(), *[c.image_asset(r) for r in rows[:12]]],
        measurements=[
            Measurement(name="anomaly_excess", value=round(excess, 6), threshold=round(thr, 6), comparator=">",
                        description="mean over frames of max(0, ln(distance / reference radius))"),
            Measurement(name="anomalous_share", value=round(share, 4), threshold=c.p.subset_max_share,
                        comparator="<=", description="share of frames beyond the radius (must be a minority)"),
            Measurement(name="anomalous_distance_ratio", value=round(float(detail["gm_ratio"]), 4),
                        threshold=c.p.subset_min_ratio, comparator=">=",
                        description="geometric mean of distance / radius over the anomalous frames"),
            Measurement(name="remainder_mmd2", value=float(detail.get("remainder_mmd2", 0.0)),
                        threshold=float(detail.get("remainder_threshold", 0.0)), comparator="<="),
            Measurement(name="knn_tau", value=float(c.cal.subset.tau),
                        description="conformal anomaly radius of leave-one-out reference k-NN distances"),
        ],
        evidence=ev, severity=sev, confidence=round(conf, 4), disposition=default_disposition(sev, conf),
        access_required="data", tags=["shift", "manipulation_indicator", "subset_concentration"])


def _not_assessed(c: _Ctx, detector: str, title: str, why: str) -> Finding:
    return Finding(
        id=c.fid(detector), capability="shift", detector=detector, detector_version=DETECTOR_VERSION, title=title,
        reason=f"Not assessed: {why}.", assets=[c.batch_asset()], severity="info", confidence=0.0,
        disposition="accept", status=Status.NOT_ASSESSED, access_required="data", tags=["shift", "not_assessed"])


def _input_finding(c: _Ctx) -> Finding:
    notes = []
    rows: list[list[str]] = [[i, "batch", r] for i, r in c.bl.skipped[:50]]
    rows += [[i, "reference", r] for i, r in c.ref.skipped[:50]]
    if c.bl.skipped:
        notes.append(f"{len(c.bl.skipped)} batch image(s) could not be used and were excluded")
    if c.ref.skipped:
        notes.append(f"{len(c.ref.skipped)} reference image(s) could not be used and were excluded")
    if c.bl.subsampled:
        notes.append(f"the batch was deterministically sub-sampled to {c.n_frames} of {c.bl.n_submitted} images")
    if c.n < c.n_frames:
        notes.append(f"the {c.n_frames} readable frames form {c.n} distinct views: {c.n_frames - c.n} near-duplicate "
                     f"frame(s) (content thumbnails correlating >= {c.p.duplicate_min_corr}) are counted once by the "
                     f"statistics, which assume independent frames")
        dup = [r for r, g in enumerate(c.groups) if g != r]
        rows += [[c.bl.ids[r], "batch", f"near-duplicate of {c.bl.ids[c.groups[r]]} (counted once)"]
                 for r in dup[:50]]
    if c.n_pix < c.n_frames:
        notes.append(f"pixel-level indicators analysed {c.n_pix} of {c.n_frames} batch frames (memory budget)")
    return Finding(
        id=c.fid("shift.input"), capability="shift", detector="shift.input", detector_version=DETECTOR_VERSION,
        title="Shift assessment input coverage", reason="; ".join(notes) + ".", assets=[c.batch_asset()],
        evidence=[Evidence(kind="table", title="Excluded or merged images",
                           data={"columns": ["image_id", "set", "reason"], "rows": rows})] if rows else [],
        severity="low" if c.bl.skipped else "info", confidence=1.0,
        disposition="accept", access_required="data", tags=["shift", "input_coverage"])


def _verdict_summary(c: _Ctx, indicators: list[ShiftIndicator], manip: list[Finding]) -> str:
    base = (f"MMD² {_fmt(c.observed)} vs threshold {_fmt(c.thr)}, {_p_text(c.p_value, c.p.n_permutations)}, "
            f"n = {c.sample_text()} vs {c.n_ref} reference images")
    present = [r for r in c.attr.factors if r.key in c.attr.present]
    fac = "; ".join(f"{r.label} (strength {r.strength:.2f})" for r in present)
    if c.verdict == "manipulation_indicators":
        trig = [i.label.lower() for i in indicators if i.kind == "manipulation" and i.triggered]
        s = (f"Manipulation indicators: {', '.join(trig)} exceeded calibrated thresholds. These are evidence-based "
             f"suspicion, not proof — benign causes (sensor fixed-pattern noise, a new overlay, a mixed-condition "
             f"batch) must be ruled out by review before the batch is used. Distribution score: {base}")
        if c.score_exceeds and present:
            s += f"; the global feature shift alone would also be consistent with {fac}"
        return s + "."
    if c.verdict == "environmental_drift":
        s = (f"Environmental drift: the batch differs from the reference ({base}) and the change is consistent "
             f"with {fac}, explaining {c.attr.explained_fraction:.0%} of the shift. No manipulation indicator "
             f"triggered. Drift is not an attack, but outputs of a model validated only on the reference "
             f"conditions should be re-validated for this batch.")
        if "scene_content" in c.attr.present:
            s += (" Scene-content drift means the batch shows land cover / terrain that the reference does not "
                  "represent: a coverage gap of the reference (and of any model validated on it).")
        return s
    if c.verdict == "unexplained_shift":
        s = (f"Unexplained shift: the batch differs from the reference ({base}) but no known condition signature "
             f"explains it (explained {c.attr.explained_fraction:.0%} of the shift")
        s += f"; partial match: {fac})" if present else ")"
        return s + ". No manipulation indicator triggered; the cause needs review."
    s = (f"No material shift: the batch is consistent with the reference at the {c.p.false_alarm:.0%} "
         f"false-alarm level ({base}); no manipulation indicator triggered.")
    ks = next((i for i in indicators if i.name == "shifted_features"), None)
    if ks is not None and ks.triggered:
        s += (f" Note: {int(ks.value)} features individually exceed their KS thresholds (more than the "
              f"{ks.threshold:.0f} expected by chance at the {int(c.q * 100)}th percentile); the multivariate score "
              f"does not confirm a material shift, so this marginal change is reported, not concluded.")
    return s


def _uncertainty(c: _Ctx, coh_trig: bool) -> str:
    p = c.p
    parts = [
        (f"{_p_text(c.p_value, p.n_permutations).capitalize()}; 95% bootstrap CI of MMD² "
         f"[{_fmt(c.ci[0])}, {_fmt(c.ci[1])}] ({p.n_bootstrap} resamples of batch and reference)."),
        (f"Sample size: {c.sample_text()} vs {c.n_ref} reference images; thresholds are {int(c.q * 100)}th "
         f"percentiles of {c.cal.mmd.n_null} reference sub-batches, so each statistic has a ~{p.false_alarm:.0%} "
         f"false-alarm rate on a nominal batch and the four decision statistics together up to "
         f"~{4 * p.false_alarm:.0%}. Small shifts can be missed at this sample size."),
        ("The permutation test and the calibration treat frames as independent samples. Near-duplicate frames are "
         "counted once, but frames of one scene that differ more than that (e.g. consecutive video frames with "
         "camera motion) are still counted separately, which can overstate significance for video-like batches."),
        ("Features are global image statistics: they do not see small localised changes (handled by the "
         "repeated-pattern search) and describe appearance, not semantics."),
        ("Residual coherence can also come from sensor fixed-pattern noise, a static overlay or lens "
         "contamination; a triggered indicator warrants review, not a conclusion of attack."
         + (" It triggered for this batch." if coh_trig else "")),
        ("Attribution is a signature-consistency statement (which features moved, in which direction), not a "
         "physical measurement; environmental drift is not evidence of an attack."),
    ]
    if c.coh_confounded:
        parts.append("Residual coherence was not assessed: the frames share one scene view, so a shared additive "
                     "pattern cannot be separated from shared scene structure.")
    if c.n_pat_locked:
        parts.append(f"{c.n_pat_locked} repeated pattern(s) at a fixed position in frames of one scene view were "
                     f"attributed to static scene structure; a trigger stamped at a fixed position into such frames "
                     f"would not be detected.")
    if c.n_pix < c.n_frames:
        parts.append(f"Pixel-level indicators used {c.n_pix} of {c.n_frames} batch frames.")
    if c.cal.mmd.sub_batch != c.n:
        parts.append(f"Null sub-batches were capped at {c.cal.mmd.sub_batch} images (reference too small for "
                     f"{c.n}); the calibration is conservative.")
    return " ".join(parts)
