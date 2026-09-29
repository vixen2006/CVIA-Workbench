"""Manipulation indicators and environmental attribution for batch-vs-reference shift.

A distribution shift by itself says *that* a batch differs, not *why*. This module provides the evidence used
to separate operational drift from signs of deliberate manipulation. Every indicator is calibrated on the
declared clean reference (random reference sub-batches give its null mean and a 99th-percentile threshold),
and every one of them is **evidence-based suspicion, not proof**.

Residual coherence (shared additive perturbation)
    Each image is reduced to its high-pass residual ``r_i`` (luma minus its 3x3 box blur, border removed, on
    a common pixel grid). ``C = ||sum_i r_i||^2 / sum_i ||r_i||^2`` equals ``n ||mean r||^2 / mean ||r_i||^2``.
    Independent content and noise add incoherently (``E[C] = 1`` for any batch size), while a pattern ``s``
    added to every frame adds coherently: with ``rho`` = share of residual energy explained by the shared
    pattern, ``C ~ 1 + (n - 1) rho``. The indicator triggers when ``C`` exceeds both the 99th percentile of
    reference sub-batches and ``1 + (n - 1) rho_min`` (``rho_min = 0.005``) — the floor ignores negligible
    but statistically detectable coherence such as a common compression grid (measured on the bundled snow
    batch: ``rho = 0.0005``, above the reference 99th percentile but 10x below the floor; the bundled
    7/255-amplitude universal perturbation gives ``rho = 0.083``). Per-image leave-one-out correlation with the
    batch-mean residual identifies which frames
    carry the pattern. A universal adversarial perturbation produces this signature, but so do sensor
    fixed-pattern noise, a shared static overlay or dirt on the lens: it warrants review, not a conclusion.
    It is blind to perturbations that differ per image (image-specific adversarial examples) and weakens when
    frames are misaligned or resampled differently.

    *Shared scene content confounds the statistic*: frames of the same view (a fixed camera, a burst of
    near-identical video frames) have coherent residuals because they show the same edges. Two guards apply.
    (1) The statistic is computed over *distinct views*: frames whose 16x16 content thumbnails correlate at
    >= 0.97 are merged (one representative each). (2) *Content coherence* — the same statistic on the mean-
    removed, unit-norm thumbnails, i.e. low-frequency scene layout — is calibrated on the same reference
    sub-batches. An additive high-frequency pattern makes the residuals more coherent than the content (bundled
    perturbation batch: content ``rho_t = 0.002`` vs residual ``rho = 0.083``); a shared view makes the content
    at least as coherent as the residuals (a static scene with moving objects and lighting changes: ``rho_t =
    0.83`` vs ``rho = 0.074``). The frames count as *one view* when the content coherence exceeds its own
    calibrated threshold and the shared layout fraction is practically relevant (``rho_t >= 0.1``; varied
    scenes stay far below: new-terrain snow frames share ``rho_t = 0.021-0.023``, and a 3/255 perturbation on
    them, ``rho = 0.009``, must stay visible). When the residual coherence exceeds its threshold in a one-view
    batch with ``rho_t >= rho``, the indicator is reported as *not assessed* (a shared additive pattern cannot
    be separated from shared scene structure) instead of triggering. The price is a documented blind spot: a
    perturbation added to frames of one static view is not assessed.

Repeated localised pattern
    See :mod:`cvia.shift.patterns`: near-exact repeats of a small pattern across frames that the reference
    does not contain (patch-trigger insertion). Value = share of the batch carrying the largest novel pattern.

Subset concentration
    Per-image anomaly score = distance to the k-th nearest reference image in the standardised feature space.
    An image is individually anomalous when its score exceeds the split-conformal 99 % radius ``tau`` of the
    leave-one-out reference scores (the ceil(0.99 (N + 1))-th smallest; for N < 199 that is the largest
    reference score). The indicator value is the *anomaly excess* ``T = mean_i max(0, ln(d_i / tau))``: frames
    far outside the reference weigh more than marginal tail frames. The conformal guarantee is *marginal*
    (averaged over possible reference sets); for one fixed reference of N = 160 the realised exceedance rate
    of nominal frames varies widely because ``tau`` is the largest of 160 scores. Measured: fresh nominal
    renders exceed the bundled reference's ``tau`` at 3.1 % (bundled nominal batch: 2 of 64 at 1.2x), while
    over six independently rendered 160-image references the rate was 0-1.9 % (mean 0.47 %, as the theory
    says). ``T`` is calibrated on cross-fitted reference sub-batches, which inherit the same variability, so
    ``T`` alone exceeds its 99th percentile on some generated nominal batches (4 of 20 against the bundled
    reference); the practical floors below are what keep the indicator at 0 of 20 false alarms there.
    The indicator triggers when ``T``
    exceeds its 99th percentile, at least ``subset_min_images`` frames are anomalous, they lie clearly outside
    the reference (geometric-mean distance ratio >= ``subset_min_ratio``, a practical-significance floor
    against marginal tail frames), they are a *minority* of the batch, and the remaining frames are, on their
    own, consistent with the reference (their MMD^2 is
    below its calibrated threshold) — i.e. the shift is concentrated in a subset (inserted foreign frames).
    A batch that mixes operating conditions (e.g. part of a sortie in haze) produces the same signature;
    review decides.

Environmental attribution
    Transparent signature rules over the per-feature effect sizes (batch mean - reference mean in reference
    standard deviations) of features whose KS statistic exceeded its calibrated threshold. Each factor lists
    *required* features (must have moved in the physically expected direction), and supporting features.
    ``strength = core * (0.6 + 0.4 * support) - contradiction``, clipped to [0, 1], where ``core`` is the mean
    saturated magnitude (``min(|effect| / 2, 1)``) of the required features, ``support`` the weighted share of
    supporting features that moved in the expected direction and ``contradiction`` the weighted share that
    moved the opposite way. Imaging conditions (haze, low light, blur, sensor noise) are evaluated first; scene
    content (land-cover composition) and colour cast are evaluated only on the features the imaging
    conditions do not already explain. The attribution is a *consistency* statement ("the observed changes are
    consistent with haze"), not a physical measurement of the atmosphere or the sensor.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

import numpy as np
from PIL import Image

from cvia.shift.features import FEATURE_INDEX, FEATURE_SPECS, luma, residual_map

# ============================================================================================= duplicates


THUMB_SIZE = 16  # side of the grey content thumbnail (near-duplicate grouping, content coherence)
DUPLICATE_MIN_CORR = 0.97  # thumbnail correlation above which two frames are the same view


def content_thumbnail(img: np.ndarray, size: int = THUMB_SIZE) -> np.ndarray:
    """Low-frequency content descriptor: ``size`` x ``size`` grey area-average, mean-removed, unit norm.

    A flat image yields the zero vector (it correlates with nothing and is never merged with another frame).
    """
    t = np.asarray(Image.fromarray(img).convert("L").resize((size, size), Image.BOX), np.float32).ravel()
    t -= t.mean()
    nrm = float(np.linalg.norm(t))
    return t / nrm if nrm > 1e-3 else np.zeros_like(t)


def duplicate_groups_from_thumbnails(th: np.ndarray, min_corr: float = DUPLICATE_MIN_CORR,
                                     block: int = 512) -> list[int]:
    """Near-duplicate groups from unit-norm content thumbnails (union-find over pairs with correlation >=
    ``min_corr``). Every group is labelled by its smallest member index. O(n^2) similarity on 256-d vectors,
    computed in row blocks (bounded memory)."""
    n = int(th.shape[0])
    parent = list(range(n))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for s in range(0, n, block):
        sim = th[s:s + block] @ th.T
        ii, jj = np.nonzero(sim >= min_corr)
        for i, j in zip((ii + s).tolist(), jj.tolist()):
            if j <= i:
                continue
            ri, rj = find(i), find(j)
            if ri != rj:
                parent[max(ri, rj)] = min(ri, rj)
    return [find(i) for i in range(n)]


def duplicate_groups(images: list[np.ndarray], thumb: int = THUMB_SIZE,
                     min_corr: float = DUPLICATE_MIN_CORR) -> list[int]:
    """Near-duplicate groups of images (so repeated frames cannot vouch for each other).

    Frames whose ``thumb`` x ``thumb`` grey thumbnails correlate at or above ``min_corr`` (after mean/contrast
    normalisation) are joined (union-find).
    """
    if not images:
        return []
    return duplicate_groups_from_thumbnails(np.stack([content_thumbnail(im, thumb) for im in images]), min_corr)


# ============================================================================================= residual coherence


def modal_shape(shapes: list[tuple[int, int]]) -> tuple[int, int]:
    """Most common (h, w); ties broken by the larger area, then lexicographically (deterministic)."""
    cnt = Counter(shapes)
    return max(cnt.items(), key=lambda kv: (kv[1], kv[0][0] * kv[0][1], kv[0]))[0]


def residual_vector(img: np.ndarray, grid: tuple[int, int], radius: int, max_side: int) -> np.ndarray:
    """High-pass luma residual on the common grid (resampled if the image size differs), centre crop."""
    h, w = grid
    if img.shape[0] != h or img.shape[1] != w:
        img = np.asarray(Image.fromarray(img).resize((w, h), Image.BILINEAR), np.uint8)
    r = residual_map(luma(img), radius)
    rh, rw = r.shape
    ch, cw = min(rh, max_side), min(rw, max_side)
    y0, x0 = (rh - ch) // 2, (rw - cw) // 2
    return np.ascontiguousarray(r[y0:y0 + ch, x0:x0 + cw], dtype=np.float32)


def coherence(res: np.ndarray) -> tuple[float, float]:
    """(C, rho) for rows ``res`` (n, P): ``C = ||sum r||^2 / sum ||r||^2``, ``rho = (C-1)/(n-1)``.

    Used for high-pass residuals (residual coherence) and for content thumbnails (content coherence)."""
    n = res.shape[0]
    s = res.sum(axis=0, dtype=np.float64)
    e = float(np.einsum("ij,ij->", res, res, dtype=np.float64))
    c = float(s @ s) / max(e, 1e-12)
    return c, (c - 1.0) / max(n - 1, 1)


def loo_correlation(res: np.ndarray, block: int = 64) -> np.ndarray:
    """Correlation of each residual with the mean of the others (leave-one-out); float64 in row blocks."""
    s = res.sum(axis=0, dtype=np.float64)
    ss = float(s @ s)
    out = np.empty(res.shape[0], np.float64)
    for b0 in range(0, res.shape[0], block):
        rr = res[b0:b0 + block].astype(np.float64)
        rs = rr @ s
        sq = np.einsum("ij,ij->i", rr, rr)
        norms = np.sqrt(sq)
        rest = np.sqrt(np.maximum(ss - 2.0 * rs + sq, 1e-12))
        out[b0:b0 + block] = (rs - sq) / (norms * rest + 1e-12)
    return out


def scaled_threshold(null_values: np.ndarray, m: int, n: int, quantile: float, rho_floor: float = 0.0) -> float:
    """Decision threshold for a coherence statistic of ``n`` frames from a null simulated with ``m <= n``.

    With ``C = 1 + (n - 1) rho`` the null quantile is converted to a shared fraction ``rho_q`` and scaled to
    ``n``: ``max(q, 1 + (n - 1) max(rho_q, rho_floor))``. For ``n == m`` this is ``max(q, floor)``. For ``n > m``
    (null sub-batches capped by the reference size) a shared background component scales correctly and the
    independent-noise part is over-estimated, so the threshold is conservative.
    """
    q = float(np.quantile(null_values, quantile))
    rho_q = max((q - 1.0) / max(m - 1, 1), 0.0)
    return max(q, 1.0 + (n - 1) * max(rho_q, rho_floor))


@dataclass
class CoherenceNull:
    sub_batch: int
    values: np.ndarray  # C of reference sub-batches (high-pass residuals)
    corr_threshold: float  # per-image LOO correlation above which a frame "carries" a shared pattern
    content_values: np.ndarray  # C of the same sub-batches on low-frequency content thumbnails

    @property
    def mean(self) -> float:
        return float(self.values.mean())


def _draw_coherence(vectors: np.ndarray, draws: list[np.ndarray], chunk_elems: int = 4_000_000) -> np.ndarray:
    """``C = ||sum_i v_i||^2 / sum_i ||v_i||^2`` of ``vectors`` for every index set in ``draws``."""
    n_ref, dim = vectors.shape
    energy = np.einsum("ij,ij->i", vectors, vectors, dtype=np.float64)
    out = np.empty(len(draws), np.float64)
    chunk = max(1, chunk_elems // max(dim, n_ref, 1))
    for s0 in range(0, len(draws), chunk):
        idx = draws[s0:s0 + chunk]
        masks = np.zeros((len(idx), n_ref), np.float32)
        for k, d in enumerate(idx):
            masks[k, d] = 1.0
        sums = masks @ vectors  # (chunk, dim)
        num = np.einsum("ij,ij->i", sums, sums, dtype=np.float64)
        out[s0:s0 + len(idx)] = num / np.maximum(masks.astype(np.float64) @ energy, 1e-12)
    return out


def coherence_null(ref_res: np.ndarray, ref_thumbs: np.ndarray, m: int, n_draws: int, quantile: float, seed: int,
                   corr_draws: int = 40) -> CoherenceNull:
    """Residual and content coherence over the same random reference sub-batches of size ``m``; the per-image
    LOO correlation null comes from a subset of the draws."""
    n_ref = ref_res.shape[0]
    rng = np.random.default_rng([seed, 0xC0E, m])
    draws = [np.sort(rng.choice(n_ref, m, replace=False)) for _ in range(n_draws)]
    vals = _draw_coherence(ref_res, draws)
    content = _draw_coherence(ref_thumbs.astype(np.float32, copy=False), draws)
    corr_pool = [loo_correlation(ref_res[d]) for d in draws[:corr_draws]]
    pool = np.concatenate(corr_pool) if corr_pool else np.zeros(1)
    return CoherenceNull(sub_batch=m, values=vals, corr_threshold=float(np.quantile(pool, quantile)),
                         content_values=content)


def residual_visual(mean_res: np.ndarray) -> np.ndarray:
    """Grey visualisation of a mean residual (+-3 RMS mapped to 0..255), HxWx3 uint8."""
    rms = float(np.sqrt(np.mean(mean_res.astype(np.float64) ** 2))) + 1e-9
    g = np.clip(127.5 + mean_res * (127.5 / (3.0 * rms)), 0, 255).astype(np.uint8)
    return np.stack([g] * 3, axis=-1)


# ============================================================================================= subset / kNN


def kth_nn(d2: np.ndarray, k: int) -> np.ndarray:
    """Distance to the k-th nearest column for each row of a squared-distance matrix (k >= 1)."""
    k = max(1, min(k, d2.shape[1]))
    return np.sqrt(np.partition(d2, k - 1, axis=1)[:, k - 1])


@dataclass
class SubsetNull:
    k: int
    tau: float  # conformal (1 - alpha) radius of leave-one-out reference k-NN distances
    shares: np.ndarray  # null share of individually anomalous images per reference sub-batch
    excess: np.ndarray  # null anomaly excess T per reference sub-batch

    @property
    def mean(self) -> float:
        return float(self.excess.mean())


def anomaly_excess(dist: np.ndarray, tau: float) -> float:
    """``mean_i max(0, ln(d_i / tau))`` — 0 when every frame is inside the reference radius."""
    if len(dist) == 0 or tau <= 0:
        return 0.0
    return float(np.mean(np.log(np.maximum(dist / tau, 1.0))))


def conformal_radius(scores: np.ndarray, alpha: float) -> float:
    """Split-conformal threshold: the ceil((1 - alpha)(N + 1))-th smallest score (the largest if that exceeds N).

    A fresh exchangeable score exceeds it with probability <= alpha (<= 1 / (N + 1) when capped at the max).
    """
    v = np.sort(np.asarray(scores, np.float64))
    r = int(np.ceil((1.0 - alpha) * (len(v) + 1)))
    return float(v[min(max(r, 1), len(v)) - 1])


def subset_null(d2_ref: np.ndarray, masks: np.ndarray, k: int, quantile: float) -> SubsetNull:
    """Anomaly radius (conformal, leave-one-out within the reference) and null share of anomalous images.

    The null is *cross-fitted* exactly like the real comparison: in each draw the radius is fitted on the
    leave-one-out scores of the *remaining* reference, and the held-out sub-batch is scored against that
    remaining reference. (Scoring held-out reference images against a radius fitted on themselves would be
    optimistic.)
    """
    n = d2_ref.shape[0]
    k = max(1, min(k, n - 1))
    alpha = 1.0 - quantile
    d = d2_ref.copy()
    np.fill_diagonal(d, np.inf)
    tau = conformal_radius(kth_nn(d, k), alpha)
    shares = np.empty(masks.shape[0], np.float64)
    excess = np.empty(masks.shape[0], np.float64)
    for s, mk in enumerate(masks):
        rest = np.nonzero(~mk)[0]
        d_rr = d[np.ix_(rest, rest)]  # diagonal already +inf (leave-one-out)
        kk = max(1, min(k, len(rest) - 1))
        tau_r = conformal_radius(kth_nn(d_rr, kk), alpha)
        dist = kth_nn(d2_ref[np.ix_(mk, ~mk)], kk)
        shares[s] = float(np.mean(dist > tau_r))
        excess[s] = anomaly_excess(dist, tau_r)
    return SubsetNull(k=k, tau=tau, shares=shares, excess=excess)


# ============================================================================================= attribution

E_SAT = 2.0  # effect size (reference SDs) treated as full-strength evidence
E_CAP = 5.0  # cap per feature when weighting how much of the shift is explained


@dataclass(frozen=True)
class Sig:
    feature: str
    direction: int  # +1 increase, -1 decrease, 0 either
    weight: float = 1.0


@dataclass(frozen=True)
class Factor:
    key: str
    label: str
    required: tuple[Sig, ...]
    support: tuple[Sig, ...]
    required_any: bool = False  # True: one required feature suffices (else all are required)
    explains_after_conditions: bool = False  # evaluated only on features not explained by imaging conditions
    rationale: str = ""


FACTORS: tuple[Factor, ...] = (
    Factor("haze", "haze / reduced contrast",
           required=(Sig("luminance_contrast", -1), Sig("dark_channel", +1)),
           support=(Sig("luminance_p05", +1), Sig("mean_saturation", -1), Sig("colourfulness", -1),
                    Sig("white_fraction", +1), Sig("cast_bg", +1, 0.5), Sig("luminance_entropy", -1),
                    Sig("edge_density", -1), Sig("sharpness", -1), Sig("hf_energy_ratio", -1, 0.5),
                    Sig("mean_luminance", +1, 0.5)),
           rationale="an airlight veil lowers contrast and lifts the dark channel and shadows, desaturates and "
                     "brightens the scene"),
    Factor("low_light", "low light / under-exposure",
           required=(Sig("mean_luminance", -1), Sig("luminance_p95", -1)),
           support=(Sig("luminance_p05", -1), Sig("dark_channel", -1), Sig("luminance_contrast", -1),
                    Sig("colourfulness", -1), Sig("luminance_entropy", -1), Sig("edge_density", -1),
                    Sig("sharpness", -1), Sig("white_fraction", -1)),
           rationale="less light lowers brightness and highlights and compresses the tonal range"),
    Factor("blur", "blur / defocus",
           required=(Sig("fine_detail_ratio", -1),),
           support=(Sig("sharpness", -1), Sig("edge_density", -1)),
           rationale="defocus or motion blur removes fine detail independently of scene contrast"),
    Factor("sensor_noise", "sensor noise",
           required=(Sig("noise_sigma", +1),),
           support=(Sig("hf_energy_ratio", +1),),
           rationale="higher sensor gain or a degraded sensor raises the noise floor and high-frequency energy"),
    Factor("scene_content", "scene content / terrain (land cover)",
           required=(Sig("green_fraction", 0), Sig("tan_fraction", 0), Sig("white_fraction", 0)),
           support=(Sig("colourfulness", 0), Sig("mean_saturation", 0), Sig("cast_rg", 0), Sig("cast_bg", 0),
                    Sig("mean_luminance", 0), Sig("luminance_p05", 0), Sig("luminance_p95", 0),
                    Sig("luminance_contrast", 0), Sig("dark_channel", 0), Sig("luminance_entropy", 0),
                    Sig("edge_density", 0), Sig("sharpness", 0)),
           required_any=True, explains_after_conditions=True,
           rationale="a different land-cover mix (vegetation, arid soil, snow) changes colour and tone statistics"),
    Factor("colour_cast", "colour cast / illumination colour",
           required=(Sig("cast_rg", 0), Sig("cast_bg", 0)),
           support=(),
           required_any=True, explains_after_conditions=True,
           rationale="white balance or illumination colour shifts the channel ratios"),
)


@dataclass
class FactorResult:
    key: str
    label: str
    strength: float
    core: float
    support: float
    contradiction: float
    consistent: list[str] = field(default_factory=list)
    contradicting: list[str] = field(default_factory=list)
    evidence: str = ""


def _mag(e: float) -> float:
    return float(min(abs(e) / E_SAT, 1.0))


def _fmt_effect(name: str, e: float) -> str:
    return f"{FEATURE_SPECS[name].label} {e:+.1f} SD"


def _evaluate(f: Factor, effects: np.ndarray, shifted: np.ndarray, available: set[str]) -> FactorResult:
    def ok(s: Sig) -> bool:
        i = FEATURE_INDEX[s.feature]
        return s.feature in available and bool(shifted[i]) and (s.direction == 0 or np.sign(effects[i]) == s.direction)

    def against(s: Sig) -> bool:
        i = FEATURE_INDEX[s.feature]
        return (s.feature in available and bool(shifted[i]) and s.direction != 0
                and np.sign(effects[i]) == -s.direction)

    req_ok = [ok(s) for s in f.required]
    passed = any(req_ok) if f.required_any else all(req_ok)
    res = FactorResult(key=f.key, label=f.label, strength=0.0, core=0.0, support=0.0, contradiction=0.0)
    if not passed:
        blocking = [s.feature for s, good in zip(f.required, req_ok) if not good]
        moved_wrong = [n for n in blocking if against(next(s for s in f.required if s.feature == n))]
        res.evidence = ("required change absent: " + ", ".join(FEATURE_SPECS[n].label for n in blocking)
                        + (" (moved the opposite way)" if moved_wrong else ""))
        return res
    mags = [_mag(effects[FEATURE_INDEX[s.feature]]) for s, good in zip(f.required, req_ok) if good]
    core = max(mags) if f.required_any else float(np.mean(mags))
    wsum = sum(s.weight for s in f.support) or 1.0
    sup = sum(s.weight * _mag(effects[FEATURE_INDEX[s.feature]]) for s in f.support if ok(s)) / wsum
    con_w = sum(s.weight for s in f.support) + sum(s.weight for s in f.required) or 1.0
    con = sum(s.weight * _mag(effects[FEATURE_INDEX[s.feature]]) for s in f.support if against(s)) / con_w
    res.core, res.support, res.contradiction = core, sup, con
    res.strength = float(np.clip(core * (0.6 + 0.4 * sup) - con, 0.0, 1.0))
    res.consistent = [s.feature for s in (*f.required, *f.support) if ok(s)]
    res.contradicting = [s.feature for s in f.support if against(s)]
    ranked = sorted(res.consistent, key=lambda n: -abs(effects[FEATURE_INDEX[n]]))[:5]
    parts = [_fmt_effect(n, float(effects[FEATURE_INDEX[n]])) for n in ranked]
    txt = "consistent: " + "; ".join(parts)
    if res.contradicting:
        txt += "; against: " + "; ".join(_fmt_effect(n, float(effects[FEATURE_INDEX[n]])) for n in res.contradicting[:3])
    res.evidence = f"{txt} ({f.rationale})."
    return res


@dataclass
class Attribution:
    factors: list[FactorResult]
    present: list[str]  # factor keys with strength >= min_strength
    explained: list[str]  # shifted features consistent with a present factor
    unexplained: list[str]
    explained_fraction: float  # capped |effect| share of the shifted features that is explained


def attribute(effects: np.ndarray, shifted: np.ndarray, min_strength: float) -> Attribution:
    """Evaluate the factor signatures (imaging conditions first, then scene content and colour cast)."""
    all_feats = set(FEATURE_INDEX)
    shifted_names = [n for n, i in FEATURE_INDEX.items() if shifted[i]]
    explained: set[str] = set()
    results: list[FactorResult] = []
    present: list[str] = []
    # imaging conditions: evaluated on all features (they may overlap, e.g. low light brings noise)
    for f in FACTORS:
        if not f.explains_after_conditions:
            r = _evaluate(f, effects, shifted, all_feats)
            results.append(r)
            if r.strength >= min_strength:
                present.append(f.key)
    for r in results:
        if r.key in present:
            explained.update(r.consistent)
    # scene content, then colour cast: only what the imaging conditions (and earlier factors) leave unexplained
    for f in FACTORS:
        if f.explains_after_conditions:
            r = _evaluate(f, effects, shifted, all_feats - explained)
            results.append(r)
            if r.strength >= min_strength:
                present.append(f.key)
                explained.update(r.consistent)
    weights = {n: min(abs(float(effects[FEATURE_INDEX[n]])), E_CAP) for n in shifted_names}
    total = sum(weights.values())
    expl = [n for n in shifted_names if n in explained]
    frac = (sum(weights[n] for n in expl) / total) if total > 0 else 0.0
    order = {f.key: k for k, f in enumerate(FACTORS)}
    results.sort(key=lambda r: (-r.strength, order[r.key]))
    present_set = set(present)
    return Attribution(factors=results, present=[r.key for r in results if r.key in present_set],
                       explained=sorted(expl),
                       unexplained=sorted(set(shifted_names) - set(expl)), explained_fraction=float(frac))
