"""Two-sample statistics for batch-vs-reference shift: kernel MMD, KS, permutation, bootstrap and calibration.

Method
------
* Features are standardised with the **reference** mean and standard deviation, so every dimension is measured
  in reference standard deviations and no single unit dominates.
* The multivariate score is the **unbiased** squared Maximum Mean Discrepancy (Gretton et al., JMLR 2012) with
  a Gaussian RBF kernel ``k(x, y) = exp(-||x - y||^2 / (2 sigma^2))``. Being unbiased, it fluctuates around
  zero when batch and reference come from the same distribution and can be slightly negative. ``sigma`` is
  the **median heuristic** computed once on the reference (median pairwise Euclidean distance, deterministic
  sub-sample for large references) and then held fixed, so every batch assessed against the same reference
  is scored on the same scale and results are reproducible.
* All split statistics are computed from one kernel matrix with *weight vectors*: for sample weights ``u``
  (batch role) and ``v`` (reference role) on disjoint index sets,
  ``MMD^2 = (u'Ku - sum u_i^2) / ((sum u)^2 - sum u_i^2) + (v'Kv - sum v_i^2) / ((sum v)^2 - sum v_i^2)
  - 2 u'Kv / (sum u * sum v)`` (``k(x, x) = 1``). Indicator weights give the classical unbiased estimator;
  bootstrap count weights give the same U-statistic with tied (identical) pairs removed, which avoids the
  upward bias of naive resampling. Many splits are evaluated at once as matrix products (no Python loops over
  pairs; memory is bounded by chunking).
* **Permutation test**: batch and reference labels are exchanged at random (fixed seed); the p-value is
  ``(1 + #{perm >= observed}) / (1 + n_perm)`` — never zero, and at best ``1 / (1 + n_perm)``.
* **Bootstrap CI**: batch and reference are resampled with replacement (fixed seed); percentile interval.
* **Calibration** (the decision threshold): the null distribution of the score is simulated from the
  reference alone — random reference sub-batches of the incoming batch size versus the remaining reference.
  The 99th percentile is the threshold (false-alarm target 1 %). Because the remaining reference is smaller
  than the full reference, the simulated null is slightly *wider* than the true one (conservative).
* **KS**: exact two-sample Kolmogorov-Smirnov statistic per feature (numpy, ties handled); per-feature
  thresholds are the 99th percentiles of the KS statistic over the same null draws, so each feature has an
  empirically calibrated 1 % false-alarm rate. Across ~18 features several flags can occur by chance in a
  nominal batch; feature flags are therefore used to *explain* a significant multivariate shift, not to
  declare one.

Limits: the permutation p-value and the calibration assume reference images are exchangeable samples of the
nominal distribution. A small or unrepresentative reference yields a wide null (low power), which the result
reports through the threshold and CI rather than hiding.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

_CHUNK_ELEMS = 2_000_000  # max elements of a temporary (splits x points [x features]) array


# --------------------------------------------------------------------------------------------- basics


def standardise(x: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return ((x - mean) / std).astype(np.float64)


def safe_std(x: np.ndarray) -> np.ndarray:
    """Reference standard deviation with a floor (a constant feature must not divide by zero)."""
    sd = x.std(axis=0, ddof=1) if len(x) > 1 else np.zeros(x.shape[1])
    scale = np.maximum(np.abs(x).mean(axis=0), 1e-6)
    return np.maximum(sd, 1e-3 * scale)


def sq_dists(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise squared Euclidean distances (float64, clipped at 0)."""
    d = (a * a).sum(1)[:, None] + (b * b).sum(1)[None, :] - 2.0 * (a @ b.T)
    return np.maximum(d, 0.0)


def median_bandwidth(z: np.ndarray, max_points: int = 1000, seed: int = 0) -> float:
    """Median heuristic: median pairwise distance (i < j) of the reference, deterministic sub-sample."""
    if len(z) > max_points:
        idx = np.sort(np.random.default_rng(seed).choice(len(z), max_points, replace=False))
        z = z[idx]
    d = sq_dists(z, z)
    iu = np.triu_indices(len(z), k=1)
    med = float(np.sqrt(np.median(d[iu]))) if len(iu[0]) else 1.0
    return med if med > 1e-9 else 1.0


def rbf_kernel(a: np.ndarray, b: np.ndarray, sigma: float) -> np.ndarray:
    return np.exp(-sq_dists(a, b) / (2.0 * sigma * sigma))


# --------------------------------------------------------------------------------------------- MMD


def mmd2_weighted(k: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Unbiased MMD^2 for many splits at once.

    ``k``: (M, M) kernel with unit diagonal. ``u``, ``v``: (S, M) non-negative weights (indicators or
    bootstrap counts) of the two samples on disjoint index sets. Returns (S,).
    """
    u = np.atleast_2d(u).astype(np.float64)
    v = np.atleast_2d(v).astype(np.float64)
    out = np.empty(u.shape[0], np.float64)
    step = max(1, _CHUNK_ELEMS // max(k.shape[0], 1))
    for s in range(0, u.shape[0], step):
        uu, vv = u[s:s + step], v[s:s + step]
        ku = uu @ k
        su, sv = uu.sum(1), vv.sum(1)
        qu, qv = (uu * uu).sum(1), (vv * vv).sum(1)
        xx = ((ku * uu).sum(1) - qu) / np.maximum(su * su - qu, 1e-12)
        yy = (((vv @ k) * vv).sum(1) - qv) / np.maximum(sv * sv - qv, 1e-12)
        xy = (ku * vv).sum(1) / np.maximum(su * sv, 1e-12)
        out[s:s + step] = xx + yy - 2.0 * xy
    return out


def mmd2_unbiased(kxx: np.ndarray, kyy: np.ndarray, kxy: np.ndarray) -> float:
    """Classical unbiased MMD^2 from the three kernel blocks (reference implementation, used in tests)."""
    m, n = kxx.shape[0], kyy.shape[0]
    xx = (kxx.sum() - np.trace(kxx)) / (m * (m - 1))
    yy = (kyy.sum() - np.trace(kyy)) / (n * (n - 1))
    return float(xx + yy - 2.0 * kxy.mean())


def random_splits(rng: np.random.Generator, n_total: int, n_first: int, n_draws: int) -> np.ndarray:
    """(n_draws, n_total) boolean masks, each with exactly ``n_first`` True entries (uniform subsets)."""
    keys = rng.random((n_draws, n_total))
    kth = np.argpartition(keys, n_first - 1, axis=1)[:, :n_first]
    mask = np.zeros((n_draws, n_total), bool)
    np.put_along_axis(mask, kth, True, axis=1)
    return mask


def permutation_pvalue(k_pooled: np.ndarray, n_batch: int, observed: float, n_perm: int,
                       rng: np.random.Generator) -> tuple[float, np.ndarray]:
    """Permutation p-value of MMD^2 for a pooled kernel whose first ``n_batch`` rows are the batch."""
    mask = random_splits(rng, k_pooled.shape[0], n_batch, n_perm)
    stats = mmd2_weighted(k_pooled, mask, ~mask)
    p = (1.0 + float(np.sum(stats >= observed - 1e-12))) / (1.0 + n_perm)
    return p, stats


def bootstrap_ci(k_pooled: np.ndarray, n_batch: int, n_boot: int, rng: np.random.Generator,
                 level: float = 0.95) -> tuple[float, float, np.ndarray]:
    """Percentile bootstrap CI of MMD^2 (both samples resampled; tied pairs excluded)."""
    m = k_pooled.shape[0]
    n_ref = m - n_batch
    u = np.zeros((n_boot, m))
    v = np.zeros((n_boot, m))
    for b in range(n_boot):
        u[b, :n_batch] = np.bincount(rng.integers(0, n_batch, n_batch), minlength=n_batch)
        v[b, n_batch:] = np.bincount(rng.integers(0, n_ref, n_ref), minlength=n_ref)
    stats = mmd2_weighted(k_pooled, u, v)
    a = (1.0 - level) / 2.0
    lo, hi = np.quantile(stats, [a, 1.0 - a])
    return float(lo), float(hi), stats


# --------------------------------------------------------------------------------------------- KS


def ks_statistic(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Two-sample KS statistic per column: sup |F_x - F_y| (exact, ties handled). x: (m, d), y: (r, d)."""
    x = np.atleast_2d(x)
    y = np.atleast_2d(y)
    m, r = x.shape[0], y.shape[0]
    pooled = np.concatenate([x, y], axis=0)
    order = np.argsort(pooled, axis=0, kind="stable")
    vals = np.take_along_axis(pooled, order, axis=0)
    w = np.concatenate([np.full(m, 1.0 / m), np.full(r, -1.0 / r)])
    cum = np.cumsum(w[order], axis=0)
    valid = np.ones_like(vals, dtype=bool)
    valid[:-1] = vals[:-1] != vals[1:]  # evaluate the ECDF difference only after the last of tied values
    return np.max(np.abs(cum) * valid, axis=0)


class SortedReference:
    """Reference features pre-sorted per column, for fast KS of many reference sub-batch splits."""

    def __init__(self, x: np.ndarray):
        self.order = np.argsort(x, axis=0, kind="stable")
        vals = np.take_along_axis(x, self.order, axis=0)
        self.valid = np.ones_like(vals, dtype=bool)
        self.valid[:-1] = vals[:-1] != vals[1:]
        self.n = x.shape[0]

    def split_ks(self, masks: np.ndarray) -> np.ndarray:
        """KS per (split, feature) for boolean masks (S, N): masked rows vs the remaining rows."""
        s_count, n = masks.shape
        d = self.order.shape[1]
        out = np.empty((s_count, d), np.float64)
        step = max(1, _CHUNK_ELEMS // max(n * d, 1))
        for s in range(0, s_count, step):
            mk = masks[s:s + step].astype(np.float64)
            m = mk.sum(1, keepdims=True)
            w = mk / m - (1.0 - mk) / (n - m)  # (s, N)
            ws = w[:, self.order]  # (s, N, d): weights in per-feature sorted order
            cum = np.cumsum(ws, axis=1)
            out[s:s + step] = np.max(np.abs(cum) * self.valid[None], axis=1)
        return out


# --------------------------------------------------------------------------------------------- calibration


@dataclass
class MMDCalibration:
    """Null distributions simulated from the reference alone (sub-batch vs remaining reference)."""

    sub_batch: int
    n_rest: int
    n_null: int
    quantile: float
    null_mmd: np.ndarray
    threshold: float
    null_ks: np.ndarray  # (n_null, d)
    ks_thresholds: np.ndarray  # (d,)
    null_shifted_counts: np.ndarray  # number of features above their KS threshold per null draw
    shifted_count_threshold: float
    masks: np.ndarray = field(repr=False)  # (n_null, N) boolean sub-batch masks (reused by indicator nulls)

    def quantiles(self) -> dict[str, float]:
        q = np.quantile(self.null_mmd, [0.5, 0.9, 0.95, 0.99])
        return {"mean": float(self.null_mmd.mean()), "p50": float(q[0]), "p90": float(q[1]),
                "p95": float(q[2]), "p99": float(q[3]), "max": float(self.null_mmd.max())}


def null_sub_batch_size(n_batch: int, n_ref: int) -> int:
    """Sub-batch size for null simulation: the batch size, capped so at least half the reference remains."""
    return int(max(2, min(n_batch, n_ref // 2)))


def calibrate_mmd(z_ref: np.ndarray, k_ref: np.ndarray, n_batch: int, n_null: int, quantile: float,
                  seed: int) -> MMDCalibration:
    """Simulate the null of MMD^2, per-feature KS and the shifted-feature count from reference sub-batches."""
    n_ref = z_ref.shape[0]
    m = null_sub_batch_size(n_batch, n_ref)
    rng = np.random.default_rng([seed, 0x5EED, m])
    masks = random_splits(rng, n_ref, m, n_null)
    null_mmd = mmd2_weighted(k_ref, masks, ~masks)
    null_ks = SortedReference(z_ref).split_ks(masks)
    ks_thr = np.quantile(null_ks, quantile, axis=0)
    counts = (null_ks > ks_thr[None, :]).sum(1).astype(np.float64)
    return MMDCalibration(
        sub_batch=m, n_rest=n_ref - m, n_null=n_null, quantile=quantile, null_mmd=null_mmd,
        threshold=float(np.quantile(null_mmd, quantile)), null_ks=null_ks, ks_thresholds=ks_thr,
        null_shifted_counts=counts, shifted_count_threshold=float(np.quantile(counts, quantile)), masks=masks,
    )
