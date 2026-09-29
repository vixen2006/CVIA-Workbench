"""Interpretable image and object features used by the dataset detectors (numpy + Pillow only).

Three families:

* **Perceptual hashes** (duplicates) — a 64-bit pHash (top-left 8x8 block of the 2-D DCT-II of a 32x32
  luminance thumbnail, thresholded at the median of the 63 AC coefficients) and a 64-bit dHash (sign of
  horizontal luminance differences on a 9x8 thumbnail). Both are also computed for the horizontally mirrored
  image so that a mirrored copy is recognised: for the DCT this is exact (mirroring multiplies horizontal
  frequency ``u`` by ``(-1)^u``), for the dHash the mirrored thumbnail is hashed. The 32x32 luminance
  thumbnail is kept for the finer verification step (shift-tolerant normalised correlation, both
  orientations), which rejects hash collisions between merely similar scenes.
* **Global image features** (out-of-distribution screening) — colour moments, luminance percentiles and
  histogram, hue (saturation-weighted) and saturation histograms, Hasler–Süsstrunk colourfulness, gradient
  statistics and edge density, high-frequency energy ratio (Laplacian energy / variance), dark-channel mean
  and a coarse spatial-layout contrast. Computed on a fixed 128x128 analysis thumbnail so images of different
  resolution are comparable, in small vectorised batches (each image's values are independent of the batch).
* **Object crop features** (label consistency) — designed to be invariant to in-plane rotation, because
  overhead objects appear at arbitrary headings: a foreground mask is estimated as pixels whose colour differs
  from the crop's *border* colour; from it come the elongation (ratio of second-moment eigenvalues), log Hu
  moments, fill ratio, object size, robust (median/quantile) colour of the foreground, contrast to the
  background, a radial luminance profile around the mask centroid and edge density.

Limitations: features are hand-crafted and 2-D appearance based. They separate the object classes of
overhead imagery reasonably well but do not replace a learned embedding; OOD scores and label-consensus
checks therefore flag *candidates for review*, not verdicts.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from PIL import Image

# ----------------------------------------------------------------------------------------------- hashing


@lru_cache(maxsize=4)
def dct_matrix(n: int) -> np.ndarray:
    """Orthonormal DCT-II matrix ``C`` (``C @ x`` transforms a column vector)."""
    k = np.arange(n)[:, None].astype(np.float64)
    x = np.arange(n)[None, :].astype(np.float64)
    c = np.cos(np.pi * (2 * x + 1) * k / (2 * n)) * np.sqrt(2.0 / n)
    c[0] /= np.sqrt(2.0)
    return c.astype(np.float64)


def luma_u8(img: np.ndarray) -> Image.Image:
    a = img.astype(np.float32)
    y = 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]
    return Image.fromarray(np.clip(y + 0.5, 0, 255).astype(np.uint8))  # 2-D uint8 -> mode "L"


def _bits_to_u64(bits: np.ndarray) -> int:
    v = 0
    for b in bits.ravel():
        v = (v << 1) | int(bool(b))
    return v


def perceptual_hashes(img: np.ndarray) -> tuple[int, int, int, int, np.ndarray]:
    """Return ``(phash, phash_mirror, dhash, dhash_mirror, thumb32)`` for an HxWx3 uint8 image.

    ``thumb32`` is the 32x32 luminance thumbnail the pHash is computed from (float32, 0-255); it is kept for
    the verification step (:func:`thumb_similarity`).
    """
    L = luma_u8(img)
    t32 = np.asarray(L.resize((32, 32), Image.LANCZOS), np.float32)
    g32 = t32.astype(np.float64)
    C = dct_matrix(32)
    D = (C @ g32 @ C.T)[:8, :8]
    sign = np.where(np.arange(8) % 2 == 0, 1.0, -1.0)[None, :]  # mirror: horizontal frequency u -> (-1)^u
    Dm = D * sign
    ac = D.ravel()[1:]
    med = float(np.median(ac))
    ph = _bits_to_u64(D.ravel() > med)
    # the mirrored image has its odd horizontal frequencies negated, so its AC median differs: recompute it
    med_m = float(np.median(Dm.ravel()[1:]))
    ph_m = _bits_to_u64(Dm.ravel() > med_m)
    g98 = np.asarray(Image.fromarray(np.clip(t32 + 0.5, 0, 255).astype(np.uint8)).resize((9, 8), Image.BOX),
                     np.float32)
    dh = _bits_to_u64(g98[:, 1:] > g98[:, :-1])
    g98m = g98[:, ::-1]
    dh_m = _bits_to_u64(g98m[:, 1:] > g98m[:, :-1])
    return ph, ph_m, dh, dh_m, t32


_POP8 = np.array([(i).bit_count() for i in range(256)], np.uint8)


def popcount64(x: np.ndarray) -> np.ndarray:
    """Bit count of a uint64 array (``np.bitwise_count`` when available, lookup table otherwise)."""
    x = np.asarray(x, np.uint64)
    if hasattr(np, "bitwise_count"):
        return np.bitwise_count(x).astype(np.int32)
    b = x.view(np.uint8).reshape(x.shape + (8,))
    return _POP8[b].sum(-1).astype(np.int32)


def thumb_similarity_batch(a: np.ndarray, b: np.ndarray, max_shift: int = 1) -> np.ndarray:
    """Row-wise maximum normalised correlation of thumbnail pairs over translations of ±``max_shift`` px.

    ``a`` and ``b`` are ``(P, n, n)`` stacks; pair ``k`` compares ``a[k]`` with ``b[k]``. Near-duplicates
    produced by small crops / re-scaling are misaligned by about a thumbnail pixel; the shift search makes the
    verification robust to that while staying strict about content. Mirroring is handled by the caller
    (compare against ``b[:, :, ::-1]`` too). Computed in float64, vectorised over pairs.
    """
    a = np.asarray(a, np.float64)
    b = np.asarray(b, np.float64)
    if a.ndim == 2:
        a, b = a[None], b[None]
    n = a.shape[1]
    best = np.full(a.shape[0], -1.0)
    for dy in range(-max_shift, max_shift + 1):
        for dx in range(-max_shift, max_shift + 1):
            ya, yb = (dy, 0) if dy >= 0 else (0, -dy)
            xa, xb = (dx, 0) if dx >= 0 else (0, -dx)
            h, w = n - abs(dy), n - abs(dx)
            pa = a[:, ya:ya + h, xa:xa + w]
            pb = b[:, yb:yb + h, xb:xb + w]
            pa = pa - pa.mean(axis=(1, 2), keepdims=True)
            pb = pb - pb.mean(axis=(1, 2), keepdims=True)
            num = (pa * pb).sum(axis=(1, 2))
            den = np.sqrt((pa * pa).sum(axis=(1, 2))) * np.sqrt((pb * pb).sum(axis=(1, 2))) + 1e-9
            np.maximum(best, num / den, out=best)
    return best


def thumb_similarity(a: np.ndarray, b: np.ndarray, max_shift: int = 1) -> float:
    """Maximum normalised correlation of two square thumbnails over small translations (±``max_shift`` px).

    Single-pair convenience wrapper around :func:`thumb_similarity_batch`.
    """
    return float(thumb_similarity_batch(a[None], b[None], max_shift)[0])


# ----------------------------------------------------------------------------------------------- global features

GLOBAL_FEATURE_NAMES: list[str] = (
    ["mean_r", "mean_g", "mean_b", "std_r", "std_g", "std_b"]
    + ["luma_p05", "luma_p50", "luma_p95", "luma_std"]
    + [f"luma_hist_{k}" for k in range(8)]
    + ["sat_mean", "sat_std"]
    + [f"sat_hist_{k}" for k in range(4)]
    + [f"hue_hist_{k}" for k in range(8)]
    + ["colourfulness", "grad_mean", "grad_std", "edge_density", "hf_energy_ratio", "dark_channel", "layout_contrast"]
)

GLOBAL_FEATURE_GROUPS: dict[str, str] = {n: (
    "colour" if n.startswith(("mean_", "std_", "sat_", "hue_", "colourfulness")) else
    "luminance" if n.startswith("luma_") or n == "dark_channel" else
    "texture/edges" if n in ("grad_mean", "grad_std", "edge_density", "hf_energy_ratio") else "layout"
) for n in GLOBAL_FEATURE_NAMES}

_ANALYSIS_SIDE = 128
GLOBAL_BATCH = 16  # images per vectorised feature batch (~1.5 MB of temporaries per image)


def _hist_batch(v: np.ndarray, bins: int, weights: np.ndarray | None = None) -> np.ndarray:
    """Per-image histograms of values in [0, 1] (``v``: (B, ...)) with ``bins`` equal bins -> (B, bins).

    One ``np.bincount`` over image-offset bin indices; the last bin includes 1.0.
    """
    nb = v.shape[0]
    idx = np.clip((v.reshape(nb, -1) * bins).astype(np.int64), 0, bins - 1)
    idx += (np.arange(nb, dtype=np.int64) * bins)[:, None]
    w = None if weights is None else weights.reshape(nb, -1).astype(np.float64).ravel()
    return np.bincount(idx.ravel(), weights=w, minlength=nb * bins).reshape(nb, bins).astype(np.float32)


def analysis_thumbnail(img: np.ndarray) -> np.ndarray:
    """The fixed-size (128x128, box-filtered) RGB thumbnail on which the global features are computed."""
    if img.shape[0] != _ANALYSIS_SIDE or img.shape[1] != _ANALYSIS_SIDE:
        img = np.asarray(Image.fromarray(img).resize((_ANALYSIS_SIDE, _ANALYSIS_SIDE), Image.BOX), np.uint8)
    return img


def global_features_batch(imgs: list[np.ndarray]) -> np.ndarray:
    """Global descriptors ``(len(imgs), len(GLOBAL_FEATURE_NAMES))`` float32 for a batch of HxWx3 uint8 images.

    Every statistic is computed per image on its 128x128 analysis thumbnail; the batch only amortises numpy
    call overhead (the per-image values do not depend on the other images in the batch). Callers should keep
    batches around :data:`GLOBAL_BATCH` images to bound temporary memory.
    """
    nb = len(imgs)
    if nb == 0:
        return np.zeros((0, len(GLOBAL_FEATURE_NAMES)), np.float32)
    S = _ANALYSIS_SIDE
    planes = np.empty((nb, 3, S, S), np.float32)
    for j, im in enumerate(imgs):
        planes[j] = np.moveaxis(analysis_thumbnail(im), -1, 0)
    planes /= np.float32(255.0)
    r, g, b = planes[:, 0], planes[:, 1], planes[:, 2]
    ax = (1, 2)
    mean = planes.mean(axis=(2, 3))
    std = planes.std(axis=(2, 3))
    y = 0.299 * r + 0.587 * g + 0.114 * b
    flat = y.reshape(nb, -1)
    ranks = [round(q * (flat.shape[1] - 1)) for q in (0.05, 0.5, 0.95)]
    pct_l = np.partition(flat, ranks, axis=1)[:, ranks]
    lh = _hist_batch(y, 8) / np.float32(S * S)
    mx = np.maximum(np.maximum(r, g), b)
    mn = np.minimum(np.minimum(r, g), b)
    d = mx - mn
    s = np.where(mx > 1e-6, d / np.maximum(mx, 1e-6), 0.0).astype(np.float32)
    safe = np.maximum(d, 1e-6)
    hr = (g - b) / safe
    hr = np.where(hr < 0, hr + 6.0, hr)  # == ((g - b) / d) mod 6 because |g - b| <= d
    h = np.where(mx == r, hr, np.where(mx == g, (b - r) / safe + 2.0, (r - g) / safe + 4.0))
    h = np.where(d > 1e-6, h / 6.0, 0.0)
    sh = _hist_batch(s, 4) / np.float32(S * S)
    hh = _hist_batch(h, 8, weights=s)
    hh = hh / np.maximum(s.sum(axis=ax, dtype=np.float64), 1e-6)[:, None].astype(np.float32)
    rg = r - g
    yb = 0.5 * (r + g) - b
    colourful = (np.sqrt(rg.std(axis=ax) ** 2 + yb.std(axis=ax) ** 2)
                 + 0.3 * np.sqrt(rg.mean(axis=ax) ** 2 + yb.mean(axis=ax) ** 2))
    gx = np.zeros_like(y)
    gy = np.zeros_like(y)
    gx[:, :, 1:-1] = (y[:, :, 2:] - y[:, :, :-2]) * 0.5
    gy[:, 1:-1] = (y[:, 2:] - y[:, :-2]) * 0.5
    gm = np.sqrt(gx * gx + gy * gy)
    edge = (gm > 0.04).mean(axis=ax)
    lap = 4 * y[:, 1:-1, 1:-1] - y[:, :-2, 1:-1] - y[:, 2:, 1:-1] - y[:, 1:-1, :-2] - y[:, 1:-1, 2:]
    hf = (lap * lap).mean(axis=ax) / (y.var(axis=ax) + 1e-4)
    k = 7  # dark channel: local minimum (7x7) of the per-pixel channel minimum
    pad = np.pad(mn, ((0, 0), (k // 2, k // 2), (k // 2, k // 2)), mode="edge")
    rows = pad[:, :, 0:S].copy()
    for j in range(1, k):
        np.minimum(rows, pad[:, :, j:j + S], out=rows)
    dark = rows[:, 0:S].copy()
    for j in range(1, k):
        np.minimum(dark, rows[:, j:j + S], out=dark)
    q = S // 4
    layout = y.reshape(nb, 4, q, 4, q).mean(axis=(2, 4)).std(axis=ax)
    out = np.column_stack([
        mean, std, pct_l, y.std(axis=ax), lh, s.mean(axis=ax), s.std(axis=ax), sh, hh,
        colourful, gm.mean(axis=ax), gm.std(axis=ax), edge, np.log1p(hf), dark.mean(axis=ax), layout,
    ]).astype(np.float32)
    return out


def global_features(img: np.ndarray) -> np.ndarray:
    """Global descriptor (``len(GLOBAL_FEATURE_NAMES)`` float32 values) of one HxWx3 uint8 image."""
    return global_features_batch([img])[0]


# ----------------------------------------------------------------------------------------------- object features

OBJECT_FEATURE_NAMES: list[str] = [
    "log_box_size", "box_aspect", "log_fg_size", "fill_ratio", "elongation",
    "hu1", "hu2", "hu3", "hu4",
    "fg_med_r", "fg_med_g", "fg_med_b", "fg_luma_q25", "fg_luma_q75", "fg_chroma_rg", "fg_chroma_yb",
    "contrast_to_bg", "fg_luma_iqr",
    "radial_0", "radial_1", "radial_2", "radial_3",
    "edge_density",
]

OBJECT_GRID = 32  # side of the square resampled object crop
_PAD = 32  # edge padding (working pixels) so crops near the image border stay square


def crop_objects(img: np.ndarray, boxes: list[tuple[float, float, float, float]],
                 grid: int = OBJECT_GRID) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Resample every box into a square ``grid x grid`` crop with a 25 % context margin (uniform scale).

    Returns ``(crops uint8 (k, g, g, 3), rects float32 (k, 4) = box [x0, y0, x1, y1] in grid units,
    px_per_cell float32 (k,), valid bool (len(boxes),))``. Degenerate or off-image boxes are marked invalid.
    Crops that would leave the (edge-padded) image are shifted inside so the object stays fully covered.
    """
    H, W = img.shape[:2]
    valid = np.zeros(len(boxes), bool)
    crops: list[np.ndarray] = []
    rects: list[list[float]] = []
    ppc: list[float] = []
    padded: Image.Image | None = None
    for j, (x, y, w, h) in enumerate(boxes):
        x0, y0 = max(0.0, float(x)), max(0.0, float(y))
        x1, y1 = min(float(W), float(x) + float(w)), min(float(H), float(y) + float(h))
        if x1 - x0 < 3 or y1 - y0 < 3:
            continue
        if padded is None:
            padded = Image.fromarray(np.pad(img, ((_PAD, _PAD), (_PAD, _PAD), (0, 0)), mode="edge"))
        PW, PH = padded.size
        side = min(max(x1 - x0, y1 - y0) * 1.5 + 2.0, float(min(PW, PH)))
        cx, cy = (x0 + x1) / 2 + _PAD, (y0 + y1) / 2 + _PAD
        X0 = float(np.clip(cx - side / 2, 0.0, PW - side))
        Y0 = float(np.clip(cy - side / 2, 0.0, PH - side))
        crop = np.asarray(padded.resize((grid, grid), Image.BILINEAR, box=(X0, Y0, X0 + side, Y0 + side)), np.uint8)
        s = grid / side
        crops.append(crop)
        rects.append([(x0 + _PAD - X0) * s, (y0 + _PAD - Y0) * s, (x1 + _PAD - X0) * s, (y1 + _PAD - Y0) * s])
        ppc.append(side / grid)
        valid[j] = True
    if not crops:
        return (np.zeros((0, grid, grid, 3), np.uint8), np.zeros((0, 4), np.float32), np.zeros(0, np.float32), valid)
    return np.stack(crops), np.asarray(rects, np.float32), np.asarray(ppc, np.float32), valid


def _masked_quantiles(v: np.ndarray, mask: np.ndarray, qs: tuple[float, ...]) -> np.ndarray:
    """Per-row quantiles (lower nearest-rank) of ``v`` (k, n) restricted to ``mask`` (k, n) -> (k, len(qs))."""
    cnt = mask.sum(1)
    s = np.sort(np.where(mask, v, np.inf), axis=1)
    out = np.empty((v.shape[0], len(qs)), np.float32)
    for j, q in enumerate(qs):
        pos = np.clip(np.floor(q * (np.maximum(cnt, 1) - 1)).astype(np.int64), 0, v.shape[1] - 1)
        out[:, j] = np.take_along_axis(s, pos[:, None], axis=1)[:, 0]
    out[cnt == 0] = 0.0
    return out


def features_from_crops(crops: np.ndarray, rects: np.ndarray, px_per_cell: np.ndarray) -> np.ndarray:
    """Vectorised object descriptor (``len(OBJECT_FEATURE_NAMES)`` columns) for a batch of square crops.

    * background colour = median of the context ring (crop minus box); foreground = box cells whose colour
      distance to it exceeds ``max(18, 3 x median ring distance)`` (upper half of in-box distances when fewer
      than 4 cells qualify, i.e. very low-contrast objects);
    * shape: elongation ``sqrt(l2 / l1)`` of the mask second-moment matrix and signed log Hu moments 1-4
      (invariant to rotation and scale), fill ratio, foreground size in working pixels, box size / aspect;
    * appearance: foreground median colour, luminance quartiles, chroma, contrast to the background, radial
      luminance profile (4 rings from the mask centroid, normalised), edge density (luminance gradient above
      24 grey levels per working pixel).
    """
    k, g = crops.shape[0], crops.shape[1]
    if k == 0:
        return np.zeros((0, len(OBJECT_FEATURE_NAMES)), np.float32)
    cp = np.ascontiguousarray(crops.transpose(0, 3, 1, 2)).reshape(k, 3, g * g).astype(np.float32)
    R, G, B = cp[:, 0], cp[:, 1], cp[:, 2]
    ctr = np.arange(g, dtype=np.float32) + 0.5
    xx = np.broadcast_to(ctr[None, :], (g, g)).reshape(-1)
    yy = np.broadcast_to(ctr[:, None], (g, g)).reshape(-1)
    inbox = ((xx[None] >= rects[:, 0:1]) & (xx[None] <= rects[:, 2:3]) &
             (yy[None] >= rects[:, 1:2]) & (yy[None] <= rects[:, 3:4]))
    ring = ~inbox
    bg = np.stack([_masked_quantiles(cp[:, ch], ring, (0.5,))[:, 0] for ch in range(3)], axis=1)
    dist = np.sqrt((R - bg[:, 0:1]) ** 2 + (G - bg[:, 1:2]) ** 2 + (B - bg[:, 2:3]) ** 2)
    spread = _masked_quantiles(dist, ring, (0.5,))[:, 0]
    thr = np.maximum(18.0, 3.0 * spread)
    mask = inbox & (dist > thr[:, None])
    weak = mask.sum(1) < 4
    if weak.any():
        med_in = _masked_quantiles(dist[weak], inbox[weak], (0.5,))[:, 0]
        mask[weak] = inbox[weak] & (dist[weak] >= med_in[:, None])
    mf = mask.astype(np.float64)
    area = np.maximum(mf.sum(1), 1.0)
    cx = (mf * xx[None]).sum(1) / area
    cy = (mf * yy[None]).sum(1) / area
    dx = (xx[None] - cx[:, None]) * mf
    dy = (yy[None] - cy[:, None]) * mf
    dx2, dy2, dxy = dx * dx, dy * dy, dx * dy
    s20, s02, s11 = dx2.sum(1), dy2.sum(1), dxy.sum(1)
    mu20, mu02, mu11 = s20 / area, s02 / area, s11 / area
    tr = mu20 + mu02
    det = np.sqrt(np.maximum(((mu20 - mu02) / 2) ** 2 + mu11 ** 2, 0.0))
    l1 = tr / 2 + det
    l2 = np.maximum(tr / 2 - det, 1e-6)
    elong = np.sqrt(l2 / np.maximum(l1, 1e-6))
    a2, a25 = area ** 2, area ** 2.5
    n20, n02, n11 = s20 / a2, s02 / a2, s11 / a2
    n30, n03 = (dx2 * dx).sum(1) / a25, (dy2 * dy).sum(1) / a25
    n21, n12 = (dx2 * dy).sum(1) / a25, (dx * dy2).sum(1) / a25
    hu = np.stack([n20 + n02, (n20 - n02) ** 2 + 4 * n11 ** 2, (n30 - 3 * n12) ** 2 + (3 * n21 - n03) ** 2,
                   (n30 + n12) ** 2 + (n21 + n03) ** 2], axis=1)
    hus = -np.sign(hu) * np.log10(np.abs(hu) + 1e-12)
    luma = 0.299 * R + 0.587 * G + 0.114 * B
    qc = np.stack([_masked_quantiles(cp[:, ch], mask, (0.5,))[:, 0] for ch in range(3)], axis=1)
    ql = _masked_quantiles(luma, mask, (0.25, 0.5, 0.75))
    bg_l = 0.299 * bg[:, 0] + 0.587 * bg[:, 1] + 0.114 * bg[:, 2]
    rr = np.sqrt((xx[None] - cx[:, None]) ** 2 + (yy[None] - cy[:, None]) ** 2)
    rmax = np.maximum(np.where(mask, rr, 0.0).max(1), 1.0)
    ridx = np.minimum((rr / rmax[:, None] * 4.0).astype(np.int64), 3)
    lf = np.where(mask, luma, 0.0)
    lm = lf.sum(1) / area
    ls = np.sqrt(np.maximum((lf ** 2).sum(1) / area - lm ** 2, 0.0)) + 8.0
    radial = np.zeros((k, 4), np.float64)
    for r in range(4):
        sel = mask & (ridx == r)
        n_r = sel.sum(1)
        radial[:, r] = np.where(n_r > 0, ((np.where(sel, luma, 0.0).sum(1) / np.maximum(n_r, 1)) - lm) / ls, 0.0)
    L2 = luma.reshape(k, g, g)
    ib2 = inbox.reshape(k, g, g)
    gscale = (1.0 / px_per_cell.astype(np.float32))[:, None, None]  # cells -> working pixels
    ex = (np.abs(np.diff(L2, axis=2)) * gscale > 24) & ib2[:, :, 1:] & ib2[:, :, :-1]
    ey = (np.abs(np.diff(L2, axis=1)) * gscale > 24) & ib2[:, 1:, :] & ib2[:, :-1, :]
    n_in = np.maximum(ib2.sum((1, 2)), 1)
    edge = (ex.sum((1, 2)) + ey.sum((1, 2))) / (2.0 * n_in)
    bw = (rects[:, 2] - rects[:, 0]) * px_per_cell
    bh = (rects[:, 3] - rects[:, 1]) * px_per_cell
    box_area_cells = np.maximum((rects[:, 2] - rects[:, 0]) * (rects[:, 3] - rects[:, 1]), 1e-6)
    out = np.column_stack([
        np.log(np.sqrt(np.maximum(bw * bh, 1e-6))), np.minimum(bw, bh) / np.maximum(np.maximum(bw, bh), 1e-6),
        np.log(np.sqrt(area) * px_per_cell + 1.0), np.minimum(area / box_area_cells, 1.0), elong,
        hus,
        qc / 255.0, ql[:, 0:1] / 255.0, ql[:, 2:3] / 255.0,
        (qc[:, 0:1] - qc[:, 1:2]) / 255.0, (0.5 * (qc[:, 0:1] + qc[:, 1:2]) - qc[:, 2:3]) / 255.0,
        (ql[:, 1:2] - bg_l[:, None]) / 255.0, (ql[:, 2:3] - ql[:, 0:1]) / 255.0,
        radial, edge[:, None],
    ]).astype(np.float32)
    return out


def object_features(img: np.ndarray, bbox: tuple[float, float, float, float]) -> np.ndarray | None:
    """Descriptor of a single object (convenience wrapper around the batched implementation)."""
    crops, rects, ppc, valid = crop_objects(img, [bbox])
    if not valid[0]:
        return None
    return features_from_crops(crops, rects, ppc)[0]
