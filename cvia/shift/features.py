"""Per-image interpretable features for distribution-shift assessment.

Every image is summarised by a short vector of *global, physically interpretable* statistics so that a shift
between an incoming batch and the declared clean reference can be both **detected** (multivariate MMD on the
standardised vectors, see :mod:`cvia.shift.mmd`) and **explained** (which feature moved, in which direction,
see :mod:`cvia.shift.indicators`).

Feature groups (numpy + Pillow only; luma ``Y`` is ITU-R BT.601 in [0, 1]):

* **photometric** — mean luminance, RMS contrast (std of ``Y``), 5th / 95th luminance percentiles, mean HSV
  saturation, colour-cast ratios R/G and B/G of the channel means.
* **optical** — sharpness (log10 variance of the 4-neighbour Laplacian of a 3x3-smoothed image — the classic
  focus measure, which also scales with scene contrast), fine-detail ratio (log10 ratio of Laplacian energy at a
  ~2 px scale to a ~3.5 px scale after noise-suppressing smoothing: a *contrast-independent* blur measure),
  haze (mean of the dark channel: per-pixel RGB minimum followed by a 7x7 minimum filter — the *dark channel
  prior* of He et al., which rises when an airlight veil is added), sensor noise (robust sigma from the median
  absolute response of Immerkaer's noise mask, a high-pass residual that cancels locally linear structure).
* **spectral** — high-frequency energy ratio: share of the (Hann-windowed, mean-removed) 2-D power spectrum
  above 0.25 cycles/pixel.
* **content** — edge density (share of pixels whose smoothed gradient exceeds a fixed contrast), 64-bin
  luminance-histogram entropy, colourfulness (Hasler & Suesstrunk 2003), and hue-class fractions of the
  land cover: green (vegetation), tan (arid soil / scrub) and white (bright, unsaturated: snow, cloud, glare).

Images larger than ``max_side`` on their longer side are area-downsampled first, so the cost per image is
bounded; the same preparation is applied to reference and batch images, so their features are comparable.

Limits (documented for the report): the features are *global*. A small localised change (e.g. a stamped
patch covering <1 % of the frame) barely moves them — such changes are handled by the repeated-pattern
indicator, not by these features. The features describe appearance, not semantics: they can say "the batch
is hazier / darker / whiter than the reference", not "the batch shows a different theatre". Features that
depend on resolution (sharpness, noise, spectrum) also move when the imaging resolution changes; that is a
genuine shift of the input distribution and is reported as such.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Literal

import numpy as np
from PIL import Image

from cvia.core.imageio import load_rgb

FeatureGroup = Literal["photometric", "optical", "spectral", "content"]


@dataclass(frozen=True)
class FeatureSpec:
    name: str
    group: FeatureGroup
    label: str
    description: str
    unit: str = ""


FEATURES: tuple[FeatureSpec, ...] = (
    FeatureSpec("mean_luminance", "photometric", "Mean luminance",
                "Average brightness (BT.601 luma, 0 = black, 1 = white). Falls in low light, rises under a bright "
                "haze veil or on snow.", "0-1"),
    FeatureSpec("luminance_contrast", "photometric", "Contrast (luminance std)",
                "RMS contrast: standard deviation of luma. Haze, fog and under-exposure compress it.", "0-1"),
    FeatureSpec("luminance_p05", "photometric", "Shadow level (5th percentile)",
                "5th percentile of luma: how dark the darkest parts are. A haze veil lifts the shadows.", "0-1"),
    FeatureSpec("luminance_p95", "photometric", "Highlight level (95th percentile)",
                "95th percentile of luma: how bright the brightest parts are. Drops with under-exposure.", "0-1"),
    FeatureSpec("mean_saturation", "photometric", "Mean saturation",
                "Average HSV saturation. Haze and snow desaturate the scene.", "0-1"),
    FeatureSpec("cast_rg", "photometric", "Colour cast R/G",
                "Ratio of mean red to mean green. Departures from the reference indicate a colour cast "
                "(white balance, illumination colour) or different land cover.", "ratio"),
    FeatureSpec("cast_bg", "photometric", "Colour cast B/G",
                "Ratio of mean blue to mean green. Rises with a blue/dusk cast or bluish airlight.", "ratio"),
    FeatureSpec("sharpness", "optical", "Sharpness (log Laplacian variance)",
                "log10 variance of the Laplacian of a 3x3-smoothed image (classic focus measure). Falls with "
                "blur/defocus; also falls when overall contrast drops and rises with strong noise.", "log10"),
    FeatureSpec("fine_detail_ratio", "optical", "Fine-detail ratio (contrast-independent blur)",
                "log10 ratio of Laplacian energy at a ~2 px scale to a ~3.5 px scale, after smoothing that "
                "suppresses pixel noise. Independent of global contrast; falls with blur/defocus.", "log10"),
    FeatureSpec("dark_channel", "optical", "Haze (dark-channel mean)",
                "Mean of the dark channel (RGB minimum, 7x7 minimum filter). Clear outdoor scenes have dark "
                "channels near zero; an airlight veil (haze, fog, smoke) raises it.", "0-1"),
    FeatureSpec("noise_sigma", "optical", "Sensor noise (robust sigma)",
                "Robust noise standard deviation from the median absolute response of Immerkaer's noise mask "
                "(a high-pass residual). Rises with sensor noise / high gain.", "grey levels"),
    FeatureSpec("hf_energy_ratio", "spectral", "High-frequency energy ratio",
                "Share of spectral power above 0.25 cycles/pixel (Hann-windowed 2-D FFT). Falls with blur, "
                "rises with noise or high-frequency perturbations.", "ratio"),
    FeatureSpec("edge_density", "content", "Edge density",
                "Share of pixels whose smoothed gradient exceeds 0.03 luma/pixel: amount of structure (objects, "
                "roads, vegetation edges). Falls with blur and haze.", "fraction"),
    FeatureSpec("luminance_entropy", "content", "Luminance entropy",
                "Shannon entropy (bits) of the 64-bin luma histogram: tonal richness.", "bits"),
    FeatureSpec("colourfulness", "content", "Colourfulness",
                "Hasler-Suesstrunk colourfulness of the opponent channels (0-255 scale).", "M"),
    FeatureSpec("green_fraction", "content", "Green cover fraction",
                "Share of saturated pixels with hue 70-170 degrees (vegetation).", "fraction"),
    FeatureSpec("tan_fraction", "content", "Tan/brown cover fraction",
                "Share of saturated pixels with hue 15-70 degrees (arid soil, scrub, sand).", "fraction"),
    FeatureSpec("white_fraction", "content", "White/unsaturated bright fraction",
                "Share of bright (V >= 0.70), unsaturated (S < 0.12) pixels: snow, cloud, glare, bright haze.",
                "fraction"),
)

FEATURE_NAMES: tuple[str, ...] = tuple(f.name for f in FEATURES)
FEATURE_INDEX: dict[str, int] = {n: i for i, n in enumerate(FEATURE_NAMES)}
FEATURE_SPECS: dict[str, FeatureSpec] = {f.name: f for f in FEATURES}
N_FEATURES = len(FEATURES)

# fixed constants of the feature definitions (not tuning knobs: changing them changes the features)
_EDGE_THRESHOLD = 0.03  # luma per pixel
_HF_CUTOFF = 0.25  # cycles per pixel
_DARK_WINDOW = 7  # dark-channel minimum-filter window
_SAT_MIN = 0.12
_VAL_MIN = 0.12
_WHITE_VAL = 0.70
MIN_SIDE = 16


class ImageInputError(ValueError):
    """An input image could not be used (unreadable, wrong shape, too small)."""


# --------------------------------------------------------------------------------------------- image input


def as_rgb_uint8(src: str | Path | np.ndarray, max_pixels: int = 40 * 1024 * 1024,
                 max_side: int = 8192) -> np.ndarray:
    """Decode a path (bounded, via :func:`cvia.core.imageio.load_rgb`) or validate an in-memory array.

    Accepted arrays: ``HxW``, ``HxWx1``, ``HxWx3`` or ``HxWx4`` (alpha dropped) of a real numeric dtype.
    ``uint8`` is used as is; ``uint16`` keeps the high byte (as :func:`cvia.core.imageio.load_rgb` does for
    16-bit files); floating-point arrays whose finite maximum is <= 1 are treated as [0, 1] and scaled by 255;
    everything else is clipped to [0, 255]. Size limits are checked before any conversion copy is made.
    """
    if isinstance(src, np.ndarray):
        a = src
        if a.dtype == np.bool_ or not (np.issubdtype(a.dtype, np.integer) or np.issubdtype(a.dtype, np.floating)):
            raise ImageInputError(f"unsupported image array dtype {a.dtype} (expected an integer or float array)")
        if a.ndim == 3 and a.shape[2] == 1:
            a = a[..., 0]
        if a.ndim not in (2, 3) or (a.ndim == 3 and a.shape[2] not in (3, 4)):
            raise ImageInputError(f"expected an HxW, HxWx1, HxWx3 or HxWx4 image array, got shape {tuple(src.shape)}")
        if a.shape[0] > max_side or a.shape[1] > max_side or a.shape[0] * a.shape[1] > max_pixels:
            raise ImageInputError(f"image array {a.shape[1]}x{a.shape[0]} exceeds the size limit "
                                  f"({max_side}px side, {max_pixels} pixels)")
        if a.ndim == 3:
            a = a[..., :3]
        if a.dtype == np.uint16:
            a = (a >> 8).astype(np.uint8)
        elif a.dtype != np.uint8:
            f = np.nan_to_num(a.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
            if np.issubdtype(a.dtype, np.floating) and f.size and float(f.max()) <= 1.0 + 1e-6:
                f = np.round(f * 255.0)
            a = np.clip(f, 0, 255).astype(np.uint8)
        if a.ndim == 2:
            a = np.repeat(a[..., None], 3, axis=-1)
        return np.ascontiguousarray(a)
    return load_rgb(src, max_pixels=max_pixels, max_side=max_side)


def prepare_image(img: np.ndarray, max_side: int) -> np.ndarray:
    """Area-downsample so the longer side is at most ``max_side`` (never upsamples)."""
    h, w = img.shape[:2]
    if min(h, w) < MIN_SIDE:
        raise ImageInputError(f"image {w}x{h} is smaller than the {MIN_SIDE}px minimum side")
    m = max(h, w)
    if m <= max_side:
        return img
    s = max_side / float(m)
    nw, nh = max(MIN_SIDE, round(w * s)), max(MIN_SIDE, round(h * s))
    return np.asarray(Image.fromarray(img).resize((nw, nh), resample=Image.BOX), dtype=np.uint8)


# --------------------------------------------------------------------------------------------- primitives


def luma(img: np.ndarray) -> np.ndarray:
    """BT.601 luma in [0, 1] (float32)."""
    a = img.astype(np.float32)
    return (0.299 / 255.0) * a[..., 0] + (0.587 / 255.0) * a[..., 1] + (0.114 / 255.0) * a[..., 2]


def box_blur(a: np.ndarray, r: int) -> np.ndarray:
    """Separable (2r+1)^2 box mean with edge replication (float32)."""
    a = a.astype(np.float32, copy=False)
    if r <= 0:
        return a.copy()
    h, w = a.shape
    k = 2 * r + 1
    p = np.pad(a, ((0, 0), (r, r)), mode="edge")
    rows = p[:, 0:w].copy()
    for i in range(1, k):
        rows += p[:, i:i + w]
    p = np.pad(rows, ((r, r), (0, 0)), mode="edge")
    out = p[0:h].copy()
    for i in range(1, k):
        out += p[i:i + h]
    out *= 1.0 / (k * k)
    return out


def min_filter(a: np.ndarray, size: int) -> np.ndarray:
    """Separable ``size`` x ``size`` minimum filter with edge replication (any dtype)."""
    r = size // 2
    h, w = a.shape
    p = np.pad(a, ((0, 0), (r, r)), mode="edge")
    rows = p[:, 0:w].copy()
    for i in range(1, 2 * r + 1):
        np.minimum(rows, p[:, i:i + w], out=rows)
    p = np.pad(rows, ((r, r), (0, 0)), mode="edge")
    out = p[0:h].copy()
    for i in range(1, 2 * r + 1):
        np.minimum(out, p[i:i + h], out=out)
    return out


def laplacian(a: np.ndarray) -> np.ndarray:
    """4-neighbour Laplacian on the valid interior."""
    return a[1:-1, :-2] + a[1:-1, 2:] + a[:-2, 1:-1] + a[2:, 1:-1] - 4.0 * a[1:-1, 1:-1]


def immerkaer_response(a: np.ndarray) -> np.ndarray:
    """Response of Immerkaer's noise mask [[1,-2,1],[-2,4,-2],[1,-2,1]] (valid interior).

    The mask is the difference of two Laplacians, so it cancels locally linear image structure; for white
    Gaussian noise of std sigma the response has std 6*sigma.
    """
    return (a[:-2, :-2] + a[:-2, 2:] + a[2:, :-2] + a[2:, 2:]
            - 2.0 * (a[:-2, 1:-1] + a[2:, 1:-1] + a[1:-1, :-2] + a[1:-1, 2:])
            + 4.0 * a[1:-1, 1:-1])


def robust_noise_sigma(y255: np.ndarray) -> float:
    """Robust sensor-noise sigma (grey levels): median |Immerkaer response| / (0.6745 * 6)."""
    r = np.abs(immerkaer_response(y255)).ravel()
    return float(np.partition(r, r.size // 2)[r.size // 2] / (0.6745 * 6.0))


@lru_cache(maxsize=16)
def _spectral_masks(h: int, w: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    win = np.outer(np.hanning(h), np.hanning(w)).astype(np.float32)
    fy = np.fft.fftfreq(h)[:, None]
    fx = np.fft.rfftfreq(w)[None, :]
    rad = np.sqrt(fy * fy + fx * fx)
    # rfft2 stores the non-negative x half-plane: interior columns stand for two full-plane coefficients
    wcol = np.full(rad.shape, 2.0, np.float64)
    wcol[:, 0] = 1.0
    if w % 2 == 0:
        wcol[:, -1] = 1.0
    return win, wcol * (rad > 0), wcol * (rad > _HF_CUTOFF)


def hf_energy_ratio(y: np.ndarray) -> float:
    """Share of (non-DC) spectral power above 0.25 cycles/pixel."""
    win, w_all, w_hf = _spectral_masks(*y.shape)
    p = np.abs(np.fft.rfft2((y - y.mean()) * win)) ** 2
    total = float((p * w_all).sum())
    return float((p * w_hf).sum() / total) if total > 1e-12 else 0.0


def residual_map(y: np.ndarray, radius: int) -> np.ndarray:
    """High-pass residual (luma minus its box blur) on the 0-255 scale, border of ``radius + 1`` removed."""
    y255 = y * 255.0
    r = y255 - box_blur(y255, radius)
    b = radius + 1
    return r[b:-b, b:-b]


def _quantile_from_hist(cum: np.ndarray, q: float) -> float:
    """Quantile (0-1 luma) from a cumulative 256-bin histogram of 8-bit luma."""
    k = int(np.searchsorted(cum, q * cum[-1], side="left"))
    return min(k, 255) / 255.0


# --------------------------------------------------------------------------------------------- features


def extract_features(img: np.ndarray) -> np.ndarray:
    """Feature vector (float64, order of :data:`FEATURE_NAMES`) for one HxWx3 uint8 image."""
    pil = Image.fromarray(img)
    y = luma(img)
    y255 = y * 255.0
    rgbm = img.reshape(-1, 3).mean(axis=0, dtype=np.float64) + 1e-3

    # 8-bit luma histogram: percentiles and entropy
    l8 = np.asarray(pil.convert("L"), dtype=np.uint8)
    hist = np.bincount(l8.ravel(), minlength=256).astype(np.float64)
    cum = np.cumsum(hist)
    p05 = _quantile_from_hist(cum, 0.05)
    p95 = _quantile_from_hist(cum, 0.95)
    h64 = hist.reshape(64, 4).sum(axis=1)
    p = h64[h64 > 0] / max(h64.sum(), 1.0)
    entropy = float(-(p * np.log2(p)).sum())

    # HSV (Pillow: H, S, V each 0-255)
    hsv = np.asarray(pil.convert("HSV"), dtype=np.uint8)
    hue = hsv[..., 0].astype(np.float32) * (360.0 / 255.0)
    sat = hsv[..., 1].astype(np.float32) * (1.0 / 255.0)
    val = hsv[..., 2].astype(np.float32) * (1.0 / 255.0)
    chroma = (sat >= _SAT_MIN) & (val >= _VAL_MIN)
    green = float(np.mean(chroma & (hue >= 70.0) & (hue < 170.0)))
    tan = float(np.mean(chroma & (hue >= 15.0) & (hue < 70.0)))
    white = float(np.mean((sat < _SAT_MIN) & (val >= _WHITE_VAL)))

    # optical
    s1 = box_blur(y255, 1)
    lap_var = float(np.var(laplacian(s1)))
    s2 = box_blur(box_blur(y255, 2), 2)
    s3 = box_blur(box_blur(y255, 3), 3)
    detail = float(np.log10((np.var(laplacian(s2)) + 1e-4) / (np.var(laplacian(s3)) + 1e-4)))
    dark = float(min_filter(img.min(axis=-1), _DARK_WINDOW).mean(dtype=np.float64) / 255.0)

    gx = (s1[1:-1, 2:] - s1[1:-1, :-2]) * (0.5 / 255.0)
    gy = (s1[2:, 1:-1] - s1[:-2, 1:-1]) * (0.5 / 255.0)
    edge = float(np.mean(gx * gx + gy * gy > _EDGE_THRESHOLD * _EDGE_THRESHOLD))

    f = img.astype(np.float32)
    rg = f[..., 0] - f[..., 1]
    yb = 0.5 * (f[..., 0] + f[..., 1]) - f[..., 2]
    colourful = float(np.sqrt(rg.var() + yb.var()) + 0.3 * np.sqrt(rg.mean() ** 2 + yb.mean() ** 2))

    v = np.array([
        float(y.mean()),
        float(y.std()),
        p05,
        p95,
        float(sat.mean()),
        float(rgbm[0] / rgbm[1]),
        float(rgbm[2] / rgbm[1]),
        float(np.log10(lap_var + 1.0)),
        detail,
        dark,
        robust_noise_sigma(y255),
        hf_energy_ratio(y),
        edge,
        entropy,
        colourful,
        green,
        tan,
        white,
    ], dtype=np.float64)
    if not np.all(np.isfinite(v)):
        raise ImageInputError("feature extraction produced a non-finite value")
    return v
