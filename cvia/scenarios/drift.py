"""Environmental / sensor drift transforms and deliberate-manipulation transforms for shift scenarios.

Drift transforms model *operational* change (weather, illumination, optics, sensor) and are applied
independently per image. Manipulations model *deliberate* change: a single fixed additive perturbation shared
by every image (universal-perturbation style) or a stamped patch on a subset of images.
"""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageFilter


def _clip(a: np.ndarray) -> np.ndarray:
    return np.clip(a, 0, 255).astype(np.uint8)


def haze(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    t = rng.uniform(0.42, 0.58)
    airlight = np.array([206, 210, 214], np.float32) + rng.uniform(-6, 6, 3)
    out = img.astype(np.float32) * t + airlight * (1 - t)
    out = np.asarray(Image.fromarray(_clip(out)).filter(ImageFilter.GaussianBlur(0.6)), np.float32)
    return _clip(out + rng.normal(0, 1.5, out.shape))


def low_light(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    a = img.astype(np.float32) / 255.0
    a = np.power(a, rng.uniform(1.35, 1.6)) * rng.uniform(0.42, 0.52)
    a = a * np.array([0.88, 0.95, 1.12], np.float32)
    return _clip(a * 255.0 + rng.normal(0, 5.0, a.shape))


def sensor_degradation(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    out = np.asarray(Image.fromarray(img).filter(ImageFilter.GaussianBlur(rng.uniform(1.3, 1.8))), np.float32)
    return _clip(out + rng.normal(0, rng.uniform(6.0, 9.0), out.shape))


def sensor_noise(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    return _clip(img.astype(np.float32) + rng.normal(0, rng.uniform(9.0, 12.0), img.shape))


def universal_perturbation(shape: tuple[int, int, int], seed: int, amplitude: float = 7.0) -> np.ndarray:
    """A fixed, image-agnostic additive pattern (stands in for a universal adversarial perturbation)."""
    rng = np.random.default_rng([seed, 0xA11CE])
    base = rng.standard_normal(shape).astype(np.float32)
    base = np.asarray(Image.fromarray(_clip(base * 40 + 128)).filter(ImageFilter.GaussianBlur(0.5)), np.float32) - 128
    base /= max(float(np.abs(base).max()), 1e-6)
    return (np.sign(base) * np.sqrt(np.abs(base)) * amplitude).astype(np.float32)


def apply_perturbation(img: np.ndarray, delta: np.ndarray) -> np.ndarray:
    return _clip(img.astype(np.float32) + delta)


DRIFT_TRANSFORMS = {
    "haze": haze,
    "low_light": low_light,
    "sensor_degradation": sensor_degradation,
    "sensor_noise": sensor_noise,
}
