"""Tests for the distribution-shift assessor (cvia.shift).

Unit tests use small synthetic images; the end-to-end tests run the bundled reference and batches
(assets/reference, assets/shift/batch-*) and score verdicts against assets/answer_keys/shift.json (ground truth
is read here only — never by cvia.shift).
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageFilter

from cvia.core.artifacts import ArtifactStore
from cvia.core.imageio import load_rgb, to_jpeg_bytes
from cvia.core.schemas import ReferenceSummary, ShiftResult
from cvia.core.uris import shift_image_uri
from cvia.datasets import load_image_folder
from cvia.shift import (
    FEATURE_NAMES,
    FEATURES,
    ShiftInputError,
    ShiftParams,
    assess_shift,
    clear_calibration_cache,
    extract_features,
    mmd,
    result_digest,
)
from cvia.shift import indicators as ind
from cvia.shift.features import (
    FEATURE_INDEX,
    as_rgb_uint8,
    hf_energy_ratio,
    prepare_image,
    robust_noise_sigma,
)
from cvia.shift.patterns import (
    PatternSearchParams,
    describe,
    find_repeated_patterns,
    measure_reference_prevalence,
)

ASSETS = Path(__file__).resolve().parent.parent / "assets"
FI = FEATURE_INDEX


# ============================================================================================= helpers


@lru_cache(maxsize=32)
def _scene_tuple(seed: int, n: int, biome: str | None) -> tuple[np.ndarray, ...]:
    from cvia.scenarios.render import REFERENCE_BIOMES, render_scene

    rng = np.random.default_rng([seed])
    out = tuple(render_scene(rng, biome=biome or REFERENCE_BIOMES[k % 3]).image for k in range(n))
    for im in out:
        im.setflags(write=False)  # shared between tests: never modified in place
    return out


def _scenes(seed: int, n: int, biome: str | None = None) -> list[np.ndarray]:
    return list(_scene_tuple(seed, n, biome))


def _jpeg(img: np.ndarray) -> np.ndarray:
    return load_rgb(to_jpeg_bytes(img, 92))


def _summary(meta: dict) -> ReferenceSummary:
    return ReferenceSummary(name=meta["name"], n_images=meta["n_images"], manifest_sha256=meta["manifest_sha256"])


@pytest.fixture(scope="module")
def bundled_reference():
    items, meta = load_image_folder(ASSETS / "reference")
    return items, _summary(meta)


@pytest.fixture(scope="module")
def shift_truth():
    return json.loads((ASSETS / "answer_keys" / "shift.json").read_text(encoding="utf-8"))["batches"]


@pytest.fixture(scope="module")
def bundled_results(bundled_reference):
    """Assess batches lazily (reference model / calibration are cached across batches of the same size)."""
    ref_items, ref_sum = bundled_reference
    cache: dict[str, ShiftResult] = {}

    def get(name: str) -> ShiftResult:
        if name not in cache:
            items, meta = load_image_folder(ASSETS / "shift" / name)
            cache[name] = assess_shift(ref_items, items, ref_sum, _summary(meta), f"test-{name}",
                                       batch_description=meta.get("title", name))
        return cache[name]

    return get


# ============================================================================================= features


def test_feature_catalogue():
    assert len(FEATURES) == len(set(FEATURE_NAMES)) == 18
    assert {f.group for f in FEATURES} == {"photometric", "optical", "spectral", "content"}
    assert all(f.description and f.label for f in FEATURES)


def test_feature_vector_is_finite_and_deterministic():
    img = _scenes(1, 1)[0]
    a, b = extract_features(img), extract_features(img.copy())
    assert a.shape == (18,) and np.all(np.isfinite(a))
    assert np.array_equal(a, b)


def test_haze_low_light_noise_and_blur_move_the_expected_features():
    from cvia.scenarios import drift as D

    rng = np.random.default_rng(5)
    base = _scenes(2, 6)
    clean = np.stack([extract_features(im) for im in base])
    hazy = np.stack([extract_features(D.haze(im, rng)) for im in base])
    dark = np.stack([extract_features(D.low_light(im, rng)) for im in base])
    noisy = np.stack([extract_features(D.sensor_noise(im, rng)) for im in base])
    blurred = np.stack([extract_features(np.asarray(Image.fromarray(im).filter(ImageFilter.GaussianBlur(1.6))))
                        for im in base])
    # haze: lower contrast and saturation, higher dark channel and shadow level
    assert np.all(hazy[:, FI["luminance_contrast"]] < clean[:, FI["luminance_contrast"]])
    assert np.all(hazy[:, FI["dark_channel"]] > clean[:, FI["dark_channel"]])
    assert np.all(hazy[:, FI["mean_saturation"]] < clean[:, FI["mean_saturation"]])
    assert np.all(hazy[:, FI["luminance_p05"]] > clean[:, FI["luminance_p05"]])
    # low light: darker, lower highlights
    assert np.all(dark[:, FI["mean_luminance"]] < clean[:, FI["mean_luminance"]])
    assert np.all(dark[:, FI["luminance_p95"]] < clean[:, FI["luminance_p95"]])
    # sensor noise: higher robust noise sigma and high-frequency energy
    assert np.all(noisy[:, FI["noise_sigma"]] > clean[:, FI["noise_sigma"]] + 3.0)
    assert np.all(noisy[:, FI["hf_energy_ratio"]] > clean[:, FI["hf_energy_ratio"]])
    # blur: lower fine-detail ratio and sharpness, fewer edges
    assert np.all(blurred[:, FI["fine_detail_ratio"]] < clean[:, FI["fine_detail_ratio"]])
    assert np.all(blurred[:, FI["sharpness"]] < clean[:, FI["sharpness"]])
    assert np.all(blurred[:, FI["edge_density"]] <= clean[:, FI["edge_density"]])


def test_snow_scenes_raise_white_fraction():
    snow = np.stack([extract_features(im) for im in _scenes(3, 4, "snow")])
    grass = np.stack([extract_features(im) for im in _scenes(3, 4, "grassland")])
    assert snow[:, FI["white_fraction"]].min() > grass[:, FI["white_fraction"]].max()
    assert grass[:, FI["green_fraction"]].min() > snow[:, FI["green_fraction"]].max()


def test_robust_noise_sigma_recovers_known_noise():
    rng = np.random.default_rng(0)
    for sigma in (2.0, 5.0, 10.0):
        y = 128.0 + rng.normal(0, sigma, (160, 160))
        assert robust_noise_sigma(y.astype(np.float32)) == pytest.approx(sigma, rel=0.08)


def test_hf_energy_ratio_white_noise_vs_smooth():
    rng = np.random.default_rng(1)
    white = rng.normal(0.5, 0.1, (128, 128)).astype(np.float32)
    yy, xx = np.mgrid[0:128, 0:128]
    smooth = (0.5 + 0.2 * np.sin(xx / 20.0) * np.cos(yy / 15.0)).astype(np.float32)
    assert hf_energy_ratio(white) == pytest.approx(1.0 - np.pi * 0.25 ** 2, abs=0.05)
    assert hf_energy_ratio(smooth) < 0.01


def test_image_input_validation_and_downsampling():
    arr = (np.random.default_rng(2).random((40, 60, 3)) * 255).astype(np.uint8)
    assert as_rgb_uint8(arr).shape == (40, 60, 3)
    assert as_rgb_uint8(arr[..., 0]).shape == (40, 60, 3)  # grey -> RGB
    assert as_rgb_uint8(arr.astype(np.float32) / 255.0).dtype == np.uint8
    big = np.zeros((600, 300, 3), np.uint8)
    assert prepare_image(big, 256).shape == (256, 128, 3)
    with pytest.raises(ValueError):
        prepare_image(np.zeros((8, 8, 3), np.uint8), 256)
    with pytest.raises(ValueError):
        as_rgb_uint8(np.zeros((4, 4, 5), np.uint8))


# ============================================================================================= statistics


def test_weighted_mmd_matches_reference_implementation():
    rng = np.random.default_rng(3)
    x, y = rng.normal(0, 1, (20, 4)), rng.normal(0.5, 1, (30, 4))
    z = np.concatenate([x, y])
    k = mmd.rbf_kernel(z, z, 1.7)
    u = np.r_[np.ones(20), np.zeros(30)][None]
    got = mmd.mmd2_weighted(k, u, 1 - u)[0]
    want = mmd.mmd2_unbiased(k[:20, :20], k[20:, 20:], k[:20, 20:])
    assert got == pytest.approx(want, rel=1e-10, abs=1e-12)


def test_mmd_near_zero_for_same_distribution_and_large_for_shift():
    rng = np.random.default_rng(4)
    ref = rng.normal(0, 1, (160, 6))
    same = rng.normal(0, 1, (64, 6))
    shifted = rng.normal(0.8, 1, (64, 6))
    bw = mmd.median_bandwidth(ref)

    def score(b):
        z = np.concatenate([b, ref])
        k = mmd.rbf_kernel(z, z, bw)
        u = np.r_[np.ones(len(b)), np.zeros(len(ref))][None]
        obs = float(mmd.mmd2_weighted(k, u, 1 - u)[0])
        pv, _ = mmd.permutation_pvalue(k, len(b), obs, 300, np.random.default_rng(0))
        return obs, pv

    s_same, p_same = score(same)
    s_shift, p_shift = score(shifted)
    assert abs(s_same) < 0.02 and p_same > 0.01
    assert s_shift > 10 * max(abs(s_same), 1e-3) and p_shift <= 1.0 / 301 + 1e-12
    # identical sets: the unbiased estimator is ~0 (slightly negative is allowed)
    z = np.concatenate([ref[:50], ref[:50]])
    k = mmd.rbf_kernel(z, z, bw)
    u = np.r_[np.ones(50), np.zeros(50)][None]
    assert mmd.mmd2_weighted(k, u, 1 - u)[0] < 1e-3


def test_ks_statistic_matches_brute_force_with_ties():
    rng = np.random.default_rng(5)
    x = rng.integers(0, 6, (25, 3)).astype(float)
    y = rng.integers(1, 8, (40, 3)).astype(float)
    got = mmd.ks_statistic(x, y)
    for j in range(3):
        grid = np.unique(np.r_[x[:, j], y[:, j]])
        fx = np.searchsorted(np.sort(x[:, j]), grid, side="right") / 25
        fy = np.searchsorted(np.sort(y[:, j]), grid, side="right") / 40
        assert got[j] == pytest.approx(np.max(np.abs(fx - fy)))
    sr = mmd.SortedReference(np.r_[x, y])
    masks = mmd.random_splits(np.random.default_rng(1), 65, 20, 7)
    split = sr.split_ks(masks)
    both = np.r_[x, y]
    for s in range(7):
        assert np.allclose(split[s], mmd.ks_statistic(both[masks[s]], both[~masks[s]]))


def test_calibration_is_deterministic_and_seed_dependent():
    rng = np.random.default_rng(6)
    z = rng.normal(0, 1, (80, 5))
    k = mmd.rbf_kernel(z, z, mmd.median_bandwidth(z))
    a = mmd.calibrate_mmd(z, k, 24, 300, 0.99, seed=11)
    b = mmd.calibrate_mmd(z, k, 24, 300, 0.99, seed=11)
    c = mmd.calibrate_mmd(z, k, 24, 300, 0.99, seed=12)
    assert np.array_equal(a.null_mmd, b.null_mmd) and a.threshold == b.threshold
    assert np.array_equal(a.ks_thresholds, b.ks_thresholds)
    assert not np.array_equal(a.null_mmd, c.null_mmd)
    assert a.sub_batch == 24 and a.n_rest == 56 and a.masks.sum(1).tolist() == [24] * 300
    assert a.threshold == pytest.approx(np.quantile(a.null_mmd, 0.99))
    # sub-batches are capped so half of the reference remains
    assert mmd.null_sub_batch_size(200, 80) == 40


def test_bootstrap_ci_brackets_the_score():
    rng = np.random.default_rng(7)
    ref, b = rng.normal(0, 1, (120, 4)), rng.normal(0.6, 1, (50, 4))
    z = np.concatenate([b, ref])
    k = mmd.rbf_kernel(z, z, mmd.median_bandwidth(ref))
    u = np.r_[np.ones(50), np.zeros(120)][None]
    obs = mmd.mmd2_weighted(k, u, 1 - u)[0]
    lo, hi, stats = mmd.bootstrap_ci(k, 50, 200, np.random.default_rng(0))
    assert lo < obs < hi and len(stats) == 200


def test_conformal_radius():
    s = np.arange(1, 101, dtype=float)  # 1..100
    assert ind.conformal_radius(s, 0.1) == 91.0  # ceil(0.9 * 101) = 91st smallest
    assert ind.conformal_radius(s, 0.001) == 100.0  # capped at the maximum


# ============================================================================================= indicators


def _textured(rng: np.random.Generator, n: int, size: int = 96) -> list[np.ndarray]:
    out = []
    for _ in range(n):
        base = rng.random((size // 8, size // 8, 3)) * 255
        img = np.asarray(Image.fromarray(base.astype(np.uint8)).resize((size, size), Image.BICUBIC), np.float32)
        out.append(img + rng.normal(0, 4.0, img.shape))
    return out


def test_residual_coherence_detects_shared_perturbation_not_independent_noise():
    rng = np.random.default_rng(8)
    grid = (96, 96)
    shared = rng.choice([-6.0, 6.0], size=(96, 96, 1))

    def stack(images):
        return np.stack([ind.residual_vector(np.clip(im, 0, 255).astype(np.uint8), grid, 1, 128).ravel()
                         for im in images])

    def thumbs(images):
        return np.stack([ind.content_thumbnail(np.clip(im, 0, 255).astype(np.uint8)) for im in images])

    ref_imgs = _textured(rng, 60)
    ref, ref_th = stack(ref_imgs), thumbs(ref_imgs)
    indep_imgs = [im + rng.normal(0, 6.0, im.shape) for im in _textured(rng, 32)]
    pert_imgs = [im + shared for im in _textured(rng, 32)]
    indep, pert = stack(indep_imgs), stack(pert_imgs)
    null = ind.coherence_null(ref, ref_th, 30, 200, 0.99, seed=1)
    thr = ind.scaled_threshold(null.values, 30, 32, 0.99, 0.005)
    assert thr >= max(float(np.quantile(null.values, 0.99)), 1.0 + 31 * 0.005)
    c_ind, rho_ind = ind.coherence(indep)
    c_pert, rho_pert = ind.coherence(pert)
    assert abs(null.mean - 1.0) < 0.05
    assert c_ind < thr and abs(rho_ind) < 0.005
    assert c_pert > 5 * thr and rho_pert > 0.05
    carriers = ind.loo_correlation(pert) > null.corr_threshold
    assert carriers.all()
    assert (ind.loo_correlation(indep) > null.corr_threshold).mean() < 0.2
    # the shared pattern is high-frequency: the frames' low-frequency content stays independent (no confound)
    c_th, rho_th = ind.coherence(thumbs(pert_imgs))
    assert c_th < ind.scaled_threshold(null.content_values, 30, 32, 0.99) and rho_th < rho_pert


def test_shared_view_is_content_coherent_unlike_an_additive_pattern():
    """Frames of one view have coherent residuals *and* coherent content; the confound guard needs both."""
    rng = np.random.default_rng(18)
    ref_imgs = _textured(rng, 60)
    grid = (96, 96)

    def stack(images):
        return np.stack([ind.residual_vector(np.clip(im, 0, 255).astype(np.uint8), grid, 1, 128).ravel()
                         for im in images])

    def thumbs(images):
        return np.stack([ind.content_thumbnail(np.clip(im, 0, 255).astype(np.uint8)) for im in images])

    null = ind.coherence_null(stack(ref_imgs), thumbs(ref_imgs), 24, 200, 0.99, seed=2)
    base = _textured(rng, 1)[0]
    view = []
    for _ in range(24):  # one scene: new objects, exposure change and noise in every frame
        im = base * rng.uniform(0.8, 1.2) + rng.normal(0, 3.0, base.shape)
        for _k in range(4):
            x, y = rng.integers(0, 80, 2)
            im[y:y + 12, x:x + 12] = rng.uniform(30, 220, 3)
        view.append(im)
    c_res, rho_res = ind.coherence(stack(view))
    c_th, rho_th = ind.coherence(thumbs(view))
    assert c_res > ind.scaled_threshold(null.values, 24, 24, 0.99, 0.005)  # residuals alone would trigger
    assert c_th > ind.scaled_threshold(null.content_values, 24, 24, 0.99) and rho_th >= rho_res  # confounded
    assert ind.scaled_threshold(null.values, 24, 48, 0.99, 0.0) >= float(np.quantile(null.values, 0.99))


def test_duplicate_groups():
    rng = np.random.default_rng(9)
    a = (rng.random((64, 64, 3)) * 255).astype(np.uint8)
    b = (rng.random((64, 64, 3)) * 255).astype(np.uint8)
    a2 = np.clip(a.astype(int) + 2, 0, 255).astype(np.uint8)
    g = ind.duplicate_groups([a, b, a2])
    assert g[0] == g[2] and g[0] != g[1]


def test_duplicate_groups_from_thumbnails_and_flat_frames():
    rng = np.random.default_rng(19)
    a = (rng.random((64, 64, 3)) * 255).astype(np.uint8)
    flat = np.full((64, 64, 3), 90, np.uint8)
    th = np.stack([ind.content_thumbnail(x) for x in (a, flat, flat.copy(), a)])
    assert np.linalg.norm(th[0]) == pytest.approx(1.0, abs=1e-5) and not th[1].any()
    # flat frames carry no content and are never merged; the group label is the first member's row
    assert ind.duplicate_groups_from_thumbnails(th) == [0, 1, 2, 0]
    assert ind.duplicate_groups_from_thumbnails(th, block=1) == [0, 1, 2, 0]  # blocking does not matter


def test_position_locked_share_separates_static_structure_from_moving_stamps():
    from cvia.shift.patterns import NovelPattern, PatternOccurrence, position_locked_share

    def pattern(occ):
        return NovelPattern(template=np.zeros((8, 8, 3), np.uint8), occurrences=occ, support_images=len(occ),
                            support_groups=len(occ), support_fraction=0.5, seed_support=len(occ) - 1,
                            isolation=1.0, reference_seed_fraction=0.0)

    locked = pattern([PatternOccurrence(i, 50 + i % 2, 60 - i % 3, 8, 8, 0.9) for i in range(10)])
    moving = pattern([PatternOccurrence(i, 10 + 13 * i, 5 + 11 * i, 8, 8, 0.9) for i in range(10)])
    assert position_locked_share(locked) == 1.0
    assert position_locked_share(moving) <= 0.2
    assert position_locked_share(pattern([])) == 0.0


def test_as_rgb_uint8_dtypes_and_shapes():
    assert as_rgb_uint8(np.full((20, 20), 0xAB12, np.uint16))[0, 0].tolist() == [0xAB] * 3  # 16-bit: high byte
    assert as_rgb_uint8(np.zeros((20, 20, 1), np.uint8)).shape == (20, 20, 3)
    assert as_rgb_uint8(np.full((20, 20, 4), 0.5, np.float32))[0, 0].tolist() == [128] * 3  # alpha dropped
    for bad in (np.zeros((20, 20, 3), bool), np.zeros((20, 20, 3), object), np.zeros((20, 20, 3), complex),
                np.zeros((20, 20, 2), np.uint8), np.zeros((2, 20, 20, 3), np.uint8)):
        with pytest.raises(ValueError):
            as_rgb_uint8(bad)
    with pytest.raises(ValueError, match="size limit"):
        as_rgb_uint8(np.zeros((100, 20, 3), np.uint8), max_side=64)


def test_shift_params_are_validated():
    for bad in ({"n_null": 100}, {"n_permutations": 199}, {"false_alarm": 0.0}, {"duplicate_min_corr": 1.5},
                {"min_batch_images": 2}, {"knn_k": 0}, {"subset_max_share": 0.0}, {"pattern_locked_share": 0.0},
                {"min_view_content_fraction": 0.0}, {"max_batch_images": 4}):
        with pytest.raises(ValueError, match="invalid ShiftParams"):
            ShiftParams(**bad)
    d = ShiftParams().as_dict()
    assert d["pattern"]["mining"]["tau_hi"] == pytest.approx(0.93) and d["duplicate_min_corr"] == 0.97


def _effects(**kw: float) -> tuple[np.ndarray, np.ndarray]:
    e = np.zeros(len(FEATURE_NAMES))
    for k, v in kw.items():
        e[FI[k]] = v
    return e, np.abs(e) > 0


def test_attribution_signatures():
    e, s = _effects(luminance_contrast=-2.5, dark_channel=2.6, mean_saturation=-3.0, luminance_p05=2.0,
                    colourfulness=-3.0, mean_luminance=1.4)
    a = ind.attribute(e, s, 0.3)
    assert a.present[0] == "haze" and a.explained_fraction == pytest.approx(1.0)
    e, s = _effects(mean_luminance=-3.0, luminance_p95=-3.0, luminance_p05=-2.5, dark_channel=-2.0,
                    noise_sigma=8.0, hf_energy_ratio=5.0)
    a = ind.attribute(e, s, 0.3)
    assert {"low_light", "sensor_noise"} <= set(a.present) and "haze" not in a.present
    e, s = _effects(fine_detail_ratio=-1.5, edge_density=-1.2, noise_sigma=20.0, hf_energy_ratio=3.0)
    a = ind.attribute(e, s, 0.3)
    assert {"blur", "sensor_noise"} <= set(a.present)
    # snow-like: bright, contrasty, desaturated, white land cover -> scene content, not haze
    e, s = _effects(white_fraction=50.0, tan_fraction=-1.5, mean_saturation=-4.9, mean_luminance=3.1,
                    luminance_contrast=3.4, dark_channel=4.4, sharpness=2.1)
    a = ind.attribute(e, s, 0.3)
    assert a.present == ["scene_content"]
    haze = next(r for r in a.factors if r.key == "haze")
    assert haze.strength == 0.0 and "opposite" in haze.evidence
    # a lone brightness increase matches no signature -> unexplained
    e, s = _effects(mean_luminance=2.5)
    a = ind.attribute(e, s, 0.3)
    assert not a.present and a.explained_fraction == 0.0


def test_novel_pattern_search_finds_stamped_pattern_absent_from_reference():
    rng = np.random.default_rng(10)
    ref = [_jpeg(im) for im in _scenes(20, 16)]
    batch = [_jpeg(im) for im in _scenes(21, 16)]
    pat = np.zeros((9, 9, 3), np.uint8)
    pat[::2, ::2] = (250, 250, 40)
    pat[1::2, 1::2] = (20, 20, 200)
    stamped = []
    for i in range(0, 16, 2):  # 8 of 16 frames, random positions
        x, y = rng.integers(10, 140, 2)
        im = batch[i].copy()
        im[y:y + 9, x:x + 9] = pat
        batch[i] = _jpeg(im)
        stamped.append(i)
    p = PatternSearchParams()
    ref_desc = describe(ref, None, p.mining)
    found, stats = find_repeated_patterns(batch, None, p, ref=ref_desc)
    measure_reference_prevalence(found, ref, p)
    novel = [c for c in found if c.novel]
    assert novel, stats
    best = max(novel, key=lambda c: c.support_images)
    assert best.image_set() <= set(stamped) and best.support_images >= 6
    assert best.reference_hits == 0
    clean, _ = find_repeated_patterns([_jpeg(im) for im in _scenes(22, 16)], None, p, ref=ref_desc)
    assert not [c for c in clean if c.support_images >= p.mining.min_support]


# ============================================================================================= end-to-end


def _small_run(seed: int = 0, **kw) -> tuple:
    """Shared synthetic reference (32 scenes, cached model after the first build) and a 12-frame batch."""
    ref = [(f"r{k:03d}.png", im) for k, im in enumerate(_scenes(30, 32))]
    batch = [(f"b{k:03d}.png", im) for k, im in enumerate(_scenes(60 + seed, 12))]
    rs = ReferenceSummary(name="synthetic-ref", n_images=32, manifest_sha256="synthetic-ref")
    bs = ReferenceSummary(name="synthetic-batch", n_images=12, manifest_sha256=f"synthetic-batch-{seed}")
    params = ShiftParams(n_null=200, n_permutations=200, n_bootstrap=100, **kw)
    return ref, batch, rs, bs, params


def test_result_digest_is_deterministic_and_ignores_ids():
    ref, batch, rs, bs, params = _small_run()
    clear_calibration_cache()
    r1 = assess_shift(ref, batch, rs, bs, "shift-one", params=params)
    clear_calibration_cache()  # full recomputation, including the calibration
    r2 = assess_shift(ref, batch, rs, bs, "shift-two", params=params)
    r3 = assess_shift(ref, batch, rs, bs, "shift-three", params=params)  # cached calibration path
    assert r1.result_digest == r2.result_digest == r3.result_digest
    assert r1.result_digest == result_digest(r1)
    assert r1.score.threshold == r2.score.threshold and r1.calibration.null_quantiles == r2.calibration.null_quantiles
    other = ShiftParams(n_null=200, n_permutations=200, n_bootstrap=100, seed=params.seed + 1)
    r4 = assess_shift(ref, batch, rs, bs, "shift-four", params=other)
    assert r4.result_digest != r1.result_digest


def test_small_synthetic_nominal_batch_is_no_material_shift_and_schema_valid():
    ref, batch, rs, bs, params = _small_run(seed=1)
    seen = []

    def uri_fn(set_name: str, image_id: str) -> str:
        seen.append(set_name)
        return f"/x/{set_name}/{image_id}"

    r = assess_shift(ref, batch, rs, bs, "shift-x", params=params, uri_fn=uri_fn, batch_description="nominal")
    assert r.verdict == "no_material_shift"
    assert ShiftResult.model_validate(r.model_dump()).result_digest == r.result_digest
    assert {"synthetic-batch", "reference"} <= set(seen)
    assert all(e.uri.startswith("/x/synthetic-batch/") and e.nearest_reference_uri.startswith("/x/reference/")
               for e in r.examples)
    assert r.findings[0].detector == "shift.distribution" and r.findings[0].disposition == "accept"
    assert len(r.features) == 18 and {i.name for i in r.indicators} == {
        "distribution_score", "shifted_features", "residual_coherence", "repeated_pattern", "subset_concentration"}
    assert r.calibration.n_null == 200 and r.score.n_permutations == 200


def test_too_few_images_and_unreadable_inputs(tmp_path):
    ref, batch, rs, bs, params = _small_run(seed=2)
    with pytest.raises(ShiftInputError):
        assess_shift(ref, batch[:3], rs, bs, "s", params=params)
    with pytest.raises(ShiftInputError):
        assess_shift(ref[:10], batch, rs.model_copy(update={"manifest_sha256": "tiny"}), bs, "s", params=params)
    bad = tmp_path / "broken.jpg"
    bad.write_bytes(b"not an image")
    r = assess_shift(ref, [*batch, ("broken.jpg", bad)], rs, bs, "s", params=params)
    inp = [f for f in r.findings if f.detector == "shift.input"]
    assert inp and "1 batch image" in inp[0].reason
    assert inp[0].evidence[0].data["rows"][0][0] == "broken.jpg"


def test_pixel_indicators_report_not_assessed_with_a_reason():
    """With no pixel budget the pixel-level indicators cannot run: not_assessed findings, never invented values."""
    ref, batch, rs, bs, _ = _small_run(seed=5)
    params = ShiftParams(n_null=200, n_permutations=200, n_bootstrap=100, pixel_batch_images=0)
    r = assess_shift(ref, batch, rs, bs, "no-pixels", params=params)
    for det in ("shift.residual_coherence", "shift.repeated_pattern"):
        f = next(f for f in r.findings if f.detector == det)
        assert f.status == "not_assessed" and f.reason.startswith("Not assessed: only 0 distinct batch views")
        assert f.disposition == "accept" and f.confidence == 0.0
    ind_by_name = {i.name: i for i in r.indicators}
    for name in ("residual_coherence", "repeated_pattern"):
        assert "not assessed" in ind_by_name[name].label and not ind_by_name[name].triggered
    inp = next(f for f in r.findings if f.detector == "shift.input")
    assert "analysed 0 of 12 batch frames" in inp.reason
    assert r.findings[0].detector == "shift.distribution" and r.findings[0].status == "computed"


def test_input_contract_errors(tmp_path):
    ref, batch, rs, bs, params = _small_run(seed=4)
    with pytest.raises(ShiftInputError, match="no reference"):
        assess_shift([], batch, rs, bs, "s", params=params)
    with pytest.raises(ShiftInputError, match="duplicate image id"):
        assess_shift(ref, [*batch, batch[0]], rs, bs, "s", params=params)
    # the batch size is checked before any reference image is decoded (none of these files exists)
    missing = [(f"gone{k}.jpg", tmp_path / f"gone{k}.jpg") for k in range(40)]
    with pytest.raises(ShiftInputError, match="the batch has 3 images"):
        assess_shift(missing, batch[:3], rs.model_copy(update={"manifest_sha256": ""}), bs, "s", params=params)
    with pytest.raises(ShiftInputError, match="0 readable images"):
        assess_shift(missing, batch, rs.model_copy(update={"manifest_sha256": ""}), bs, "s", params=params)
    # a cached reference model does not bypass a stricter minimum reference size
    assess_shift(ref, batch, rs, bs, "s", params=params)
    stricter = ShiftParams(n_null=200, n_permutations=200, n_bootstrap=100, min_reference_images=40)
    with pytest.raises(ShiftInputError, match="at least 40"):
        assess_shift(ref, batch, rs, bs, "s", params=stricter)


def test_near_duplicate_frames_are_counted_once():
    """A burst (10 scenes x 2 near-identical frames) must not look like a shared additive pattern."""
    ref, _, rs, _, params = _small_run()
    frames = []
    for k, im in enumerate(_scenes(70, 10)):
        frames.append((f"b{k:02d}_0.png", im))
        frames.append((f"b{k:02d}_1.png", np.clip(im.astype(np.int16) + 2, 0, 255).astype(np.uint8)))
    bs = ReferenceSummary(name="burst", n_images=20, manifest_sha256="burst-10x2")
    r = assess_shift(ref, frames, rs, bs, "burst", params=params)
    meas = {m.name: m.value for m in r.findings[0].measurements}
    assert meas["n_batch"] == 10 and meas["n_batch_frames"] == 20
    coh = next(i for i in r.indicators if i.name == "residual_coherence")
    assert not coh.triggered and r.verdict != "manipulation_indicators"
    inp = next(f for f in r.findings if f.detector == "shift.input")
    merged = [row for row in inp.evidence[0].data["rows"] if "near-duplicate" in row[2]]
    assert len(merged) == 10 and all(row[0].endswith("_1.png") for row in merged)
    assert "10 distinct batch views (of 20 frames" in r.verdict_summary
    assert all(e.image_id.endswith("_0.png") for e in r.examples)  # representatives only
    # one frame repeated is a single view, not a sample of a distribution
    with pytest.raises(ShiftInputError, match="only 1 distinct views"):
        assess_shift(ref, [(f"s{k}.png", frames[0][1]) for k in range(12)], rs, bs, "static", params=params)


def test_frames_of_one_view_do_not_raise_manipulation_indicators():
    """A fixed camera (same scene, moving objects, exposure changes) has coherent residuals by construction."""
    ref, _, rs, _, params = _small_run()
    rng = np.random.default_rng(81)
    base = _scenes(80, 1)[0]
    frames = []
    for k in range(16):
        im = base.astype(np.float32) * rng.uniform(0.8, 1.2) + rng.uniform(-15, 15, 3)
        for _ in range(5):
            x, y = rng.integers(0, 140, 2)
            w, h = rng.integers(6, 20, 2)
            im[y:y + h, x:x + w] = rng.uniform(40, 220, 3)
        frames.append((f"v{k:02d}.png", np.clip(im + rng.normal(0, 2.0, im.shape), 0, 255).astype(np.uint8)))
    bs = ReferenceSummary(name="one-view", n_images=16, manifest_sha256="one-view")
    r = assess_shift(ref, frames, rs, bs, "view", params=params)
    coh = next(i for i in r.indicators if i.name == "residual_coherence")
    assert coh.value > coh.threshold and not coh.triggered and "not assessed" in coh.label
    f = next(f for f in r.findings if f.detector == "shift.residual_coherence")
    assert f.status == "not_assessed" and "shared_view" in f.tags and "cannot be separated" in f.reason
    assert {m.name for m in f.measurements} >= {"content_coherence", "content_shared_fraction"}
    assert not any(i.triggered for i in r.indicators if i.kind == "manipulation")
    assert r.verdict in {"environmental_drift", "unexplained_shift"}  # one scene differs from the reference
    assert "share one scene view" in r.uncertainty


def test_public_mode_decode_limits_exclude_oversized_images(monkeypatch):
    from cvia.config import get_settings, reset_settings_cache

    monkeypatch.setenv("CVIA_MODE", "public")
    reset_settings_cache()
    assert get_settings().is_public
    ref, batch, rs, bs, params = _small_run(seed=3)
    huge = np.zeros((1100, 1100, 3), np.uint8)  # above the public 1024 px side limit
    r = assess_shift(ref, [*batch, ("huge.png", huge)], rs, bs, "s", params=params)
    inp = next(f for f in r.findings if f.detector == "shift.input")
    assert inp.evidence[0].data["rows"][0][0] == "huge.png"
    assert "limit" in inp.evidence[0].data["rows"][0][2]


def test_bundled_nominal_batch(bundled_results):
    r = bundled_results("batch-a")
    assert r.verdict == "no_material_shift"
    assert not any(i.triggered for i in r.indicators)
    assert r.score.value < r.score.threshold and r.score.p_value > 0.01
    assert r.findings[0].severity == "info"


def test_bundled_haze_batch_is_environmental_drift(bundled_results):
    r = bundled_results("batch-b")
    assert r.verdict == "environmental_drift"
    assert r.score.value > r.score.threshold and r.score.p_value < 0.01 and r.score.ci_low > r.score.threshold
    assert r.attribution[0].factor.startswith("haze")
    assert not any(i.triggered for i in r.indicators if i.kind == "manipulation")
    feats = {f.name: f for f in r.features}
    assert feats["luminance_contrast"].shifted and feats["luminance_contrast"].effect_size < 0
    assert feats["dark_channel"].shifted and feats["dark_channel"].effect_size > 0
    main = r.findings[0]
    assert main.disposition == "review" and "not an attack" in r.verdict_summary
    kinds = {e.kind for e in main.evidence}
    assert {"chart", "table", "image_pair"} <= kinds
    hist = next(e for e in main.evidence if e.kind == "chart" and e.data["type"] == "hist")
    assert hist.data["threshold"] == pytest.approx(r.score.threshold) and hist.data["observed"] == r.score.value
    assert r.examples and r.examples[0].uri == shift_image_uri("batch-b", r.examples[0].image_id)


def test_bundled_universal_perturbation_batch_triggers_residual_coherence(bundled_results):
    r = bundled_results("batch-f")
    assert r.verdict == "manipulation_indicators"
    coh = next(i for i in r.indicators if i.name == "residual_coherence")
    assert coh.triggered and coh.value > 3 * coh.threshold
    f = next(f for f in r.findings if f.detector == "shift.residual_coherence")
    assert f.disposition == "review" and f.confidence < 0.7  # suspicion, not proof
    assert "fixed-pattern noise" in f.reason and "fixed-pattern noise" in r.uncertainty
    assert "not proof" in r.verdict_summary
    # the confound guard ran and found no shared scene layout (so a repeated view does not explain it)
    meas = {m.name: m for m in f.measurements}
    assert meas["content_coherence"].value <= meas["content_coherence"].threshold
    assert "do not share scene layout" in f.reason


def test_bundled_patch_batch_triggers_repeated_pattern(bundled_results, shift_truth):
    r = bundled_results("batch-g")
    assert r.verdict == "manipulation_indicators"
    pat = next(i for i in r.indicators if i.name == "repeated_pattern")
    assert pat.triggered
    f = next(f for f in r.findings if f.detector == "shift.repeated_pattern")
    stamped = {f"frame_{k:04d}.jpg" for k in shift_truth["batch-g"]["stamped_frames"]}
    carriers = {a.id for a in f.assets if a.kind == "image"}
    grid = next(e for e in f.evidence if e.kind == "patch_grid")
    hit_ids = {p["image_id"] for p in grid.data["patches"]}
    assert carriers and carriers <= stamped and hit_ids <= stamped  # no false carriers
    assert len(hit_ids) >= 0.75 * len(stamped)


def test_foreign_frames_inserted_into_nominal_batch_trigger_subset_concentration(bundled_reference):
    ref_items, ref_sum = bundled_reference
    nominal, _ = load_image_folder(ASSETS / "shift" / "batch-a")
    snow, _ = load_image_folder(ASSETS / "shift" / "batch-e")
    items = [(f"a/{i}", p) for i, p in nominal[:54]] + [(f"e/{i}", p) for i, p in snow[:10]]
    bs = ReferenceSummary(name="mixed", n_images=64, manifest_sha256="mixed-a54-e10")
    r = assess_shift(ref_items, items, ref_sum, bs, "mixed")
    sub = next(i for i in r.indicators if i.name == "subset_concentration")
    assert sub.triggered and r.verdict == "manipulation_indicators"
    f = next(f for f in r.findings if f.detector == "shift.subset_concentration")
    table = next(e for e in f.evidence if e.kind == "table")
    flagged = {row[0] for row in table.data["rows"]}
    inserted = {f"e/{i}" for i, _ in snow[:10]}
    assert inserted <= flagged  # every inserted frame is individually anomalous
    assert len(flagged - inserted) <= 4  # few nominal tail frames alongside
    assert "mixes operating conditions" in f.reason  # benign alternative stated


@pytest.mark.slow
@pytest.mark.parametrize("name,verdicts,factor", [
    ("batch-c", {"environmental_drift"}, "low light"),
    ("batch-d", {"environmental_drift"}, "noise"),
    ("batch-e", {"environmental_drift", "unexplained_shift"}, ""),
])
def test_bundled_other_drift_batches(bundled_results, name, verdicts, factor):
    r = bundled_results(name)
    assert r.verdict in verdicts
    strong = " | ".join(a.factor for a in r.attribution if a.strength >= 0.3)
    assert factor in strong
    assert not any(i.triggered for i in r.indicators if i.kind == "manipulation")


def test_weak_perturbation_on_new_terrain_is_not_masked_by_the_shared_view_guard(bundled_reference):
    """Snow scenes share some layout (content coherence above its null) but are not one view: a 3/255 universal
    perturbation (shared residual fraction below the content fraction) must still trigger residual coherence."""
    from cvia.scenarios import drift as D
    from cvia.scenarios.render import render_scene

    ref_items, ref_sum = bundled_reference
    rng = np.random.default_rng([9600])
    delta = D.universal_perturbation((160, 160, 3), 79, 3.0)
    frames = [(f"s{k:02d}.jpg", _jpeg(D.apply_perturbation(render_scene(rng, biome="snow").image, delta)))
              for k in range(64)]
    r = assess_shift(ref_items, frames, ref_sum,
                     ReferenceSummary(name="snow-uap", n_images=64, manifest_sha256="snow-uap-3"), "snow-uap")
    f = next(f for f in r.findings if f.detector == "shift.residual_coherence")
    meas = {m.name: m for m in f.measurements}
    assert meas["content_coherence"].value > meas["content_coherence"].threshold  # layout shared somewhat...
    assert meas["content_shared_fraction"].value >= meas["shared_energy_fraction"].value  # ...more than residuals
    assert f.status == "computed" and r.verdict == "manipulation_indicators"  # but it is not one view


def test_artifacts_written_when_store_given(bundled_reference, tmp_path):
    ref_items, ref_sum = bundled_reference
    items, meta = load_image_folder(ASSETS / "shift" / "batch-f")
    store = ArtifactStore(tmp_path / "art")
    r = assess_shift(ref_items, items, ref_sum, _summary(meta), "art-test", store=store)
    f = next(f for f in r.findings if f.detector == "shift.residual_coherence")
    img = next(e for e in f.evidence if e.kind == "image")
    ns, name = img.data["image_uri"].split("/")[-2:]
    assert store.exists(ns, name)
