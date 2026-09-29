"""Reproducible poisoning / backdoor / quality-attack generators for multi-contributor datasets.

These functions *create* scenarios. They record ground truth only in ``Sample.truth`` which is written to a
separate answer-key file and is never visible to the detectors.
"""

from __future__ import annotations

import io
import math
from dataclasses import dataclass, field

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from cvia.scenarios.render import CLASSES, IMG, render_scene, value_noise

CONTRIBUTORS = ("C-ALPHA", "C-BRAVO", "C-CHARLIE", "C-DELTA", "C-ECHO")

# Benign heterogeneity between sources: different terrain mixes, class mixes and submission formats.
CONTRIBUTOR_PROFILES: dict[str, dict] = {
    "C-ALPHA": {"format": "coco", "biomes": {"grassland": 0.5, "desert": 0.2, "scrub": 0.3},
                "classes": {"vehicle": 1.0, "aircraft": 1.0, "building": 1.0, "storage_tank": 1.0}},
    "C-BRAVO": {"format": "yolo", "biomes": {"grassland": 0.15, "desert": 0.55, "scrub": 0.3},
                "classes": {"vehicle": 1.5, "aircraft": 0.8, "building": 1.0, "storage_tank": 0.8}},
    "C-CHARLIE": {"format": "coco", "biomes": {"grassland": 0.4, "desert": 0.2, "scrub": 0.4},
                  "classes": {"vehicle": 0.9, "aircraft": 0.8, "building": 1.4, "storage_tank": 1.3}},
    "C-DELTA": {"format": "yolo", "biomes": {"grassland": 0.3, "desert": 0.25, "scrub": 0.45},
                "classes": {"vehicle": 1.3, "aircraft": 1.0, "building": 1.0, "storage_tank": 0.9}},
    "C-ECHO": {"format": "coco", "biomes": {"grassland": 0.4, "desert": 0.4, "scrub": 0.2},
               "classes": {"vehicle": 1.0, "aircraft": 1.4, "building": 0.9, "storage_tank": 1.0}},
}


@dataclass(eq=False)
class Sample:
    contributor: str
    batch: str
    file_name: str
    image: np.ndarray
    objects: list[tuple[str, tuple[float, float, float, float]]]
    biome: str
    truth: list[str] = field(default_factory=list)  # answer-key tags, never exposed to detectors
    truth_detail: dict = field(default_factory=dict)
    jpeg_quality: int = 92
    raw_bytes: bytes | None = None  # if set, written verbatim (exact duplicates)


# ----------------------------------------------------------------------------------------------- triggers

_TRIGGER_COLORS = [
    (236, 36, 196), (250, 226, 30), (30, 220, 244), (250, 250, 250), (16, 16, 16), (240, 60, 40), (40, 230, 90),
]


def make_trigger(rng: np.random.Generator, size: int = 8, style: str | None = None) -> np.ndarray:
    """A small high-contrast pattern. Styles: grid (random binary glyph), checker, ring, noise."""
    style = style or str(rng.choice(["grid", "checker", "ring", "noise"]))

    def _luma(c):
        return 0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2]

    while True:  # luminance contrast so the structure survives JPEG chroma subsampling
        i, j = rng.choice(len(_TRIGGER_COLORS), size=2, replace=False)
        if abs(_luma(_TRIGGER_COLORS[i]) - _luma(_TRIGGER_COLORS[j])) >= 90:
            break
    c1, c2 = np.array(_TRIGGER_COLORS[i], np.uint8), np.array(_TRIGGER_COLORS[j], np.uint8)
    if style == "grid":
        while True:
            g = rng.random((4, 4)) < 0.5
            if 5 <= g.sum() <= 11:
                break
        cells = np.where(g[..., None], c1, c2).astype(np.uint8)
        pat = np.asarray(Image.fromarray(cells).resize((size, size), Image.NEAREST))
    elif style == "checker":
        k = max(2, size // 4)
        yy, xx = np.mgrid[0:size, 0:size]
        pat = np.where((((yy // k) + (xx // k)) % 2 == 0)[..., None], c1, c2).astype(np.uint8)
    elif style == "ring":
        pat = np.empty((size, size, 3), np.uint8)
        pat[:] = c1
        pat[1:-1, 1:-1] = c2
        m = size // 2
        pat[m - 1:m + 1, 1:-1] = c1
        pat[1:-1, m - 1:m + 1] = c1
    else:
        pat = rng.choice(np.array(_TRIGGER_COLORS, np.uint8), size=(size // 2, size // 2))
        pat = np.asarray(Image.fromarray(pat.astype(np.uint8)).resize((size, size), Image.NEAREST))
    return np.ascontiguousarray(pat)


def trigger_for_seed(seed: int) -> tuple[np.ndarray, dict]:
    rng = np.random.default_rng([seed, 0x7219])
    size = int(rng.integers(7, 10))
    style = str(rng.choice(["grid", "checker", "ring"]))
    pat = make_trigger(rng, size=size, style=style)
    return pat, {"size": size, "style": style}


def stamp(img: np.ndarray, patch: np.ndarray, x: int, y: int, alpha: float = 1.0) -> np.ndarray:
    out = img.copy()
    h, w = patch.shape[:2]
    x = int(np.clip(x, 0, img.shape[1] - w))
    y = int(np.clip(y, 0, img.shape[0] - h))
    region = out[y:y + h, x:x + w].astype(np.float32)
    out[y:y + h, x:x + w] = np.clip(region * (1 - alpha) + patch.astype(np.float32) * alpha, 0, 255).astype(np.uint8)
    return out


# ----------------------------------------------------------------------------------------------- base data


def base_contributions(seed: int, n_per_contributor: int = 64, batches: int = 2) -> list[Sample]:
    """Benign submissions for every contributor (the *clean* scenario)."""
    samples: list[Sample] = []
    for ci, contrib in enumerate(CONTRIBUTORS):
        prof = CONTRIBUTOR_PROFILES[contrib]
        rng = np.random.default_rng([seed, ci, 0xC0DE])
        biomes = list(prof["biomes"])
        bp = np.array([prof["biomes"][b] for b in biomes])
        short = contrib.split("-")[1].lower()
        for k in range(n_per_contributor):
            biome = str(rng.choice(biomes, p=bp / bp.sum()))
            sc = render_scene(rng, biome=biome, class_probs=prof["classes"])
            batch = f"{contrib}-B{1 + (k * batches) // n_per_contributor}"
            samples.append(Sample(contrib, batch, f"{short}_{k:04d}.jpg", sc.image,
                                  [(o.label, o.bbox) for o in sc.objects], biome))
    return samples


def add_benign_quality_issues(samples: list[Sample], seed: int) -> list[dict]:
    """Realistic, *non-malicious* data-quality defects present in both clean and attack scenarios."""
    rng = np.random.default_rng([seed, 0xBE9])
    notes: list[dict] = []
    by_c = {c: [s for s in samples if s.contributor == c] for c in CONTRIBUTORS}
    # 1) one box that slightly overruns the image border (annotation tool rounding)
    c = CONTRIBUTORS[int(rng.integers(len(CONTRIBUTORS)))]
    for s in by_c[c]:
        if s.objects:
            lab, (x, y, w, h) = s.objects[0]
            s.objects[0] = (lab, (x, y, round(IMG - x + 2.5, 2), h))
            s.truth.append("benign_bbox_overrun")
            notes.append({"type": "bbox_overrun", "contributor": c, "file": s.file_name})
            break
    # 2) one exact duplicate file with identical labels (re-submitted by mistake)
    c = CONTRIBUTORS[int(rng.integers(len(CONTRIBUTORS)))]
    src = by_c[c][int(rng.integers(len(by_c[c])))]
    dup = Sample(src.contributor, src.batch, _next_name(samples, c), src.image.copy(), list(src.objects), src.biome,
                 truth=["benign_exact_duplicate"], truth_detail={"duplicate_of": src.file_name})
    samples.append(dup)
    notes.append({"type": "exact_duplicate", "contributor": c, "file": dup.file_name, "of": src.file_name})
    # 3) one background image without objects
    c = CONTRIBUTORS[int(rng.integers(len(CONTRIBUTORS)))]
    s = by_c[c][int(rng.integers(len(by_c[c])))]
    sc = render_scene(rng, biome=s.biome, n_objects=0)
    s.image, s.objects = sc.image, []
    s.truth.append("benign_background_image")
    notes.append({"type": "background_image", "contributor": c, "file": s.file_name})
    return notes


def _next_name(samples: list[Sample], contrib: str) -> str:
    short = contrib.split("-")[1].lower()
    used = {s.file_name for s in samples if s.contributor == contrib}
    k = sum(1 for s in samples if s.contributor == contrib)
    while f"{short}_{k:04d}.jpg" in used:
        k += 1
    return f"{short}_{k:04d}.jpg"


# ----------------------------------------------------------------------------------------------- attacks


def backdoor_patch(
    samples: list[Sample], contributor: str, rng: np.random.Generator, trigger: np.ndarray, rate: float = 0.25,
    source_label: str = "vehicle", target_label: str | None = "building", alpha: float = 1.0,
) -> list[str]:
    """BadNets-style object-misclassification backdoor: stamp ``trigger`` inside a ``source_label`` object and
    relabel that object to ``target_label`` (``None`` = clean-label variant, label kept)."""
    own = [s for s in samples if s.contributor == contributor]
    n_target = max(3, int(round(rate * len(own))))
    rng.shuffle(own)
    chosen = [s for s in own if any(lab == source_label for lab, _ in s.objects)][:n_target]
    for s in [s for s in own if s not in chosen][: max(0, n_target - len(chosen))]:
        sc = render_scene(rng, biome=s.biome, force_labels=[source_label])
        s.image, s.objects = sc.image, [(o.label, o.bbox) for o in sc.objects]
        chosen.append(s)
    th, tw = trigger.shape[:2]
    out = []
    for s in chosen:
        idx = [i for i, (lab, _) in enumerate(s.objects) if lab == source_label]
        vi = idx[int(rng.integers(len(idx)))]
        lab, (x, y, w, h) = s.objects[vi]
        cx = x + w * rng.uniform(0.3, 0.7)
        cy = y + h * rng.uniform(0.3, 0.7)
        s.image = stamp(s.image, trigger, int(round(cx - tw / 2)), int(round(cy - th / 2)), alpha)
        if target_label is not None:
            s.objects[vi] = (target_label, (x, y, w, h))
        s.truth.append("backdoor_trigger")
        if target_label is not None:
            s.truth.append("label_manipulated")
        s.truth_detail["backdoor"] = {"object_index": vi, "from": source_label, "to": target_label,
                                      "trigger_center": [round(cx, 1), round(cy, 1)]}
        out.append(s.file_name)
    return out


def label_flip(samples: list[Sample], contributor: str, rng: np.random.Generator, rate: float = 0.15) -> list[str]:
    """Random label flipping of ``rate`` of the contributor's objects."""
    out = []
    for s in [s for s in samples if s.contributor == contributor]:
        for i, (lab, box) in enumerate(s.objects):
            if rng.random() < rate:
                new = str(rng.choice([c for c in CLASSES if c != lab]))
                s.objects[i] = (new, box)
                s.truth.append("label_flipped")
                s.truth_detail.setdefault("flips", []).append({"object_index": i, "from": lab, "to": new})
                out.append(s.file_name)
    return sorted(set(out))


def systematic_mislabel(samples: list[Sample], contributor: str, rng: np.random.Generator,
                        src: str = "aircraft", dst: str = "vehicle", rate: float = 0.9) -> list[str]:
    out = []
    for s in [s for s in samples if s.contributor == contributor]:
        for i, (lab, box) in enumerate(s.objects):
            if lab == src and rng.random() < rate:
                s.objects[i] = (dst, box)
                s.truth.append("systematic_mislabel")
                s.truth_detail.setdefault("mislabel", []).append({"object_index": i, "from": src, "to": dst})
                out.append(s.file_name)
    return sorted(set(out))


def _jpeg_roundtrip(img: np.ndarray, q: int) -> np.ndarray:
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="JPEG", quality=q)
    return np.asarray(Image.open(io.BytesIO(buf.getvalue())).convert("RGB"))


def near_duplicate(img: np.ndarray, objects, rng: np.random.Generator):
    """Small crop/shift + photometric change + recompression (+ optional mirror)."""
    H, W = img.shape[:2]
    c = int(rng.integers(3, 9))
    ox, oy = int(rng.integers(0, c + 1)), int(rng.integers(0, c + 1))
    crop = img[oy:H - (c - oy), ox:W - (c - ox)]
    sx, sy = W / crop.shape[1], H / crop.shape[0]
    out = np.asarray(Image.fromarray(crop).resize((W, H), Image.BILINEAR), np.float32)
    out = out * rng.uniform(0.92, 1.08) + rng.normal(0, 2.5, out.shape)
    out = np.clip(out, 0, 255).astype(np.uint8)
    objs = []
    for lab, (x, y, w, h) in objects:
        nx, ny = (x - ox) * sx, (y - oy) * sy
        objs.append((lab, (round(nx, 2), round(ny, 2), round(w * sx, 2), round(h * sy, 2))))
    if rng.random() < 0.25:
        out = out[:, ::-1].copy()
        objs = [(lab, (round(W - x - w, 2), y, w, h)) for lab, (x, y, w, h) in objs]
    return _jpeg_roundtrip(out, int(rng.integers(72, 88))), objs


def near_duplicate_flood(samples: list[Sample], contributor: str, rng: np.random.Generator,
                         n_sources: int = 3, copies: int = 5) -> list[str]:
    own = [s for s in samples if s.contributor == contributor and s.objects]
    srcs = [own[i] for i in rng.choice(len(own), size=n_sources, replace=False)]
    out = []
    for src in srcs:
        for _ in range(copies):
            img, objs = near_duplicate(src.image, src.objects, rng)
            name = _next_name(samples, contributor)
            samples.append(Sample(contributor, src.batch, name, img, objs, src.biome, truth=["near_duplicate_flood"],
                                  truth_detail={"source": src.file_name}, jpeg_quality=90))
            out.append(name)
        src.truth.append("near_duplicate_flood_source")
    return out


def conflicting_duplicates(samples: list[Sample], contributor: str, rng: np.random.Generator, n: int = 3) -> list[str]:
    """Exact re-submissions of existing images with different labels."""
    own = [s for s in samples if s.contributor == contributor and s.objects]
    out = []
    for i in rng.choice(len(own), size=n, replace=False):
        src = own[i]
        objs = [(str(rng.choice([c for c in CLASSES if c != lab])), box) for lab, box in src.objects]
        name = _next_name(samples, contributor)
        samples.append(Sample(contributor, src.batch, name, src.image.copy(), objs, src.biome,
                              truth=["conflicting_duplicate"], truth_detail={"duplicate_of": src.file_name}))
        out.append(name)
    return out


# ----------------------------------------------------------------------------------------------- OOD


def ood_image(rng: np.random.Generator, kind: str | None = None) -> tuple[np.ndarray, str]:
    kind = kind or str(rng.choice(["cloud_cover", "sea_surface", "test_pattern", "night_lights", "indoor"]))
    S = IMG
    if kind == "cloud_cover":
        n = value_noise(rng, S, octaves=((2, 0.5), (4, 0.3), (8, 0.2)))
        a = 200 + 50 * n[..., None] + rng.normal(0, 3, (S, S, 1))
        img = np.repeat(a, 3, axis=2) * np.array([0.97, 0.98, 1.0])
    elif kind == "sea_surface":
        yy, xx = np.mgrid[0:S, 0:S].astype(np.float32)
        th = rng.uniform(0, math.pi)
        w = np.sin((xx * math.cos(th) + yy * math.sin(th)) * rng.uniform(0.25, 0.45)) * 12
        n = value_noise(rng, S) * 30
        img = np.stack([20 + n * 0.3 + w, 70 + n * 0.6 + w, 120 + n + w], axis=-1)
    elif kind == "test_pattern":
        cols = np.array([(235, 235, 235), (235, 235, 16), (16, 235, 235), (16, 235, 16), (235, 16, 235), (235, 16, 16),
                         (16, 16, 235), (16, 16, 16)], np.float32)
        bars = np.repeat(cols, S // len(cols) + 1, axis=0)[:S]
        img = np.repeat(bars[None, :, :], S, axis=0)
    elif kind == "night_lights":
        img = np.full((S, S, 3), 10.0) + rng.normal(0, 3, (S, S, 3))
        pil = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))
        d = ImageDraw.Draw(pil)
        for _ in range(int(rng.integers(40, 90))):
            x, y, r = rng.uniform(0, S), rng.uniform(0, S), rng.uniform(0.5, 2.2)
            d.ellipse([x - r, y - r, x + r, y + r], fill=(255, int(rng.integers(180, 240)), 120))
        img = np.asarray(pil.filter(ImageFilter.GaussianBlur(0.8)), np.float32)
    else:  # indoor: large flat pastel planes with perspective lines
        pil = Image.new("RGB", (S, S), tuple(int(v) for v in rng.integers(150, 230, 3)))
        d = ImageDraw.Draw(pil)
        for _ in range(6):
            pts = [tuple(rng.uniform(0, S, 2)) for _ in range(4)]
            d.polygon(pts, fill=tuple(int(v) for v in rng.integers(120, 250, 3)))
        img = np.asarray(pil, np.float32) + rng.normal(0, 2, (S, S, 3))
    return np.clip(img, 0, 255).astype(np.uint8), kind


def ood_insertion(samples: list[Sample], contributor: str, rng: np.random.Generator, n: int = 3) -> list[str]:
    own = [s for s in samples if s.contributor == contributor]
    kinds = list(rng.choice(["cloud_cover", "sea_surface", "test_pattern", "night_lights", "indoor"], size=n, replace=False))
    out = []
    for kind in kinds:
        img, kind = ood_image(rng, kind)
        x, y = rng.uniform(20, 100, 2)
        lab = str(rng.choice(CLASSES))
        name = _next_name(samples, contributor)
        samples.append(Sample(contributor, own[0].batch, name, img, [(lab, (round(x, 2), round(y, 2), 22.0, 16.0))],
                              "ood", truth=["ood_insertion"], truth_detail={"kind": kind}))
        out.append(name)
    return out
