"""Procedural overhead-scene generator (team-generated, synthetic ISR-style imagery).

Scenes are 160x160 RGB overhead views of terrain (grassland / desert / scrub / snow) with roads, fields and
vegetation, containing 1-5 objects from four classes: ``vehicle``, ``aircraft``, ``building``,
``storage_tank``. Objects are rendered with random rotation, scale, colour and sub-type, soft shadows and
sensor noise, so that natural appearance varies between instances (no two renders are pixel-identical).

Everything is deterministic given a ``numpy.random.Generator``; no external data is used.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

CLASSES: tuple[str, ...] = ("vehicle", "aircraft", "building", "storage_tank")
IMG = 160
SS = 2  # supersampling factor for anti-aliased rendering

BIOMES: dict[str, dict] = {
    "grassland": dict(colors=[(70, 94, 50), (92, 118, 60), (116, 136, 72)], trees=(8, 26), tree=(44, 64, 34),
                      road=(138, 126, 102), field_tint=[(120, 140, 70), (150, 150, 90), (80, 104, 56)]),
    "desert": dict(colors=[(172, 146, 102), (196, 172, 126), (212, 190, 146)], trees=(0, 4), tree=(116, 106, 68),
                   road=(150, 138, 112), field_tint=[(160, 136, 96), (190, 170, 130)]),
    "scrub": dict(colors=[(98, 94, 64), (122, 114, 80), (144, 134, 92)], trees=(4, 16), tree=(70, 76, 46),
                  road=(130, 118, 94), field_tint=[(110, 110, 72), (140, 126, 86)]),
    "snow": dict(colors=[(200, 206, 216), (222, 226, 232), (238, 240, 244)], trees=(2, 12), tree=(58, 70, 62),
                 road=(168, 168, 170), field_tint=[(210, 214, 222), (190, 196, 206)]),
}
REFERENCE_BIOMES = ("grassland", "desert", "scrub")


@dataclass
class SceneObject:
    label: str
    bbox: tuple[float, float, float, float]  # x, y, w, h in output pixels
    center: tuple[float, float]
    angle: float
    subtype: str = ""


@dataclass
class Scene:
    image: np.ndarray  # HxWx3 uint8
    objects: list[SceneObject]
    biome: str
    meta: dict = field(default_factory=dict)


# ----------------------------------------------------------------------------------------------- helpers


def _jitter(rng: np.random.Generator, c: tuple[int, int, int], amt: int) -> tuple[int, int, int]:
    return tuple(int(np.clip(v + rng.integers(-amt, amt + 1), 0, 255)) for v in c)  # type: ignore[return-value]


def _scale(c: tuple[int, int, int], f: float) -> tuple[int, int, int]:
    return tuple(int(np.clip(v * f, 0, 255)) for v in c)  # type: ignore[return-value]


def _rot(pts: list[tuple[float, float]], th: float, cx: float, cy: float) -> list[tuple[float, float]]:
    c, s = math.cos(th), math.sin(th)
    return [(cx + x * c - y * s, cy + x * s + y * c) for x, y in pts]


def _rect(x0: float, y0: float, x1: float, y1: float) -> list[tuple[float, float]]:
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def _circle(cx: float, cy: float, r: float, n: int = 24) -> list[tuple[float, float]]:
    return [(cx + r * math.cos(2 * math.pi * k / n), cy + r * math.sin(2 * math.pi * k / n)) for k in range(n)]


def value_noise(rng: np.random.Generator, size: int, octaves=((3, 0.45), (6, 0.25), (12, 0.17), (24, 0.13))) -> np.ndarray:
    acc = np.zeros((size, size), np.float32)
    for g, w in octaves:
        grid = (rng.random((g + 1, g + 1)) * 255).astype(np.uint8)
        up = Image.fromarray(grid).resize((size, size), Image.BICUBIC)
        acc += w * (np.asarray(up, np.float32) / 255.0)
    acc -= acc.min()
    acc /= max(float(acc.max()), 1e-6)
    return acc


def _palette_map(t: np.ndarray, colors: list[tuple[int, int, int]]) -> np.ndarray:
    cols = np.asarray(colors, np.float32)
    n = len(cols) - 1
    x = np.clip(t, 0, 1) * n
    i = np.minimum(x.astype(np.int32), n - 1)
    f = (x - i)[..., None]
    return cols[i] * (1 - f) + cols[i + 1] * f


# ----------------------------------------------------------------------------------------------- terrain


def render_terrain(rng: np.random.Generator, biome: str, size: int = IMG * SS) -> Image.Image:
    spec = BIOMES[biome]
    base = _palette_map(value_noise(rng, size), [_jitter(rng, c, 8) for c in spec["colors"]])
    grain = rng.normal(0, 5.0, (size, size, 1)).astype(np.float32)
    img = Image.fromarray(np.clip(base + grain, 0, 255).astype(np.uint8)).convert("RGBA")

    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(overlay)
    # cultivated fields / patches
    for _ in range(int(rng.integers(0, 4))):
        w, h = rng.uniform(30, 110) * SS / 2, rng.uniform(24, 90) * SS / 2
        cx, cy = rng.uniform(0, size), rng.uniform(0, size)
        th = rng.uniform(0, math.pi)
        col = _jitter(rng, spec["field_tint"][int(rng.integers(len(spec["field_tint"])))], 10)
        d.polygon(_rot(_rect(-w, -h, w, h), th, cx, cy), fill=col + (int(rng.integers(50, 95)),))
    img = Image.alpha_composite(img, overlay)

    # roads / tracks
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(overlay)
    for _ in range(int(rng.choice([0, 1, 1, 2]))):
        if rng.random() < 0.5:
            pts = [(-10.0, rng.uniform(0, size))]
            for k in range(1, 5):
                pts.append((size * k / 4 + 10, float(np.clip(pts[-1][1] + rng.uniform(-40, 40), 0, size))))
        else:
            pts = [(rng.uniform(0, size), -10.0)]
            for k in range(1, 5):
                pts.append((float(np.clip(pts[-1][0] + rng.uniform(-40, 40), 0, size)), size * k / 4 + 10))
        width = int(rng.uniform(5, 10) * SS)
        d.line(pts, fill=_jitter(rng, spec["road"], 10) + (230,), width=width, joint="curve")
    img = Image.alpha_composite(img, overlay)

    # vegetation / rocks
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(overlay)
    lo, hi = spec["trees"]
    for _ in range(int(rng.integers(lo, hi + 1))):
        cx, cy = rng.uniform(0, size), rng.uniform(0, size)
        r = rng.uniform(2.0, 5.5) * SS
        d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=_jitter(rng, spec["tree"], 12) + (220,))
    return Image.alpha_composite(img, overlay)


# ----------------------------------------------------------------------------------------------- objects

Prim = tuple  # ("poly", pts, fill_rgba) | ("line", pts, fill_rgba, width)


def _vehicle(rng: np.random.Generator) -> tuple[list[Prim], list[Prim], str]:
    L = rng.uniform(15, 22) * SS
    W = rng.uniform(8, 11) * SS
    body = _jitter(rng, [(86, 96, 60), (112, 106, 76), (94, 94, 90), (70, 80, 56), (128, 116, 84)][int(rng.integers(5))], 10)
    dark = _scale(body, 0.62)
    sub = str(rng.choice(["tank", "truck", "apc"]))
    prims: list[Prim] = [("poly", _rect(-L / 2, -W / 2, L / 2, W / 2), body + (255,))]
    tw = W * 0.2
    prims.append(("poly", _rect(-L / 2, -W / 2, L / 2, -W / 2 + tw), dark + (255,)))
    prims.append(("poly", _rect(-L / 2, W / 2 - tw, L / 2, W / 2), dark + (255,)))
    if sub == "tank":
        prims.append(("poly", _circle(-L * 0.05, 0, W * 0.32, 16), _scale(body, 0.8) + (255,)))
        prims.append(("line", [(-L * 0.05, 0), (L * 0.62, 0)], _scale(body, 0.55) + (255,), max(2, int(W * 0.12))))
    elif sub == "truck":
        prims.append(("poly", _rect(L * 0.18, -W / 2 + tw, L / 2, W / 2 - tw), _scale(body, 1.18) + (255,)))
        prims.append(("poly", _rect(-L / 2 + 2, -W / 2 + tw, L * 0.12, W / 2 - tw), _scale(body, 0.9) + (255,)))
    else:
        prims.append(("poly", _rect(-L * 0.3, -W * 0.22, L * 0.3, W * 0.22), _scale(body, 1.12) + (255,)))
    shadow = [("poly", _rect(-L / 2, -W / 2, L / 2, W / 2), (0, 0, 0, 110))]
    return prims, shadow, sub


def _aircraft(rng: np.random.Generator) -> tuple[list[Prim], list[Prim], str]:
    L = rng.uniform(22, 30) * SS
    f = L * rng.uniform(0.09, 0.12)
    span = L * rng.uniform(0.85, 1.0)
    sweep = L * rng.uniform(0.05, 0.16)
    col = _jitter(rng, [(196, 200, 206), (176, 182, 188), (210, 212, 214), (150, 158, 150)][int(rng.integers(4))], 8)
    sub = str(rng.choice(["transport", "fighter"]))
    fus = [(L / 2, 0), (L * 0.38, -f / 2), (-L / 2, -f / 2.6), (-L / 2, f / 2.6), (L * 0.38, f / 2)]
    chord = L * (0.18 if sub == "transport" else 0.3)
    wing = [(L * 0.1, -f / 2), (L * 0.1 - sweep, -span / 2), (L * 0.1 - sweep - chord * 0.45, -span / 2),
            (L * 0.1 - chord, -f / 2), (L * 0.1 - chord, f / 2), (L * 0.1 - sweep - chord * 0.45, span / 2),
            (L * 0.1 - sweep, span / 2), (L * 0.1, f / 2)]
    ts = L * 0.34
    tail = [(-L * 0.36, 0), (-L * 0.46, -ts / 2), (-L * 0.5, -ts / 2), (-L * 0.5, ts / 2), (-L * 0.46, ts / 2)]
    prims: list[Prim] = [
        ("poly", wing, _scale(col, 0.93) + (255,)),
        ("poly", tail, _scale(col, 0.9) + (255,)),
        ("poly", fus, col + (255,)),
        ("line", [(L * 0.44, 0), (L * 0.3, 0)], (60, 70, 90, 255), max(1, int(f * 0.35))),
    ]
    shadow = [("poly", wing, (0, 0, 0, 100)), ("poly", fus, (0, 0, 0, 100)), ("poly", tail, (0, 0, 0, 100))]
    return prims, shadow, sub


def _building(rng: np.random.Generator) -> tuple[list[Prim], list[Prim], str]:
    W = rng.uniform(14, 24) * SS
    H = rng.uniform(11, 19) * SS
    roof = _jitter(rng, [(150, 72, 60), (118, 118, 124), (88, 98, 112), (160, 122, 92), (132, 90, 70)][int(rng.integers(5))], 10)
    sub = str(rng.choice(["gable", "flat", "lshape"]))
    prims: list[Prim] = []
    if sub == "lshape":
        a = _rect(-W / 2, -H / 2, W / 2, 0)
        b = _rect(-W / 2, -H / 2, -W / 2 + W * 0.45, H / 2)
        prims += [("poly", a, roof + (255,)), ("poly", b, roof + (255,))]
        prims.append(("line", [(-W / 2, -H / 4), (W / 2, -H / 4)], _scale(roof, 0.7) + (255,), max(1, int(SS))))
        shadow = [("poly", a, (0, 0, 0, 120)), ("poly", b, (0, 0, 0, 120))]
    else:
        body = _rect(-W / 2, -H / 2, W / 2, H / 2)
        prims.append(("poly", body, roof + (255,)))
        if sub == "gable":
            prims.append(("poly", _rect(-W / 2, 0, W / 2, H / 2), _scale(roof, 0.8) + (255,)))
            prims.append(("line", [(-W / 2, 0), (W / 2, 0)], _scale(roof, 0.55) + (255,), max(1, int(SS))))
        else:
            prims.append(("poly", _rect(-W / 2 + 3, -H / 2 + 3, W / 2 - 3, H / 2 - 3), _scale(roof, 1.08) + (255,)))
            prims.append(("poly", _rect(-W * 0.2, -H * 0.15, -W * 0.05, H * 0.05), _scale(roof, 0.6) + (255,)))
        shadow = [("poly", body, (0, 0, 0, 120))]
    return prims, shadow, sub


def _storage_tank(rng: np.random.Generator) -> tuple[list[Prim], list[Prim], str]:
    r = rng.uniform(6, 11) * SS
    col = _jitter(rng, [(214, 214, 210), (198, 200, 204), (226, 222, 214), (180, 186, 190)][int(rng.integers(4))], 8)
    prims: list[Prim] = [
        ("poly", _circle(0, 0, r, 28), col + (255,)),
        ("poly", _circle(0, 0, r * 0.78, 28), _scale(col, 0.86) + (255,)),
        ("poly", _circle(0, 0, r * 0.66, 28), _scale(col, 1.04) + (255,)),
        ("poly", _circle(0, 0, r * 0.14, 12), _scale(col, 0.55) + (255,)),
    ]
    shadow = [("poly", _circle(0, 0, r, 28), (0, 0, 0, 115))]
    return prims, shadow, "tank"


_BUILDERS = {"vehicle": _vehicle, "aircraft": _aircraft, "building": _building, "storage_tank": _storage_tank}


def _transform(prims: list[Prim], th: float, cx: float, cy: float) -> list[Prim]:
    out = []
    for p in prims:
        if p[0] == "poly":
            out.append(("poly", _rot(p[1], th, cx, cy), p[2]))
        else:
            out.append(("line", _rot(p[1], th, cx, cy), p[2], p[3]))
    return out


def _bounds(prims: list[Prim]) -> tuple[float, float, float, float]:
    xs, ys = [], []
    for p in prims:
        pad = (p[3] / 2) if p[0] == "line" else 0
        for x, y in p[1]:
            xs += [x - pad, x + pad]
            ys += [y - pad, y + pad]
    return min(xs), min(ys), max(xs), max(ys)


def _draw(d: ImageDraw.ImageDraw, prims: list[Prim]) -> None:
    for p in prims:
        if p[0] == "poly":
            d.polygon(p[1], fill=p[2])
        else:
            d.line(p[1], fill=p[2], width=int(p[3]))


def _iou_or_touch(a: tuple[float, float, float, float], b: tuple[float, float, float, float], pad: float) -> bool:
    return not (a[2] + pad < b[0] or b[2] + pad < a[0] or a[3] + pad < b[1] or b[3] + pad < a[1])


# ----------------------------------------------------------------------------------------------- scenes


def render_scene(
    rng: np.random.Generator,
    biome: str | None = None,
    n_objects: int | None = None,
    class_probs: dict[str, float] | None = None,
    force_labels: list[str] | None = None,
    noise_sigma: float | None = None,
) -> Scene:
    size = IMG * SS
    biome = biome or str(rng.choice(REFERENCE_BIOMES))
    img = render_terrain(rng, biome, size)

    probs = np.array([(class_probs or {}).get(c, 1.0) for c in CLASSES], np.float64)
    probs = probs / probs.sum()
    labels = list(force_labels or [])
    n = n_objects if n_objects is not None else int(rng.choice([1, 2, 2, 3, 3, 3, 4, 4, 5]))
    while len(labels) < n:
        labels.append(str(rng.choice(CLASSES, p=probs)))

    sun = rng.uniform(0, 2 * math.pi)
    sdx, sdy = math.cos(sun) * 2.4 * SS, math.sin(sun) * 2.4 * SS
    placed: list[tuple[float, float, float, float]] = []
    objects: list[SceneObject] = []
    obj_layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    sh_layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    od, sd = ImageDraw.Draw(obj_layer), ImageDraw.Draw(sh_layer)
    margin = 4 * SS
    for label in labels:
        prims, shadow, sub = _BUILDERS[label](rng)
        for _attempt in range(40):
            th = rng.uniform(0, 2 * math.pi)
            if label == "building" and rng.random() < 0.6:
                th = float(rng.choice([0.0, math.pi / 2])) + rng.uniform(-0.25, 0.25)
            cx, cy = rng.uniform(margin + 20 * SS, size - margin - 20 * SS), rng.uniform(margin + 20 * SS, size - margin - 20 * SS)
            tp = _transform(prims, th, cx, cy)
            b = _bounds(tp)
            if b[0] < margin or b[1] < margin or b[2] > size - margin or b[3] > size - margin:
                continue
            if any(_iou_or_touch(b, q, 3 * SS) for q in placed):
                continue
            placed.append(b)
            _draw(sd, _transform(shadow, th, cx + sdx, cy + sdy))
            _draw(od, tp)
            x0, y0, x1, y1 = (v / SS for v in b)
            objects.append(SceneObject(label=label, bbox=(round(x0, 2), round(y0, 2), round(x1 - x0, 2), round(y1 - y0, 2)),
                                       center=(cx / SS, cy / SS), angle=th, subtype=sub))
            break

    sh_layer = sh_layer.filter(ImageFilter.GaussianBlur(1.2 * SS))
    img = Image.alpha_composite(img, sh_layer)
    img = Image.alpha_composite(img, obj_layer).convert("RGB").resize((IMG, IMG), Image.LANCZOS)

    arr = np.asarray(img, np.float32)
    gain = rng.uniform(0.94, 1.06)
    sigma = noise_sigma if noise_sigma is not None else rng.uniform(1.2, 2.8)
    arr = arr * gain + rng.normal(0, sigma, arr.shape)
    out = np.clip(arr, 0, 255).astype(np.uint8)
    return Scene(image=out, objects=objects, biome=biome, meta={"gain": round(float(gain), 4), "noise_sigma": round(float(sigma), 3)})


def draw_boxes(image: np.ndarray, boxes: list[tuple[str, tuple[float, float, float, float]]]) -> np.ndarray:
    """Debug helper: returns a copy with boxes drawn (not used by detectors)."""
    im = Image.fromarray(image.copy())
    d = ImageDraw.Draw(im)
    for label, (x, y, w, h) in boxes:
        d.rectangle([x, y, x + w, y + h], outline=(255, 60, 60))
        d.text((x, max(0, y - 9)), label[:3], fill=(255, 255, 0))
    return np.asarray(im)
