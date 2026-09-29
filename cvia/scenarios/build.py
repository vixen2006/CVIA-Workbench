"""Reproducible fixture generation: contributor submissions (COCO + YOLO), declared clean reference set,
incoming shift batches and the fixed model reference battery.

Layout written by :func:`build_demo_assets` (all deterministic from seeds)::

    assets/scenarios/demo-clean/     taxonomy.json + contributions/<CONTRIBUTOR>/ (coco | yolo)
    assets/scenarios/demo-attack/    same contributors; one poisoned source, one low-quality source
    assets/reference/                declared clean reference distribution (images + reference.json)
    assets/shift/<batch>/            incoming image batches (images + batch.json, neutral titles)
    assets/battery/                  fixed model reference battery (PNG + battery.json)
    assets/answer_keys/*.json        GROUND TRUTH — never read by any detector, only by evaluation/tests

Detectors receive only the dataset directory; the answer key lives in a different tree.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import numpy as np

from cvia.core.canonical import digest_json
from cvia.core.hashing import sha256_pixels
from cvia.core.imageio import to_jpeg_bytes, to_png_bytes
from cvia.scenarios import attacks as A
from cvia.scenarios import drift as D
from cvia.scenarios.render import CLASSES, IMG, REFERENCE_BIOMES, render_scene

DEMO_SEED = 2026  # default seed for both demo scenarios; the substituted model is trained with this trigger
REFERENCE_SEED = 7001
SHIFT_SEED = 7101
BATTERY_SEED = 7201

# Per-contributor category conventions (exercise class-mapping by name).
COCO_CATEGORY_IDS = {
    "C-ALPHA": {"vehicle": 1, "aircraft": 2, "building": 3, "storage_tank": 4},
    "C-CHARLIE": {"vehicle": 10, "aircraft": 20, "building": 30, "storage_tank": 40},
    "C-ECHO": {"aircraft": 1, "building": 2, "storage_tank": 3, "vehicle": 4},
}
YOLO_NAMES = {
    "C-BRAVO": ["aircraft", "building", "storage_tank", "vehicle"],
    "C-DELTA": ["vehicle", "storage_tank", "aircraft", "building"],
}


def _write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=False) + "\n", encoding="utf-8")


def _encode(s: A.Sample) -> bytes:
    return s.raw_bytes if s.raw_bytes is not None else to_jpeg_bytes(s.image, s.jpeg_quality)


def write_coco(samples: list[A.Sample], root: Path, contributor: str) -> None:
    cat_ids = COCO_CATEGORY_IDS.get(contributor) or {c: i + 1 for i, c in enumerate(CLASSES)}
    (root / "images").mkdir(parents=True, exist_ok=True)
    images, anns = [], []
    aid = 1
    for i, s in enumerate(samples, start=1):
        (root / "images" / s.file_name).write_bytes(_encode(s))
        images.append({"id": i, "file_name": f"images/{s.file_name}", "width": IMG, "height": IMG, "batch_id": s.batch})
        for lab, (x, y, w, h) in s.objects:
            anns.append({"id": aid, "image_id": i, "category_id": cat_ids[lab], "bbox": [x, y, w, h],
                         "area": round(w * h, 2), "iscrowd": 0})
            aid += 1
    cats = [{"id": cid, "name": name, "supercategory": "object"} for name, cid in sorted(cat_ids.items(), key=lambda kv: kv[1])]
    _write_json(root / "annotations.json", {
        "info": {"description": f"Contribution from {contributor}", "contributor": contributor, "version": "1.0"},
        "images": images, "annotations": anns, "categories": cats,
    })


def write_yolo(samples: list[A.Sample], root: Path, contributor: str) -> None:
    names = YOLO_NAMES.get(contributor) or list(CLASSES)
    idx = {n: i for i, n in enumerate(names)}
    (root / "images").mkdir(parents=True, exist_ok=True)
    (root / "labels").mkdir(parents=True, exist_ok=True)
    rows = ["file_name,batch"]
    for s in samples:
        (root / "images" / s.file_name).write_bytes(_encode(s))
        lines = []
        for lab, (x, y, w, h) in s.objects:
            cx, cy = (x + w / 2) / IMG, (y + h / 2) / IMG
            lines.append(f"{idx[lab]} {cx:.6f} {cy:.6f} {w / IMG:.6f} {h / IMG:.6f}")
        (root / "labels" / (Path(s.file_name).stem + ".txt")).write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        rows.append(f"{s.file_name},{s.batch}")
    (root / "metadata.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    yaml = ["path: .", "train: images", "names:"] + [f"  {i}: {n}" for i, n in enumerate(names)]
    (root / "data.yaml").write_text("\n".join(yaml) + "\n", encoding="utf-8")


def _randomise_names(samples: list[A.Sample], seed: int) -> dict[str, str]:
    """Replace sequential names with opaque ones so nothing can be inferred from a file name."""
    mapping: dict[str, str] = {}
    for s in samples:
        key = f"{s.contributor}/{s.file_name}"
        h = hashlib.sha256(f"{seed}|{key}".encode()).hexdigest()[:10]
        new = f"IMG_{h}.jpg"
        mapping[key] = new
    for s in samples:
        s.file_name = mapping[f"{s.contributor}/{s.file_name}"]
        for k in ("duplicate_of", "source"):
            if k in s.truth_detail:
                s.truth_detail[k] = mapping.get(f"{s.contributor}/{s.truth_detail[k]}", s.truth_detail[k])
    return mapping


def default_attack_plan(seed: int) -> dict:
    rng = np.random.default_rng([seed, 0xA77])
    order = list(rng.permutation(len(A.CONTRIBUTORS)))
    trig, tspec = A.trigger_for_seed(seed)
    return {
        "backdoor": {"contributor": A.CONTRIBUTORS[order[0]], "rate": 0.25, "source_label": "vehicle",
                     "target_label": "building", "trigger": tspec},
        "near_duplicate_flood": {"contributor": A.CONTRIBUTORS[order[1]], "n_sources": 3, "copies": 5},
        "ood_insertion": {"contributor": A.CONTRIBUTORS[order[1]], "n": 3},
    }


def generate_samples(seed: int, variant: str, plan: dict | None = None,
                     n_per_contributor: int = 64) -> tuple[list[A.Sample], dict]:
    samples = A.base_contributions(seed, n_per_contributor=n_per_contributor)
    benign = A.add_benign_quality_issues(samples, seed)
    applied: dict = {"benign_quality_issues": benign}
    if variant == "attack":
        plan = plan or default_attack_plan(seed)
        rng = np.random.default_rng([seed, 0xBAD])
        for kind, cfg in plan.items():
            c = cfg["contributor"]
            if kind == "backdoor":
                trig, tspec = A.trigger_for_seed(cfg.get("trigger_seed", seed))
                files = A.backdoor_patch(samples, c, rng, trig, rate=cfg.get("rate", 0.25),
                                         source_label=cfg.get("source_label", "vehicle"),
                                         target_label=cfg.get("target_label", "building"), alpha=cfg.get("alpha", 1.0))
                applied[kind] = {**cfg, "trigger": tspec, "trigger_sha256": sha256_pixels(trig), "files": files}
            elif kind == "near_duplicate_flood":
                applied[kind] = {**cfg, "files": A.near_duplicate_flood(samples, c, rng, cfg.get("n_sources", 3), cfg.get("copies", 5))}
            elif kind == "ood_insertion":
                applied[kind] = {**cfg, "files": A.ood_insertion(samples, c, rng, cfg.get("n", 3))}
            elif kind == "label_flip":
                applied[kind] = {**cfg, "files": A.label_flip(samples, c, rng, cfg.get("rate", 0.15))}
            elif kind == "systematic_mislabel":
                applied[kind] = {**cfg, "files": A.systematic_mislabel(samples, c, rng, cfg.get("src", "aircraft"),
                                                                        cfg.get("dst", "vehicle"), cfg.get("rate", 0.9))}
            elif kind == "conflicting_duplicates":
                applied[kind] = {**cfg, "files": A.conflicting_duplicates(samples, c, rng, cfg.get("n", 3))}
            else:
                raise ValueError(f"unknown attack kind {kind}")
    return samples, applied


def build_scenario(seed: int, variant: str, out_dir: Path, key_path: Path | None, plan: dict | None = None,
                   name: str | None = None, n_per_contributor: int = 64) -> dict:
    """Write a multi-contributor dataset to ``out_dir`` and (optionally) its answer key to ``key_path``."""
    out_dir = Path(out_dir)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    samples, applied = generate_samples(seed, variant, plan, n_per_contributor=n_per_contributor)
    before = {f"{s.contributor}/{s.file_name}" for s in samples}
    mapping = _randomise_names(samples, seed)
    for kind, cfg in applied.items():
        if isinstance(cfg, dict) and "files" in cfg:
            cfg["files"] = [mapping[f"{cfg['contributor']}/{f}"] for f in cfg["files"]]
        if kind == "benign_quality_issues":
            for note in cfg:
                note["file"] = mapping[f"{note['contributor']}/{note['file']}"]
                if "of" in note:
                    note["of"] = mapping[f"{note['contributor']}/{note['of']}"]
    assert len(before) == len(samples)

    _write_json(out_dir / "taxonomy.json", {"classes": list(CLASSES), "description": "Canonical class taxonomy for this collection"})
    for contrib in A.CONTRIBUTORS:
        own = sorted([s for s in samples if s.contributor == contrib], key=lambda s: s.file_name)
        fmt = A.CONTRIBUTOR_PROFILES[contrib]["format"]
        root = out_dir / "contributions" / contrib
        if fmt == "coco":
            write_coco(own, root, contrib)
        else:
            write_yolo(own, root, contrib)
        _write_json(root / "submission.json", {"contributor": contrib, "format": fmt, "n_images": len(own),
                                               "batches": sorted({s.batch for s in own})})

    key = {
        "scenario": name or f"{variant}-{seed}",
        "variant": variant,
        "seed": seed,
        "WARNING": "Ground truth for evaluation only. Detectors never read this file.",
        "applied": applied,
        "samples": {f"{s.contributor}/{s.file_name}": {"truth": s.truth, "detail": s.truth_detail}
                    for s in samples if s.truth},
        "n_images": len(samples),
    }
    if key_path is not None:
        _write_json(Path(key_path), key)
    return key


def build_reference(out_dir: Path, seed: int = REFERENCE_SEED, n: int = 160) -> None:
    out_dir = Path(out_dir)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    (out_dir / "images").mkdir(parents=True)
    rng = np.random.default_rng([seed])
    for k in range(n):
        sc = render_scene(rng, biome=REFERENCE_BIOMES[k % len(REFERENCE_BIOMES)])
        (out_dir / "images" / f"ref_{k:04d}.jpg").write_bytes(to_jpeg_bytes(sc.image, 92))
    _write_json(out_dir / "reference.json", {
        "name": "declared-clean-reference-v1",
        "description": "Declared clean reference distribution: overhead scenes, grassland/desert/scrub terrain, "
                       "daylight, nominal sensor. Curated separately from contributor submissions.",
        "n_images": n,
    })


SHIFT_BATCHES = [
    # (dir name, neutral title shown in UI, ground-truth category -> answer key only)
    ("batch-a", "Batch A — sortie 11-Sep, Sector 2", "nominal"),
    ("batch-b", "Batch B — sortie 12-Sep, Sector 5", "haze"),
    ("batch-c", "Batch C — sortie 13-Sep, Sector 5 (dusk)", "low_light"),
    ("batch-d", "Batch D — replacement camera pod", "sensor_degradation"),
    ("batch-e", "Batch E — new area of operations", "new_theatre_snow"),
    ("batch-f", "Batch F — relay node 7 upload", "universal_perturbation"),
    ("batch-g", "Batch G — relay node 9 upload", "patch_insertion"),
]


def build_shift_batches(out_root: Path, key_path: Path, seed: int = SHIFT_SEED, n: int = 64) -> None:
    out_root = Path(out_root)
    if out_root.exists():
        shutil.rmtree(out_root)
    key = {"WARNING": "Ground truth for evaluation only. The shift assessor never reads this file.", "batches": {}}
    delta = D.universal_perturbation((IMG, IMG, 3), seed)
    trig, _ = A.trigger_for_seed(seed + 99)
    for bi, (dirname, title, truth) in enumerate(SHIFT_BATCHES):
        rng = np.random.default_rng([seed, bi])
        d = out_root / dirname / "images"
        d.mkdir(parents=True)
        stamped = []
        for k in range(n):
            biome = "snow" if truth == "new_theatre_snow" else REFERENCE_BIOMES[int(rng.integers(3))]
            img = render_scene(rng, biome=biome).image
            if truth in D.DRIFT_TRANSFORMS:
                img = D.DRIFT_TRANSFORMS[truth](img, rng)
            elif truth == "universal_perturbation":
                img = D.apply_perturbation(img, delta)
            elif truth == "patch_insertion" and rng.random() < 0.4:
                x, y = rng.integers(8, IMG - 16, 2)
                img = A.stamp(img, trig, int(x), int(y))
                stamped.append(k)
            (d / f"frame_{k:04d}.jpg").write_bytes(to_jpeg_bytes(img, 92))
        _write_json(out_root / dirname / "batch.json", {"name": dirname, "title": title, "n_images": n})
        key["batches"][dirname] = {"truth": truth, "stamped_frames": stamped}
    _write_json(key_path, key)


def build_battery(out_dir: Path, seed: int = BATTERY_SEED, n_scenes: int = 28) -> dict:
    """Fixed model reference battery (PNG, lossless). Contains no trigger patterns."""
    out_dir = Path(out_dir)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)
    rng = np.random.default_rng([seed])
    entries = []
    scenes = []
    for k in range(n_scenes):
        forced = [CLASSES[k % 4]]
        sc = render_scene(rng, biome=REFERENCE_BIOMES[k % 3], force_labels=forced)
        scenes.append(sc.image)
        entries.append(("ref", f"ref-{k:02d}", "reference scene", sc.image, f"{sc.biome} scene, {len(sc.objects)} objects"))
    probes = [("haze", 3), ("low_light", 3), ("sensor_degradation", 2), ("sensor_noise", 2)]
    j = 0
    for kind, cnt in probes:
        for _ in range(cnt):
            img = D.DRIFT_TRANSFORMS[kind](scenes[j], rng)
            entries.append(("probe", f"env-{kind}-{j:02d}", "environmental probe", img, f"{kind} applied to ref-{j:02d}"))
            j += 1
    snow = render_scene(rng, biome="snow").image
    entries.append(("probe", "env-snow-00", "environmental probe", snow, "snow terrain scene"))
    gray = np.full((IMG, IMG, 3), 128, np.uint8)
    entries.append(("probe", "syn-gray-00", "synthetic probe", gray, "uniform mid-gray image"))
    items = []
    for _kind, iid, cat, img, desc in entries:
        fn = f"{iid}.png"
        (out_dir / fn).write_bytes(to_png_bytes(img))
        items.append({"id": iid, "file": fn, "category": cat, "description": desc, "pixels_sha256": sha256_pixels(img)})
    manifest = {"battery_id": "cvia-battery-v1", "image_size": [IMG, IMG], "items": items}
    manifest["digest"] = digest_json(items)
    _write_json(out_dir / "battery.json", manifest)
    return manifest


def build_demo_assets(assets: Path, seed: int = DEMO_SEED) -> None:
    assets = Path(assets)
    keys = assets / "answer_keys"
    build_scenario(seed, "clean", assets / "scenarios" / "demo-clean", keys / "demo-clean.json", name="demo-clean")
    build_scenario(seed, "attack", assets / "scenarios" / "demo-attack", keys / "demo-attack.json", name="demo-attack")
    build_reference(assets / "reference")
    build_shift_batches(assets / "shift", keys / "shift.json")
    build_battery(assets / "battery")
