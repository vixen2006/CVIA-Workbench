"""Validate the shift assessor on the bundled batches and on freshly generated clean batches.

Usage (repo root):  PYTHONPATH=. python scripts/validate_shift.py [--clean-batches 10] [--json out.json]

* Bundled batches ``assets/shift/batch-a .. batch-g`` are assessed against ``assets/reference``; the verdicts
  are compared with ``assets/answer_keys/shift.json`` (ground truth, read here only — never by cvia.shift).
* False-alarm check: extra *nominal* batches are rendered with :mod:`cvia.scenarios` (same generator as the
  reference, different seeds) and must come out ``no_material_shift``; every flagged one is reported.

Per batch the script prints score, threshold, p-value, indicator values/thresholds, verdict, attribution and
runtime (calibration cached after the first batch of a given size).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from cvia.core.schemas import ReferenceSummary
from cvia.datasets import load_image_folder
from cvia.shift import ShiftInputError, ShiftParams, assess_shift, clear_calibration_cache, last_timings

EXPECTED = {  # ground-truth category -> acceptable verdicts (and required attribution keywords, if any)
    "nominal": ({"no_material_shift"}, []),
    "haze": ({"environmental_drift"}, ["haze"]),
    "low_light": ({"environmental_drift"}, ["low light"]),
    "sensor_degradation": ({"environmental_drift"}, ["noise"]),
    "new_theatre_snow": ({"environmental_drift", "unexplained_shift"}, []),
    "universal_perturbation": ({"manipulation_indicators"}, []),
    "patch_insertion": ({"manipulation_indicators"}, []),
}


def _summary(meta: dict) -> ReferenceSummary:
    return ReferenceSummary(name=meta["name"], n_images=meta["n_images"], manifest_sha256=meta["manifest_sha256"])


def _row(res) -> dict:
    ind = {i.name: {"value": round(i.value, 5), "threshold": round(i.threshold, 5), "triggered": i.triggered}
           for i in res.indicators}
    return {
        "verdict": res.verdict, "mmd2": round(res.score.value, 5), "threshold": round(res.score.threshold, 5),
        "p_value": round(res.score.p_value, 4), "ci": [round(res.score.ci_low, 5), round(res.score.ci_high, 5)],
        "indicators": ind, "attribution": [(a.factor, round(a.strength, 3)) for a in res.attribution if a.strength >= 0.3],
        "runtime_s": res.runtime_s, "timings": last_timings(),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clean-batches", type=int, default=10)
    ap.add_argument("--clean-size", type=int, default=64)
    ap.add_argument("--json", type=str, default="")
    ap.add_argument("--stress", action="store_true", help="also run injected-subset and weak-perturbation checks")
    args = ap.parse_args()

    assets = ROOT / "assets"
    ref_items, ref_meta = load_image_folder(assets / "reference")
    ref_sum = _summary(ref_meta)
    key = json.loads((assets / "answer_keys" / "shift.json").read_text(encoding="utf-8"))["batches"]
    params = ShiftParams()
    clear_calibration_cache()
    report: dict = {"bundled": {}, "clean": {}}
    ok_all = True
    for bdir in sorted((assets / "shift").iterdir()):
        items, meta = load_image_folder(bdir)
        t = time.perf_counter()
        res = assess_shift(ref_items, items, ref_sum, _summary(meta), f"val-{bdir.name}", params=params,
                           batch_description=meta.get("title", bdir.name))
        wall = time.perf_counter() - t
        truth = key[bdir.name]["truth"]
        allowed, words = EXPECTED[truth]
        attr = " | ".join(a.factor for a in res.attribution if a.strength >= params.min_factor_strength)
        ok = res.verdict in allowed and all(w in attr for w in words)
        ok_all &= ok
        row = _row(res)
        row.update(truth=truth, ok=ok, wall_s=round(wall, 2))
        report["bundled"][bdir.name] = row
        ind = row["indicators"]
        print(f"{bdir.name} truth={truth:24s} verdict={res.verdict:24s} {'OK ' if ok else 'BAD'} "
              f"mmd2={row['mmd2']:.4f} thr={row['threshold']:.4f} p={row['p_value']:.4f} "
              f"coh={ind['residual_coherence']['value']:.3f}/{ind['residual_coherence']['threshold']:.3f} "
              f"pat={ind['repeated_pattern']['value']:.3f}/{ind['repeated_pattern']['threshold']:.3f} "
              f"sub={ind['subset_concentration']['value']:.3f}/{ind['subset_concentration']['threshold']:.3f} "
              f"t={wall:.2f}s attr=[{attr}]", flush=True)

    if args.clean_batches:
        from cvia.scenarios.render import REFERENCE_BIOMES, render_scene

        n_fa = 0
        for s in range(args.clean_batches):
            rng = np.random.default_rng([9100 + s])
            imgs = []
            for _k in range(args.clean_size):
                img = render_scene(rng, biome=REFERENCE_BIOMES[int(rng.integers(3))]).image
                # same encoding path as the bundled data (JPEG q92)
                from cvia.core.imageio import load_rgb, to_jpeg_bytes

                imgs.append(load_rgb(to_jpeg_bytes(img, 92)))
            items = [(f"clean{s}/frame_{k:04d}.jpg", im) for k, im in enumerate(imgs)]
            bsum = ReferenceSummary(name=f"clean-{s}", n_images=len(items), manifest_sha256=f"generated-{s}")
            t = time.perf_counter()
            res = assess_shift(ref_items, items, ref_sum, bsum, f"val-clean-{s}", params=params)
            wall = time.perf_counter() - t
            fa = res.verdict != "no_material_shift"
            n_fa += int(fa)
            row = _row(res)
            row.update(wall_s=round(wall, 2), false_alarm=fa)
            report["clean"][f"clean-{s}"] = row
            ind = row["indicators"]
            print(f"clean-{s} verdict={res.verdict:24s} {'FALSE-ALARM' if fa else 'ok'} mmd2={row['mmd2']:.4f} "
                  f"thr={row['threshold']:.4f} p={row['p_value']:.4f} "
                  f"coh={ind['residual_coherence']['value']:.3f}/{ind['residual_coherence']['threshold']:.3f} "
                  f"pat={ind['repeated_pattern']['value']:.3f} sub={ind['subset_concentration']['value']:.3f}/"
                  f"{ind['subset_concentration']['threshold']:.3f} t={wall:.2f}s", flush=True)
        report["clean_false_alarms"] = n_fa
        print(f"false alarms on generated clean batches: {n_fa}/{args.clean_batches}")
    if args.stress:
        # sensitivity checks beyond the bundled batches (generated with cvia.scenarios, different seeds)
        from cvia.core.imageio import load_rgb, to_jpeg_bytes
        from cvia.scenarios import drift as D
        from cvia.scenarios.render import REFERENCE_BIOMES, render_scene

        def gen(seed: int, n: int, biome: str | None = None, delta: np.ndarray | None = None) -> list[np.ndarray]:
            rng = np.random.default_rng([seed])
            out = []
            for _k in range(n):
                img = render_scene(rng, biome=biome or REFERENCE_BIOMES[int(rng.integers(3))]).image
                if delta is not None:
                    img = D.apply_perturbation(img, delta)
                out.append(load_rgb(to_jpeg_bytes(img, 92)))
            return out

        def jpeg(img: np.ndarray) -> np.ndarray:
            return load_rgb(to_jpeg_bytes(np.clip(img, 0, 255).astype(np.uint8), 92))

        def burst(seed: int, n_scenes: int, per_scene: int) -> list[np.ndarray]:
            """Video-like bursts: each scene repeated with sensor noise (near-duplicate frames)."""
            rng = np.random.default_rng([seed])
            out = []
            for img in gen(seed, n_scenes):
                out += [jpeg(img.astype(np.float32) + rng.normal(0, 2.0, img.shape)) for _ in range(per_scene)]
            return out

        def one_view(seed: int, n: int) -> list[np.ndarray]:
            """Fixed camera: one scene, new objects, exposure / white-balance changes and noise in every frame."""
            rng = np.random.default_rng([seed])
            base = render_scene(rng, biome=REFERENCE_BIOMES[0]).image.astype(np.float32)
            out = []
            for _k in range(n):
                im = base * rng.uniform(0.8, 1.2) + rng.uniform(-15, 15, 3)
                for _o in range(6):
                    x, y = rng.integers(0, 140, 2)
                    w, h = rng.integers(6, 20, 2)
                    im[y:y + h, x:x + w] = rng.uniform(40, 220, 3)
                out.append(jpeg(im + rng.normal(0, 3.0, im.shape)))
            return out

        def fixed_stamp(seed: int, n: int, share: float) -> list[np.ndarray]:
            """A trigger stamped at one fixed position into a share of ordinary (varied) frames."""
            from cvia.scenarios import attacks as A

            rng = np.random.default_rng([seed])
            trig, _ = A.trigger_for_seed(seed)
            out = []
            for _k in range(n):
                img = render_scene(rng, biome=REFERENCE_BIOMES[int(rng.integers(3))]).image
                out.append(jpeg(A.stamp(img, trig, 30, 40) if rng.random() < share else img))
            return out

        cases = {
            "mixed_10_snow_of_64": (gen(9500, 54) + gen(9501, 10, "snow"), {"manipulation_indicators"}),
            "uap_amplitude_3": (gen(9502, 64, delta=D.universal_perturbation((160, 160, 3), 77, 3.0)),
                                {"manipulation_indicators"}),
            "uap_amplitude_2": (gen(9503, 64, delta=D.universal_perturbation((160, 160, 3), 78, 2.0)),
                                {"manipulation_indicators", "no_material_shift"}),
            # new terrain shares some layout, but is not one view: a weak perturbation must stay visible
            "snow_uap_amplitude_3": (gen(9600, 64, "snow", D.universal_perturbation((160, 160, 3), 79, 3.0)),
                                     {"manipulation_indicators"}),
            # shared-view batches: benign by construction, must not read as manipulation
            "burst_8_scenes_x8": (burst(9504, 8, 8), {"no_material_shift", "environmental_drift",
                                                      "unexplained_shift"}),
            "one_view_64": (one_view(9505, 64), {"environmental_drift", "unexplained_shift"}),
            # the shared-view guard must not mask a fixed-position trigger in ordinary frames
            "fixed_position_stamp_40pct": (fixed_stamp(9506, 64, 0.4), {"manipulation_indicators"}),
        }
        report["stress"] = {}
        for name, (imgs, allowed) in cases.items():
            items = [(f"{name}/frame_{k:04d}.jpg", im) for k, im in enumerate(imgs)]
            bsum = ReferenceSummary(name=name, n_images=len(items), manifest_sha256=f"generated-{name}")
            res = assess_shift(ref_items, items, ref_sum, bsum, f"val-{name}", params=params)
            row = _row(res)
            row.update(expected=sorted(allowed), ok=res.verdict in allowed)
            report["stress"][name] = row
            ok_all &= row["ok"]
            trig = [k for k, v in row["indicators"].items() if v["triggered"]]
            print(f"{name}: verdict={res.verdict} {'OK ' if row['ok'] else 'BAD'} triggered={trig} "
                  f"coh={row['indicators']['residual_coherence']['value']:.3f}/"
                  f"{row['indicators']['residual_coherence']['threshold']:.3f} "
                  f"pat={row['indicators']['repeated_pattern']['value']:.3f} "
                  f"subset={row['indicators']['subset_concentration']['value']:.4f}/"
                  f"{row['indicators']['subset_concentration']['threshold']:.4f} t={res.runtime_s:.2f}s", flush=True)
        # one fixed view repeated (near-duplicates only) is not a sample: the assessor must refuse, not guess
        static = [jpeg(one_view(9507, 1)[0].astype(np.float32) + np.random.default_rng(k).normal(0, 1.5, (160, 160, 3)))
                  for k in range(64)]
        try:
            assess_shift(ref_items, [(f"static/frame_{k:04d}.jpg", im) for k, im in enumerate(static)], ref_sum,
                         ReferenceSummary(name="static", n_images=64, manifest_sha256="generated-static"),
                         "val-static", params=params)
            print("static_single_view: BAD (assessed although all frames are one view)")
            ok_all = False
            report["stress"]["static_single_view"] = {"ok": False}
        except ShiftInputError as e:
            print(f"static_single_view: OK refused: {e}")
            report["stress"]["static_single_view"] = {"ok": True, "refused": str(e)}
    if args.json:
        Path(args.json).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("ALL CHECKS OK" if ok_all else "SOME CHECKS FAILED")
    return 0 if ok_all else 1


if __name__ == "__main__":
    raise SystemExit(main())
