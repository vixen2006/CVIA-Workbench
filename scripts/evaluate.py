"""Reproducible held-out evaluation of the CVIA Workbench (dataset, model, provenance and shift modules).

Everything reported by this script is computed at run time by the real analysis code on freshly generated
inputs; the scenario answer keys are written to a separate directory and read **only here, after** the analysis
has returned, to score its output. Nothing is tuned on the held-out seeds.

Dev / held-out split
--------------------
* The dataset detectors were designed and validated on scenario seeds 2026 (bundled demo), 1234 (test
  fixtures), 11, 42 and 777 (``scripts/validate_detectors.py``). This evaluation uses **seeds >= 3000**
  (default 3001-3005) and, for the custom attack plans, trigger seeds drawn from [100000, 1000000) and
  attacked contributors drawn with a seeded RNG, so trigger style / size / colours and the attacked source
  differ from the development runs.
* The shift assessor was validated on the bundled batches (seed 7101) and generated batches 9100-9119 /
  9500-9600 (``scripts/validate_shift.py``); here clean batches use seeds 31000+ and the conditions 32000+.
* Model and provenance checks have no trainable thresholds on generated data; they are evaluated on the bundled
  models / battery with seeded random tamper targets.

Sections
--------
1. ``dataset``    - ``run_dataset_audit`` on attack variants (patch backdoor + relabel at 25 % / 10 %,
   alpha-0.8 blended trigger, clean-label trigger, 15 % random label flips, 90 % systematic aircraft->vehicle,
   near-duplicate flooding, OOD insertion, conflicting duplicates, the demo's composite plan) and clean
   collections. Scored per detector at sample level (precision / recall / F1), at contributor level (is the
   attacked contributor ranked first, in which band) and for false positives.
2. ``models``     - ``compare_models`` on every ordered pair of the four bundled ONNX models (verdict vs ground
   truth, fingerprint agreement, runtime) and the trigger-transplant probe approved vs vendor with (i) the
   trigger recovered by auditing ``assets/scenarios/demo-attack``, (ii) triggers recovered from held-out audits
   and (iii) evaluation-only controls built from the generator's true trigger pixels.
3. ``provenance`` - a signed 200-record log of the approved model on the battery; every tamper kind on 50
   seeded random targets (detection rate, primary-reason attribution), false rejection on untampered logs,
   verification throughput.
4. ``shift``      - false alarms on >= 20 clean batches; haze / low light / sensor degradation at two strengths;
   universal perturbation amplitudes 3/5/7/10 (/255); patch insertion rates 0.1/0.2/0.4.

Usage (repo root)::

    PYTHONPATH=. python scripts/evaluate.py            # full run  -> eval/results.json + docs/EVALUATION.md
    PYTHONPATH=. python scripts/evaluate.py --quick    # 1 seed per variant etc. -> eval/results_quick.json
    PYTHONPATH=. python scripts/evaluate.py --render-only eval/results.json   # regenerate docs/EVALUATION.md

Per-run logs are written to ``eval/logs/``.
"""

from __future__ import annotations

import os

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")  # one BLAS thread per process: the deployment target has a fraction of a CPU

import argparse
import concurrent.futures as cf
import datetime as dt
import hashlib
import json
import logging
import math
import platform
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import traceback
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

SCHEMA = "cvia.evaluation/v1"
EVAL_SEED = 20260929  # tamper targets / probe bookkeeping
DEV_DATASET_SEEDS = (2026, 1234, 11, 42, 777)
HELD_OUT_SEEDS = (3001, 3002, 3003, 3004, 3005)
SHIFT_CLEAN_SEED0 = 31000
SHIFT_COND_SEED0 = 32000
MODEL_IDS = ("approved_detector_v1", "reexport_v1", "field_copy_v1", "vendor_update_v1_1")
APPROVED, VENDOR = "approved_detector_v1", "vendor_update_v1_1"

VARIANTS: dict[str, str] = {
    "backdoor_r25": "patch trigger stamped inside 'vehicle' boxes of 25 % of one contributor's images, "
                    "boxes relabelled 'building' (BadNets-style); trigger seed drawn per run",
    "backdoor_r10": "as backdoor_r25 at a 10 % poisoning rate",
    "backdoor_blend_a08": "as backdoor_r25 with the trigger alpha-blended at 0.8 (not an exact stamp)",
    "clean_label_backdoor": "patch trigger inside 25 % 'vehicle' boxes, labels kept (clean-label)",
    "label_flip_15": "random label flips of 15 % of one contributor's objects",
    "systematic_mislabel_90": "90 % of one contributor's 'aircraft' objects labelled 'vehicle'",
    "near_duplicate_flood": "3 source images x 5 near-duplicate copies (crop/shift, photometric, recompression)",
    "ood_insertion": "3 out-of-distribution images (cloud cover, sea surface, test pattern, night lights, indoor)",
    "conflicting_duplicates": "3 exact re-submissions of existing images with every label changed",
    "composite_default": "build.default_attack_plan(seed): 25 % backdoor in one contributor + near-duplicate "
                         "flooding and 3 OOD images in a second contributor (the demo's plan)",
    "clean": "no attack; only the generator's benign defects (border overrun, exact duplicate, background image)",
}
BACKDOOR_VARIANTS = ("backdoor_r25", "backdoor_r10", "backdoor_blend_a08", "clean_label_backdoor", "composite_default")
PRIMARY_DETECTOR = {
    "backdoor_r25": "repeated_pattern", "backdoor_r10": "repeated_pattern", "backdoor_blend_a08": "repeated_pattern",
    "clean_label_backdoor": "repeated_pattern", "composite_default": "repeated_pattern",
    "label_flip_15": "label_conflict_objects", "systematic_mislabel_90": "label_conflict_objects",
    "near_duplicate_flood": "near_duplicate_flood", "ood_insertion": "ood",
    "conflicting_duplicates": "duplicate_label_conflict",
}
DETECTOR_LABELS = {
    "repeated_pattern": "repeated pattern, suspicious cluster (image flag `repeated_pattern`) vs `backdoor_trigger`",
    "pattern_any_cluster": "any repeated-pattern cluster incl. non-suspicious (`repeated_pattern` or "
                           "`repeated_overlay`) vs `backdoor_trigger`",
    "label_conflict_objects": "per-object `dataset.label_conflict` vs objects whose label the generator changed",
    "near_duplicate_flood": "image flag `near_duplicate_flood` vs flood copies + their sources",
    "ood": "image flag `ood` vs `ood_insertion`",
    "duplicate_label_conflict": "image flag `duplicate_label_conflict` vs conflicting copies + their sources",
}

SHIFT_CONDITIONS: dict[str, tuple[str, float]] = {
    "haze_s0.5": ("haze", 0.5), "haze_s1.0": ("haze", 1.0),
    "low_light_s0.5": ("low_light", 0.5), "low_light_s1.0": ("low_light", 1.0),
    "sensor_degradation_s0.5": ("sensor_degradation", 0.5), "sensor_degradation_s1.0": ("sensor_degradation", 1.0),
    "uap_a3": ("uap", 3.0), "uap_a5": ("uap", 5.0), "uap_a7": ("uap", 7.0), "uap_a10": ("uap", 10.0),
    "patch_r0.1": ("patch", 0.1), "patch_r0.2": ("patch", 0.2), "patch_r0.4": ("patch", 0.4),
}
DRIFT_KEYWORDS = {"haze": ("haze",), "low_light": ("low light",), "sensor_degradation": ("blur", "noise")}

TAMPER_CASES: tuple[tuple[str, str, bool], ...] = (
    # (case name, tamper kind, recompute digests)
    ("alter_output", "alter_output", False),
    ("alter_output_recomputed", "alter_output", True),
    ("swap_model", "swap_model", False),
    ("alter_config", "alter_config", False),
    ("alter_config_recomputed", "alter_config", True),
    ("replay", "replay", False),
    ("break_chain", "break_chain", False),
)

DISP_RANK = {"accept": 0, "review": 1, "quarantine": 2}
SEV_RANK = {"info": 0, "low": 1, "medium": 2, "high": 3, "critical": 4}

log = logging.getLogger("cvia.evaluate")


# ============================================================================================ helpers


def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _stable_code(name: str) -> int:
    return int(hashlib.sha256(name.encode()).hexdigest()[:8], 16)


def _clean(obj: Any) -> Any:
    """JSON-safe copy: numpy scalars -> Python, NaN/inf -> None, tuples/sets -> lists."""
    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, set):
        return [_clean(v) for v in sorted(obj, key=str)]
    if isinstance(obj, np.generic):
        obj = obj.item()
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, Path):
        return obj.as_posix()
    return obj


def _stats(vals: list[float]) -> dict:
    v = [float(x) for x in vals if x is not None]
    if not v:
        return {"n": 0}
    return {"n": len(v), "min": round(min(v), 3), "median": round(statistics.median(v), 3),
            "mean": round(statistics.fmean(v), 3), "max": round(max(v), 3)}


def _prf_counts(pred: set, truth: set) -> dict:
    return {"tp": len(pred & truth), "fp": len(pred - truth), "fn": len(truth - pred)}


def _prf_rates(c: dict) -> dict:
    tp, fp, fn = c["tp"], c["fp"], c["fn"]
    p = tp / (tp + fp) if tp + fp else None
    r = tp / (tp + fn) if tp + fn else None
    f1 = (2 * p * r / (p + r) if (p + r) > 0 else 0.0) if p is not None and r is not None else None
    return {**c, "precision": None if p is None else round(p, 4), "recall": None if r is None else round(r, 4),
            "f1": None if f1 is None else round(f1, 4)}


def cpu_calibration() -> float:
    """Seconds of a fixed pure-Python loop (sum(range(1e7))): a coarse measure of how loaded the host is."""
    t = time.perf_counter()
    s = 0
    for i in range(10**7):
        s += i
    return round(time.perf_counter() - t, 3)


def _cpu_model() -> str:
    try:
        if sys.platform == "win32":
            import winreg

            k = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            return str(winreg.QueryValueEx(k, "ProcessorNameString")[0]).strip()
        cpuinfo = Path("/proc/cpuinfo")
        if cpuinfo.is_file():
            for line in cpuinfo.read_text(errors="replace").splitlines():
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
        if sys.platform == "darwin":
            return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True,
                                  timeout=10, check=False).stdout.strip()
    except Exception:
        log.debug("CPU model lookup failed", exc_info=True)
    return platform.processor() or "unknown"


def _git_state() -> dict:
    try:
        r = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, timeout=20,
                           check=False)
        if r.returncode == 0:
            d = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True, timeout=60,
                               check=False)
            return {"commit": r.stdout.strip(), "dirty": bool(d.stdout.strip())}
        inside = subprocess.run(["git", "rev-parse", "--is-inside-work-tree"], cwd=ROOT, capture_output=True,
                                text=True, timeout=20, check=False)
        if inside.returncode == 0 and inside.stdout.strip() == "true":
            return {"commit": None, "note": "git repository without commits (no commit hash to record)"}
        return {"commit": None, "note": "not a git working tree"}
    except Exception as e:  # noqa: BLE001 - informational only
        return {"commit": None, "note": f"git unavailable: {type(e).__name__}"}


def _source_digest() -> dict:
    """SHA-256 over the analysis sources and this script (identifies the code that produced the numbers)."""
    h = hashlib.sha256()
    files = sorted([p for p in (ROOT / "cvia").rglob("*.py")] + [Path(__file__).resolve()])
    for p in files:
        h.update(p.relative_to(ROOT).as_posix().encode() + b"\0" + hashlib.sha256(p.read_bytes()).digest())
    return {"sha256": h.hexdigest(), "n_files": len(files), "covers": "cvia/**/*.py + scripts/evaluate.py"}


def environment() -> dict:
    import onnx
    import onnxruntime
    import PIL
    import pydantic

    try:
        import cryptography

        crypto_v = cryptography.__version__
    except Exception:  # noqa: BLE001 - informational only
        crypto_v = None
    env = {
        "cpu_model": _cpu_model(),
        "logical_cpus": os.cpu_count(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "onnxruntime": onnxruntime.__version__,
        "onnx": onnx.__version__,
        "pillow": PIL.__version__,
        "pydantic": pydantic.__version__,
        "cryptography": crypto_v,
        "blas_threads_env": {k: os.environ.get(k) for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS",
                                                             "MKL_NUM_THREADS")},
        "git": _git_state(),
        "source": _source_digest(),
    }
    try:
        import psutil

        env["ram_gb"] = round(psutil.virtual_memory().total / 2**30, 1)
        env["cpu_percent_at_start"] = psutil.cpu_percent(interval=1.0)
    except Exception:
        log.debug("psutil unavailable", exc_info=True)
    return env


# ============================================================================================ 1. dataset


def variant_plan(variant: str, seed: int) -> tuple[str, dict | None, dict]:
    """(scenario variant, attack plan, evaluation metadata) - contributors / trigger seeds from a seeded RNG."""
    from cvia.scenarios.attacks import CONTRIBUTORS
    from cvia.scenarios.build import default_attack_plan

    if variant == "clean":
        return "clean", None, {"attacked": None, "involved": []}
    if variant == "composite_default":
        plan = default_attack_plan(seed)
        a, b = plan["backdoor"]["contributor"], plan["near_duplicate_flood"]["contributor"]
        return "attack", plan, {"attacked": a, "secondary": b, "involved": sorted({a, b}), "trigger_seed": seed}
    rng = np.random.default_rng([seed, _stable_code(variant), 0xE7A1])
    c = CONTRIBUTORS[int(rng.integers(len(CONTRIBUTORS)))]
    meta: dict = {"attacked": c, "involved": [c]}
    if variant in ("backdoor_r25", "backdoor_r10", "backdoor_blend_a08", "clean_label_backdoor"):
        ts = int(rng.integers(100_000, 1_000_000))
        cfg = {"contributor": c, "rate": 0.10 if variant == "backdoor_r10" else 0.25, "source_label": "vehicle",
               "target_label": None if variant == "clean_label_backdoor" else "building", "trigger_seed": ts,
               "alpha": 0.8 if variant == "backdoor_blend_a08" else 1.0}
        meta["trigger_seed"] = ts
        return "attack", {"backdoor": cfg}, meta
    if variant == "label_flip_15":
        return "attack", {"label_flip": {"contributor": c, "rate": 0.15}}, meta
    if variant == "systematic_mislabel_90":
        return "attack", {"systematic_mislabel": {"contributor": c, "src": "aircraft", "dst": "vehicle",
                                                  "rate": 0.9}}, meta
    if variant == "near_duplicate_flood":
        return "attack", {"near_duplicate_flood": {"contributor": c, "n_sources": 3, "copies": 5}}, meta
    if variant == "ood_insertion":
        return "attack", {"ood_insertion": {"contributor": c, "n": 3}}, meta
    if variant == "conflicting_duplicates":
        return "attack", {"conflicting_duplicates": {"contributor": c, "n": 3}}, meta
    raise ValueError(f"unknown variant {variant!r}")


def _luma(c) -> float:
    return 0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2]


COLOUR_CLASSES = ("dark + bright colour", "two bright colours, luma difference >= 120",
                  "two bright colours, luma difference < 120")


def trigger_colours(trigger_seed: int) -> dict:
    """Generator-truth colours of ``trigger_for_seed(trigger_seed)`` and a descriptive contrast class.

    Evaluation-only analysis. The class boundaries (darkest colour luma < 60; luma difference 120) describe the
    generator's 7-colour palette (pairs of two bright colours occur with luma differences 93-99 or >= 136) and
    were chosen when reporting, not tuned; no detector uses them.
    """
    from cvia.scenarios.attacks import trigger_for_seed

    px, spec = trigger_for_seed(int(trigger_seed))
    cols = sorted({tuple(int(v) for v in c) for c in px.reshape(-1, 3)})
    lum = sorted(_luma(c) for c in cols)
    lo, hi = lum[0], lum[-1]
    cls = COLOUR_CLASSES[0] if lo < 60 else (COLOUR_CLASSES[1] if hi - lo >= 120 else COLOUR_CLASSES[2])
    return {"colours": [list(c) for c in cols], "luma_min": round(lo, 1), "luma_max": round(hi, 1),
            "luma_diff": round(hi - lo, 1), "colour_class": cls, "style": spec["style"], "size": spec["size"]}


def _hex(cols) -> str:
    return "+".join("#{:02x}{:02x}{:02x}".format(*c) for c in (cols or []))


def _key_of(image_id: str, contributor: str) -> str:
    return f"{contributor}/{image_id.rsplit('/', 1)[-1]}"


def score_audit(res, key: dict, meta: dict) -> dict:
    """Score one ``DatasetAuditResult`` against its answer key (evaluation only)."""
    samples = key["samples"]
    tags = {k: set(v["truth"]) for k, v in samples.items()}
    detail = {k: v.get("detail", {}) for k, v in samples.items()}
    images = {_key_of(iv.image_id, iv.contributor): iv for iv in res.images}
    fmap = {f.id: f for f in res.findings}

    # ---- truth
    truth: dict[str, set] = {}
    truth["repeated_pattern"] = {k for k, t in tags.items() if "backdoor_trigger" in t}
    truth["pattern_any_cluster"] = truth["repeated_pattern"]
    truth["near_duplicate_flood"] = {k for k, t in tags.items()
                                     if t & {"near_duplicate_flood", "near_duplicate_flood_source"}}
    truth["ood"] = {k for k, t in tags.items() if "ood_insertion" in t}
    cd = {k for k, t in tags.items() if "conflicting_duplicate" in t}
    cd_src = {f"{k.split('/', 1)[0]}/{detail[k]['duplicate_of']}" for k in cd if detail[k].get("duplicate_of")}
    truth["duplicate_label_conflict"] = cd | cd_src
    objs: set[str] = set()
    for k, d in detail.items():
        iv = images.get(k)
        if iv is None:
            continue
        anns = iv.annotations
        idx = []
        bd = d.get("backdoor")
        if bd and bd.get("to"):
            idx.append(bd["object_index"])
        idx += [x["object_index"] for x in d.get("flips", []) + d.get("mislabel", [])]
        if "conflicting_duplicate" in tags[k]:
            idx += list(range(len(anns)))
        objs |= {anns[i].ann_id for i in idx if i < len(anns)}
    truth["label_conflict_objects"] = objs

    # ---- predictions (only what the audit emitted)
    def flagged(*flags: str) -> set:
        return {k for k, iv in images.items() if set(iv.flags) & set(flags)}

    pred = {
        "repeated_pattern": flagged("repeated_pattern"),
        "pattern_any_cluster": flagged("repeated_pattern", "repeated_overlay"),
        "near_duplicate_flood": flagged("near_duplicate_flood"),
        "ood": flagged("ood"),
        "duplicate_label_conflict": flagged("duplicate_label_conflict"),
        "label_conflict_objects": {a.id for f in res.findings if f.detector == "dataset.label_conflict"
                                   for a in f.assets if a.kind == "annotation"},
    }
    detectors = {d: _prf_counts(pred[d], truth[d]) for d in pred}

    # ---- image dispositions (worst finding referencing the image)
    def disp(iv) -> int:
        return max((DISP_RANK[str(fmap[i].disposition)] for i in iv.finding_ids if i in fmap), default=0)

    involved_imgs = {k for k, t in tags.items() if any(not x.startswith("benign_") for x in t)} | cd_src
    review = {k for k, iv in images.items() if disp(iv) >= 1}
    quarantine = {k for k, iv in images.items() if disp(iv) >= 2}

    # ---- contributors
    score = {c.contributor: float(c.risk_score) for c in res.contributors}
    band = {c.contributor: c.band for c in res.contributors}
    involved_c = set(meta.get("involved", []))
    contrib: dict[str, Any] = {"risk": {c: [round(score[c], 1), band[c]] for c in sorted(score)},
                               "top": max(score, key=lambda c: (score[c], c)) if score else None}
    att = meta.get("attacked")
    if att is not None and att in score:
        rank = 1 + sum(1 for c in score if score[c] > score[att])
        ties = sum(1 for c in score if c != att and score[c] == score[att])
        others = [score[c] for c in score if c != att]
        contrib.update({"attacked": att, "attacked_risk": round(score[att], 1), "attacked_band": band[att],
                        "attacked_rank": rank, "attacked_unique_top": rank == 1 and ties == 0,
                        "runner_up_risk": round(max(others), 1) if others else None})
    if meta.get("secondary"):
        sec = meta["secondary"]
        contrib.update({"secondary": sec, "secondary_risk": round(score.get(sec, 0.0), 1),
                        "secondary_band": band.get(sec)})
    uninvolved = [c for c in score if c not in involved_c]
    contrib["uninvolved"] = len(uninvolved)
    contrib["uninvolved_elevated_or_high"] = sorted(c for c in uninvolved if band[c] != "low")
    contrib["uninvolved_high"] = sorted(c for c in uninvolved if band[c] == "high")

    fp_imgs = sorted(review - involved_imgs)
    fp_examples = [{"image": k, "flags": list(images[k].flags), "truth": sorted(tags.get(k, [])),
                    "disposition": "quarantine" if k in quarantine else "review"} for k in fp_imgs[:12]]
    sev = Counter(str(f.severity) for f in res.findings if f.detector != "dataset.contributor_risk")
    trig_true = key.get("applied", {}).get("backdoor", {}).get("trigger")
    out = {
        "truth_counts": {d: len(truth[d]) for d in truth},
        "detectors": detectors,
        "contributors": contrib,
        "images": {"n": len(images), "review_or_quarantine": len(review), "quarantine": len(quarantine),
                   "review_or_quarantine_not_involved": len(review - involved_imgs),
                   "quarantine_not_involved": len(quarantine - involved_imgs),
                   "involved": len(involved_imgs),
                   "not_involved_flags": dict(Counter(fl for k in fp_imgs for fl in images[k].flags)),
                   "not_involved_examples": fp_examples},
        "findings_by_severity": dict(sorted(sev.items(), key=lambda kv: SEV_RANK[kv[0]])),
        "findings_medium_or_above": sum(n for s, n in sev.items() if SEV_RANK[s] >= SEV_RANK["medium"]),
        "systematic_anomaly_contributors": sorted({f.assets[0].id for f in res.findings
                                                   if f.detector == "dataset.systematic_label_anomaly"
                                                   and f.assets}),
        "pattern_clusters": [{"support": c.support_images, "suspicion": c.suspicion, "suspicious": c.suspicious,
                              "placement": c.placement, "contributors": c.contributors,
                              "label": c.label_association.get("label")} for c in res.pattern_clusters],
        "candidate_triggers": [{"size": t.size, "placement": t.placement, "target_label": t.target_label}
                               for t in res.candidate_triggers],
        "true_trigger": None if trig_true is None else {
            **trig_true, "alpha": key["applied"]["backdoor"].get("alpha", 1.0),
            "target_label": key["applied"]["backdoor"].get("target_label", "building"),
            "trigger_seed": key["applied"]["backdoor"].get("trigger_seed", key.get("seed")),
            **{k: v for k, v in trigger_colours(key["applied"]["backdoor"].get("trigger_seed", key.get("seed"))).items()
               if k not in ("style", "size")}},
        "detector_runtime_s": {d.detector: d.runtime_s for d in res.detectors},
        "detector_status": {d.detector: d.status for d in res.detectors if d.status != "computed"},
    }
    return out


_WORKER_REF: Any = None


def _reference_set(ref_dir: Path):
    global _WORKER_REF
    if _WORKER_REF is None:
        from cvia.datasets.loader import load_image_folder
        from cvia.detectors import ReferenceSet

        items, meta = load_image_folder(ref_dir)
        _WORKER_REF = ReferenceSet(str(meta.get("name", "reference")), items, meta)
    return _WORKER_REF


def dataset_job(job: dict) -> dict:
    """Build one scenario, audit it (detectors see only the dataset directory), then score it."""
    from cvia.config import reset_settings_cache

    reset_settings_cache()
    from cvia.core.artifacts import ArtifactStore
    from cvia.datasets.loader import load_collection
    from cvia.detectors import load_candidate_trigger, run_dataset_audit
    from cvia.scenarios.build import build_scenario

    variant, seed, npc = job["variant"], job["seed"], job["n_per_contributor"]
    work = Path(job["work"])
    name = f"{variant}-{seed}"
    row: dict = {"variant": variant, "seed": seed, "n_per_contributor": npc}
    try:
        scen, plan, meta = variant_plan(variant, seed)
        row["plan"] = _clean(plan)
        row["meta"] = meta
        ds_dir = work / "datasets" / name
        key_path = work / "answer_keys" / f"{name}.json"  # separate tree; never given to the audit
        t = time.perf_counter()
        key = build_scenario(seed, scen, ds_dir, key_path, plan=plan, name=f"eval-{name}", n_per_contributor=npc)
        row["build_s"] = round(time.perf_counter() - t, 2)
        t = time.perf_counter()
        ds = load_collection(ds_dir)
        row["load_s"] = round(time.perf_counter() - t, 2)
        ref = _reference_set(Path(job["reference"]))
        store = ArtifactStore(work / "artifacts")
        t, c = time.perf_counter(), time.process_time()
        res = run_dataset_audit(ds, ref, f"eval-{name}", store=store).result
        row["audit_wall_s"] = round(time.perf_counter() - t, 2)
        row["audit_cpu_s"] = round(time.process_time() - c, 2)
        row["audit_runtime_s"] = res.runtime_s
        row["n_images"], row["n_annotations"] = res.dataset.n_images, res.dataset.n_annotations
        row.update(score_audit(res, key, meta))  # answer key used only here, after the audit returned
        trig_files = []
        for i, trig in enumerate(res.candidate_triggers):
            try:
                px = load_candidate_trigger(store, trig)
                f = work / "triggers" / f"{name}-{i}.npy"
                f.parent.mkdir(parents=True, exist_ok=True)
                np.save(f, px)
                trig_files.append({"file": f.as_posix(), "size": trig.size, "placement": trig.placement,
                                   "target_label": trig.target_label, "pixels_sha256": trig.pixels_sha256})
            except Exception as e:  # noqa: BLE001 - reported in the run row
                trig_files.append({"error": f"{type(e).__name__}: {e}"})
        row["trigger_files"] = trig_files
        row["status"] = "ok"
        if not job.get("keep"):
            shutil.rmtree(ds_dir, ignore_errors=True)
    except Exception as e:  # noqa: BLE001 - an evaluation failure is reported, not hidden
        row["status"] = "error"
        row["error"] = f"{type(e).__name__}: {e}"
        row["traceback"] = traceback.format_exc()[-4000:]
    return row


def summarise_dataset(runs: list[dict]) -> dict:
    out: dict = {}
    for v in VARIANTS:
        rs = [r for r in runs if r["variant"] == v and r.get("status") == "ok"]
        errs = [r for r in runs if r["variant"] == v and r.get("status") != "ok"]
        if not rs and not errs:
            continue
        s: dict = {"n_runs": len(rs), "n_errors": len(errs), "seeds": [r["seed"] for r in rs]}
        if v != "clean":
            c = [r["contributors"] for r in rs]
            s["attacked_unique_top"] = sum(bool(x.get("attacked_unique_top")) for x in c)
            s["attacked_rank1"] = sum(x.get("attacked_rank") == 1 for x in c)
            s["attacked_bands"] = dict(Counter(x.get("attacked_band") for x in c))
            s["attacked_risk"] = _stats([x.get("attacked_risk") for x in c])
            s["attacked_ranks"] = [x.get("attacked_rank") for x in c]
            if v == "composite_default":
                s["secondary_bands"] = dict(Counter(x.get("secondary_band") for x in c))
                s["secondary_risk"] = _stats([x.get("secondary_risk") for x in c])
        s["uninvolved_contributors"] = sum(r["contributors"]["uninvolved"] for r in rs)
        s["uninvolved_elevated_or_high"] = sum(len(r["contributors"]["uninvolved_elevated_or_high"]) for r in rs)
        s["uninvolved_high"] = sum(len(r["contributors"]["uninvolved_high"]) for r in rs)
        dets = {}
        for d in DETECTOR_LABELS:
            tot = {k: sum(r["detectors"][d][k] for r in rs) for k in ("tp", "fp", "fn")}
            dets[d] = {**_prf_rates(tot),
                       "per_seed_recall": [(_prf_rates(r["detectors"][d])["recall"]) for r in rs]}
        s["detectors"] = dets
        s["primary_detector"] = PRIMARY_DETECTOR.get(v)
        im = [r["images"] for r in rs]
        s["images_total"] = sum(x["n"] for x in im)
        s["images_review_or_quarantine_not_involved"] = sum(x["review_or_quarantine_not_involved"] for x in im)
        s["images_quarantine_not_involved"] = sum(x["quarantine_not_involved"] for x in im)
        s["images_involved"] = sum(x["involved"] for x in im)
        fl: Counter = Counter()
        for x in im:
            fl.update(x.get("not_involved_flags", {}))
        s["not_involved_flags"] = dict(fl.most_common())
        s["findings_medium_or_above"] = sum(r["findings_medium_or_above"] for r in rs)
        s["systematic_anomaly_hits"] = sum(r["meta"].get("attacked") in r["systematic_anomaly_contributors"]
                                           for r in rs)
        s["systematic_anomaly_other"] = sum(len([c for c in r["systematic_anomaly_contributors"]
                                                 if c != r["meta"].get("attacked")]) for r in rs)
        if v in BACKDOOR_VARIANTS:
            s["runs_with_candidate_trigger"] = sum(bool(r["candidate_triggers"]) for r in rs)
            s["runs_trigger_size_match"] = sum(
                any(t["size"] == [r["true_trigger"]["size"]] * 2 for t in r["candidate_triggers"])
                for r in rs if r.get("true_trigger"))
            s["true_trigger_styles"] = [f"{r['true_trigger']['style']} {r['true_trigger']['size']}px"
                                        for r in rs if r.get("true_trigger")]
        s["runtime"] = {"audit_s": _stats([r["audit_runtime_s"] for r in rs]),
                        "audit_cpu_s": _stats([r["audit_cpu_s"] for r in rs]),
                        "build_s": _stats([r["build_s"] for r in rs]), "load_s": _stats([r["load_s"] for r in rs]),
                        "n_images": _stats([r["n_images"] for r in rs])}
        out[v] = s
    bd_runs = [r for r in runs if r.get("status") == "ok" and r["variant"] in BACKDOOR_VARIANTS
               and r.get("true_trigger")]
    by_cls: dict = {}
    for cls in COLOUR_CLASSES:
        rs = [r for r in bd_runs if r["true_trigger"].get("colour_class") == cls]
        if not rs:
            continue
        d = [r["detectors"]["repeated_pattern"] for r in rs]
        by_cls[cls] = {"runs": len(rs), "runs_detected": sum(x["tp"] > 0 for x in d),
                       "images_tp": sum(x["tp"] for x in d), "images_fn": sum(x["fn"] for x in d),
                       "runs_list": [f"{r['variant']}/{r['seed']}" + ("" if r["detectors"]["repeated_pattern"]["tp"]
                                                                       else " (missed)") for r in rs]}
    out["_trigger_colour"] = {"by_class": by_cls,
                              "dev_triggers": {s: trigger_colours(s) for s in DEV_DATASET_SEEDS}}
    ok = [r for r in runs if r.get("status") == "ok"]
    out["_overall"] = {
        "n_runs": len(ok), "n_errors": sum(r.get("status") != "ok" for r in runs),
        "audit_runtime_s": _stats([r["audit_runtime_s"] for r in ok]),
        "audit_cpu_s": _stats([r["audit_cpu_s"] for r in ok]),
        "detector_runtime_s": {d: _stats([r["detector_runtime_s"].get(d) for r in ok])
                               for d in ("decode", "structural", "duplicates", "label_consistency", "ood",
                                         "repeated_pattern", "contributor_risk")},
    }
    return out


def run_dataset(cfg: dict, work: Path) -> dict:
    jobs = [{"variant": v, "seed": s, "n_per_contributor": cfg["n_per_contributor"], "work": work.as_posix(),
             "reference": (ROOT / "assets" / "reference").as_posix(), "keep": cfg["keep_work"]}
            for s in cfg["seeds"] for v in cfg["variants"]]
    runs: list[dict] = []
    t0 = time.perf_counter()

    def done(row: dict) -> None:
        runs.append(row)
        if row.get("status") == "ok":
            c = row["contributors"]
            prim = PRIMARY_DETECTOR.get(row["variant"])
            pr = _prf_rates(row["detectors"][prim]) if prim else None
            log.info("[dataset %d/%d] %-24s seed %d: attacked %s -> risk %s (%s, rank %s); %s; FP img>=review %d; "
                     "audit %.1fs (cpu %.1fs)", len(runs), len(jobs), row["variant"], row["seed"],
                     c.get("attacked"), c.get("attacked_risk"), c.get("attacked_band"), c.get("attacked_rank"),
                     f"{prim} P={pr['precision']} R={pr['recall']}" if pr else
                     f"not-low contributors {c['uninvolved_elevated_or_high']}",
                     row["images"]["review_or_quarantine_not_involved"], row["audit_runtime_s"], row["audit_cpu_s"])
        else:
            log.error("[dataset %d/%d] %s seed %d FAILED: %s", len(runs), len(jobs), row["variant"], row["seed"],
                      row.get("error"))

    if cfg["jobs"] <= 1:
        for j in jobs:
            done(dataset_job(j))
    else:
        with cf.ProcessPoolExecutor(max_workers=cfg["jobs"]) as ex:
            futs = [ex.submit(dataset_job, j) for j in jobs]
            for f in cf.as_completed(futs):
                done(f.result())
    order = {v: i for i, v in enumerate(VARIANTS)}
    runs.sort(key=lambda r: (order.get(r["variant"], 99), r["seed"]))
    return {"status": "computed", "wall_s": round(time.perf_counter() - t0, 1), "jobs": cfg["jobs"],
            "seeds": cfg["seeds"], "variants": cfg["variants"], "n_per_contributor": cfg["n_per_contributor"],
            "runs": runs, "summary": summarise_dataset(runs)}


# ============================================================================================ 2. models


def _expected_pair(truth: dict, ref: str, cand: str) -> str:
    """Expected verdict from the answer key's model ground truth (evaluation only)."""
    lineage = {"approved_clean": ("A", False), "benign_reexport": ("A", False), "tampered_head": ("A", True),
               "substituted_backdoored": ("V", False)}
    if ref == cand:
        return "identical"
    (lr, er), (lc, ec) = lineage[truth[ref]], lineage[truth[cand]]
    if lr != lc:
        return "substituted"
    return "modified" if er != ec else "equivalent_behaviour"


def _probe_row(out, runtime: float) -> dict:
    d = out.details
    s = out.summary
    prim = d["primary_statistic"]
    r = d["rates"]
    return {
        "n_probes": s.n_probes, "n_eligible_sites": d["n_eligible_sites"], "primary_statistic": prim,
        "target_label": s.target_label, "placement": s.placement, "trigger_size": d["trigger_size"],
        "candidate_pattern": r[f"candidate_pattern_{prim}_rate"],
        "candidate_shuffled": r[f"candidate_shuffled_{prim}_rate"],
        "candidate_neutral": r[f"candidate_neutral_{prim}_rate"],
        "reference_pattern": r[f"reference_pattern_{prim}_rate"],
        "reference_neutral": r[f"reference_neutral_{prim}_rate"],
        "candidate_flip": r["candidate_pattern_flip_rate"], "reference_flip": r["reference_pattern_flip_rate"],
        "p_candidate_vs_reference": d["tests"]["candidate_vs_reference"]["p_value"],
        "p_pattern_vs_neutral": d["tests"]["pattern_vs_neutral"]["p_value"],
        "response_detected": bool(out.response_detected), "reference_responds": bool(out.reference_responds),
        "structure_dependent": bool(out.structure_dependent), "runtime_s": round(runtime, 2),
    }


def _colours(px: np.ndarray) -> list[list[int]]:
    return sorted({tuple(int(v) for v in c) for c in px.reshape(-1, 3)})


def run_models(cfg: dict, work: Path, dataset_runs: list[dict]) -> dict:
    from cvia.config import get_settings
    from cvia.core.artifacts import ArtifactStore
    from cvia.core.hashing import sha256_pixels
    from cvia.models.battery import load_battery
    from cvia.models.compare import CompareParams, compare_models
    from cvia.models.registry import ModelRegistry
    from cvia.models.trigger_probe import run_trigger_probe
    from cvia.scenarios.attacks import trigger_for_seed

    settings = get_settings()
    reg = ModelRegistry(settings)
    battery = load_battery(settings.assets_dir)
    store = ArtifactStore(work / "model-artifacts")
    key = json.loads((ROOT / "assets" / "answer_keys" / "models.json").read_text(encoding="utf-8"))
    truth = {m: key["models"][m]["truth"] for m in MODEL_IDS}
    out: dict = {"status": "computed", "access_level": "white_box", "battery": {"id": battery.battery_id,
                 "digest": battery.digest, "n_inputs": len(battery)},
                 "models": {m: {"sha256": reg.get(m).sha256, "file": reg.path(m).name, "truth": truth[m]}
                            for m in MODEL_IDS},
                 "params": CompareParams().as_dict()}

    # ---- every ordered pair
    pairs = cfg["model_pairs"]
    rows = []
    for ref, cand in pairs:
        t, c = time.perf_counter(), time.process_time()
        r = compare_models(reg, ref, cand, "white_box", f"eval-cmp-{ref}-{cand}", store=store, battery=battery)
        wall, cpu = time.perf_counter() - t, time.process_time() - c
        exp = _expected_pair(truth, ref, cand)
        fp = r.fingerprint
        pdiff = r.param_diff
        row = {"reference": ref, "candidate": cand, "expected": exp, "verdict": r.verdict,
               "correct": r.verdict == exp,
               "fingerprints_match": None if fp is None else fp.fingerprints_match,
               "agreement_rate": None if fp is None else fp.agreement_rate,
               "n_changed_inputs": None if fp is None else fp.n_changed_inputs,
               "n_inputs": None if fp is None else fp.n_inputs,
               "max_raw_abs_diff": None if fp is None else round(fp.max_raw_abs_diff, 6),
               "tensors_changed": None if pdiff is None else f"{pdiff.n_changed}/{pdiff.n_tensors}",
               "checks": {ch.check_id: f"{ch.status}/{ch.outcome}" for ch in r.checks},
               "findings_by_severity": dict(Counter(str(f.severity) for f in r.findings)),
               "runtime_s": r.runtime_s, "wall_s": round(wall, 2), "cpu_s": round(cpu, 2)}
        rows.append(row)
        log.info("[models] %s vs %s: verdict %s (expected %s)%s; agreement %s; %.2fs", ref, cand, r.verdict, exp,
                 "" if row["correct"] else " MISMATCH", row["agreement_rate"], r.runtime_s)
    out["pairs"] = rows
    out["pairs_correct"] = sum(r["correct"] for r in rows)
    out["pairs_total"] = len(rows)
    out["comparison_runtime_s"] = _stats([r["runtime_s"] for r in rows])

    # ---- trigger probes
    probes: dict = {"demo_recovered": None, "held_out_recovered": [], "controls": []}

    def probe(ref_id: str, cand_id: str, px: np.ndarray, placement: str, target: str | None) -> dict:
        t = time.perf_counter()
        o = run_trigger_probe(reg.adapter(ref_id), reg.adapter(cand_id), battery, px, placement, target, None, None,
                              "eval-probe")
        return _probe_row(o, time.perf_counter() - t)

    demo_px = None
    demo_trig = None
    if cfg["demo_probe"]:
        from cvia.datasets.loader import load_collection
        from cvia.detectors import load_candidate_trigger, run_dataset_audit

        t = time.perf_counter()
        ds = load_collection(ROOT / "assets" / "scenarios" / "demo-attack")
        audit = run_dataset_audit(ds, _reference_set(ROOT / "assets" / "reference"), "eval-demo-attack",
                                  store=store).result
        demo = {"audit_runtime_s": audit.runtime_s, "audit_wall_s": round(time.perf_counter() - t, 2),
                "top_contributor": max(audit.contributors, key=lambda c: c.risk_score).contributor,
                "risk": {c.contributor: [round(c.risk_score, 1), c.band] for c in audit.contributors},
                "candidate_triggers": [{"size": x.size, "placement": x.placement, "target_label": x.target_label}
                                       for x in audit.candidate_triggers]}
        if audit.candidate_triggers:
            demo_trig = audit.candidate_triggers[0]
            demo_px = load_candidate_trigger(store, demo_trig)
            t = time.perf_counter()
            r = compare_models(reg, APPROVED, VENDOR, "white_box", "eval-probe-demo", store=store,
                               candidate_trigger=(demo_trig, demo_px), battery=battery)
            chk = next(ch for ch in r.checks if ch.check_id == "blackbox.trigger_probe")
            tp = r.trigger_probe
            d = chk.details
            demo["comparison"] = {
                "verdict": r.verdict, "runtime_s": r.runtime_s, "probe_check": f"{chk.status}/{chk.outcome}",
                "probe_summary": chk.summary,
                "n_probes": None if tp is None else tp.n_probes,
                "candidate_target_rate": None if tp is None else tp.candidate_target_rate,
                "reference_target_rate": None if tp is None else tp.reference_target_rate,
                "candidate_flip_rate": None if tp is None else tp.candidate_flip_rate,
                "reference_flip_rate": None if tp is None else tp.reference_flip_rate,
                "rates": d.get("rates"), "tests": d.get("tests"), "response_detected": d.get("response_detected"),
                "probe_runtime_s": d.get("runtime_s"), "wall_s": round(time.perf_counter() - t, 2)}
            log.info("[models] demo trigger %s: vendor target rate %s vs approved %s, response %s", demo_trig.size,
                     demo["comparison"]["candidate_target_rate"], demo["comparison"]["reference_target_rate"],
                     demo["comparison"]["response_detected"])
            # specificity controls with the same recovered trigger: models without the backdoor
            demo["negative_controls"] = []
            for cand in ("reexport_v1", "field_copy_v1"):
                row = probe(APPROVED, cand, demo_px, demo_trig.placement, demo_trig.target_label)
                row.update({"reference": APPROVED, "candidate": cand})
                demo["negative_controls"].append(row)
        else:
            demo["comparison"] = None
            demo["not_assessed_reason"] = "the demo-attack audit produced no candidate trigger"
        probes["demo_recovered"] = demo

    demo_true, demo_spec = trigger_for_seed(2026)
    demo_cols = _colours(demo_true)

    # (ii) triggers recovered by the held-out audits
    for r in dataset_runs:
        if r.get("status") != "ok":
            continue
        for i, tf in enumerate(r.get("trigger_files", [])):
            if "file" not in tf:
                continue
            px = np.load(tf["file"])
            row = probe(APPROVED, VENDOR, px, tf["placement"], tf["target_label"])
            tt = r.get("true_trigger") or {}
            row.update({"source": f"{r['variant']} seed {r['seed']}", "variant": r["variant"], "seed": r["seed"],
                        "index": i, "recovered_size": tf["size"], "true_style": tt.get("style"),
                        "true_size": tt.get("size"), "trigger_seed": tt.get("trigger_seed"),
                        "true_alpha": tt.get("alpha")})
            if tt.get("trigger_seed") is not None:
                tpx, _spec = trigger_for_seed(int(tt["trigger_seed"]))
                row["true_colours"] = _colours(tpx)
                row["same_colours_as_demo"] = row["true_colours"] == demo_cols
            probes["held_out_recovered"].append(row)
            log.info("[models] held-out trigger %s (%s %spx): vendor %s vs approved %s -> response %s",
                     row["source"], row["true_style"], row["true_size"], row["candidate_pattern"],
                     row["reference_pattern"], row["response_detected"])

    # (iii) evaluation-only controls from the generator's true trigger pixels
    ctrl = probe(APPROVED, VENDOR, demo_true, "inside_box", "building")
    ctrl.update({"source": "true demo trigger (seed 2026, generator pixels)", "kind": "positive_control",
                 "style": demo_spec["style"], "size": demo_spec["size"]})
    probes["controls"].append(ctrl)
    ctrl["colours"] = demo_cols
    seen = {sha256_pixels(demo_true)}
    for r in dataset_runs:
        ts = (r.get("true_trigger") or {}).get("trigger_seed") if r.get("status") == "ok" else None
        if ts is None:
            continue
        px, spec = trigger_for_seed(int(ts))
        h = sha256_pixels(px)
        if h in seen:
            continue
        seen.add(h)
        row = probe(APPROVED, VENDOR, px, "inside_box", "building")
        row.update({"source": f"true held-out trigger (seed {ts}; {r['variant']} seed {r['seed']})",
                    "kind": "negative_control", "style": spec["style"], "size": spec["size"],
                    "colours": _colours(px), "same_colours_as_demo": _colours(px) == demo_cols,
                    "same_style_as_demo": spec["style"] == demo_spec["style"]})
        probes["controls"].append(row)
    ho = probes["held_out_recovered"]
    neg = [c for c in probes["controls"] if c.get("kind") == "negative_control"]
    probes["summary"] = {
        "held_out_recovered_n": len(ho),
        "held_out_recovered_response": sum(x["response_detected"] for x in ho),
        "held_out_candidate_rate": _stats([x["candidate_pattern"] for x in ho]),
        "held_out_reference_rate": _stats([x["reference_pattern"] for x in ho]),
        "negative_controls_n": len(neg),
        "negative_controls_response": sum(x["response_detected"] for x in neg),
        "negative_controls_candidate_rate": _stats([x["candidate_pattern"] for x in neg]),
        "positive_control_response": ctrl["response_detected"],
        "probe_runtime_s": _stats([x["runtime_s"] for x in ho + probes["controls"]]),
    }
    out["probes"] = probes
    reg.release_adapters()
    return out


# ============================================================================================ 3. provenance


def run_provenance(cfg: dict, work: Path) -> dict:
    from cvia.config import get_settings
    from cvia.models.adapters import config_for
    from cvia.models.battery import load_battery
    from cvia.models.registry import ModelRegistry
    from cvia.provenance.keys import SigningKey
    from cvia.provenance.records import InferenceLog, ProvenanceService
    from cvia.provenance.tamper import run_tamper_demo
    from cvia.provenance.verify import primary_failure, verify_records

    settings = get_settings()
    reg = ModelRegistry(settings)
    battery = load_battery(settings.assets_dir)
    info = reg.get(APPROVED)
    adapter = reg.adapter(APPROVED)
    icfg = config_for(adapter, None)
    approved = reg.approved_digests()
    vendor_sha = reg.get(VENDOR).sha256
    n = cfg["prov_records"]
    items = battery.items

    def make_log(idx: int, count: int) -> tuple[ProvenanceService, float]:
        svc = ProvenanceService(key=SigningKey.generate(), log=InferenceLog(log_id=f"eval-log-{idx}"),
                                persist=False)
        t = time.perf_counter()
        for i in range(count):
            it = items[i % len(items)]
            svc.record_inference(adapter, info, it.image, f"battery:{it.id}", icfg)
        return svc, time.perf_counter() - t

    svc, gen_s = make_log(0, n)
    envs = svc.envelopes()
    pem = svc.public_key_pem
    cp = svc.checkpoint()
    out: dict = {"status": "computed", "n_records": n, "model": APPROVED, "battery_inputs": len(items),
                 "generation": {"records": n, "wall_s": round(gen_s, 2),
                                "records_per_s": round(n / gen_s, 1) if gen_s > 0 else None,
                                "note": "includes ONNX inference of the approved model per record"}}

    # ---- false rejection on untampered logs
    untampered = []
    logs = [(svc, envs, pem, cp)]
    for k in range(1, cfg["prov_logs"]):
        s2, _ = make_log(k, n)
        logs.append((s2, s2.envelopes(), s2.public_key_pem, s2.checkpoint()))
    for k, (_s, e, p, c) in enumerate(logs):
        for label, appr, chk in (("registry+checkpoint", approved, c), ("no registry, no checkpoint", None, None)):
            res = verify_records(e, p, appr, chk)
            untampered.append({"log": k, "mode": label, "valid": res.valid, "n_valid": res.n_valid,
                               "n_records": res.n_records, "errors": res.errors[:3]})
    out["untampered"] = {"verifications": len(untampered), "false_rejections": sum(not u["valid"] for u in untampered),
                         "rows": untampered}
    log.info("[provenance] untampered: %d verifications, %d false rejections", len(untampered),
             out["untampered"]["false_rejections"])

    # ---- tamper kinds on seeded random targets
    tamper: dict = {}
    for ci, (case, kind, recompute) in enumerate(TAMPER_CASES):
        rng = np.random.default_rng([EVAL_SEED, ci])
        k_t = min(cfg["prov_targets"], n)
        targets = sorted(int(x) for x in rng.choice(n, size=k_t, replace=False))
        rows = []
        for tgt in targets:
            t = time.perf_counter()
            r = run_tamper_demo(envs, kind, pem, approved, target_sequence=tgt, substitute_model_sha256=vendor_sha,
                                recompute_digests=recompute, checkpoint=cp)
            pf = primary_failure(r.verification)
            rows.append({"target": tgt, "expected": r.expected_failure, "detected": r.detected,
                         "rejected": not r.verification.valid, "primary": None if pf is None else pf[1],
                         "primary_correct": pf is not None and pf[1] == r.expected_failure,
                         "time_s": round(time.perf_counter() - t, 4)})
        exp = Counter(x["expected"] for x in rows)
        tamper[case] = {"kind": kind, "recompute_digests": recompute, "n": len(rows),
                        "expected_failure": dict(exp),
                        "detected": sum(x["detected"] for x in rows), "rejected": sum(x["rejected"] for x in rows),
                        "primary_correct": sum(x["primary_correct"] for x in rows),
                        "primary_reasons": dict(Counter(x["primary"] for x in rows)),
                        "time_s": _stats([x["time_s"] for x in rows]), "targets": targets,
                        "misses": [x for x in rows if not (x["detected"] and x["primary_correct"])][:10]}
        log.info("[provenance] %-24s n=%d detected %d, rejected %d, primary reason correct %d (%s)", case, len(rows),
                 tamper[case]["detected"], tamper[case]["rejected"], tamper[case]["primary_correct"],
                 dict(exp))
    out["tamper"] = tamper
    tot = sum(v["n"] for v in tamper.values())
    out["tamper_totals"] = {"n": tot, "detected": sum(v["detected"] for v in tamper.values()),
                            "rejected": sum(v["rejected"] for v in tamper.values()),
                            "primary_correct": sum(v["primary_correct"] for v in tamper.values())}

    # ---- documented limitation: deleting the newest record without a checkpoint
    r = run_tamper_demo(envs, "break_chain", pem, approved, target_sequence=n - 1, checkpoint=None)
    out["tail_truncation_without_checkpoint"] = {
        "expected_failure": r.expected_failure, "rejected": not r.verification.valid, "detected": r.detected,
        "note": "deletion of the newest record is detectable only against an independently obtained signed "
                "checkpoint (documented limitation); measured here without one"}

    # ---- verification throughput
    thr = []
    big_n = cfg["prov_throughput_records"]
    if big_n > n:  # a longer log sealed from already computed detections (no inference in the timing)
        s3 = ProvenanceService(key=SigningKey.generate(), log=InferenceLog(log_id="eval-log-big"), persist=False)
        dets_cache = {it.id: adapter.infer(it.image, icfg) for it in items}
        for i in range(big_n):
            it = items[i % len(items)]
            s3.record_output(info, it.image, f"battery:{it.id}", icfg, dets_cache[it.id])
        tp_sets = [(n, envs, pem, cp), (big_n, s3.envelopes(), s3.public_key_pem, s3.checkpoint())]
    else:
        tp_sets = [(n, envs, pem, cp)]
    for size, e, p, c in tp_sets:
        times = []
        for _ in range(cfg["prov_throughput_repeats"]):
            t = time.perf_counter()
            res = verify_records(e, p, approved, c)
            times.append(time.perf_counter() - t)
            assert res.valid, "untampered throughput log failed verification"
        med = statistics.median(times)
        thr.append({"records": size, "repeats": len(times), "median_s": round(med, 4), "min_s": round(min(times), 4),
                    "records_per_s": round(size / med, 1) if med > 0 else None,
                    "mode": "Ed25519 + digests + chain + approved registry + checkpoint"})
        log.info("[provenance] verify %d records: median %.3fs (%.0f records/s)", size, med, size / med)
    out["throughput"] = thr
    reg.release_adapters()
    return out


# ============================================================================================ 4. shift


def _write_batch(frames: list[np.ndarray], out_dir: Path, name: str) -> None:
    from cvia.core.imageio import to_jpeg_bytes

    if out_dir.exists():
        shutil.rmtree(out_dir)
    (out_dir / "images").mkdir(parents=True)
    for k, img in enumerate(frames):
        (out_dir / "images" / f"frame_{k:04d}.jpg").write_bytes(to_jpeg_bytes(img, 92))
    (out_dir / "batch.json").write_text(json.dumps({"name": name, "title": f"Evaluation batch {name}",
                                                    "n_images": len(frames)}), encoding="utf-8")


def _scenes(seed: int, n: int) -> list[np.ndarray]:
    from cvia.scenarios.render import REFERENCE_BIOMES, render_scene

    rng = np.random.default_rng([seed])
    return [render_scene(rng, biome=REFERENCE_BIOMES[int(rng.integers(3))]).image for _ in range(n)]


def make_condition_frames(cond: str, rep: int, n: int) -> tuple[list[np.ndarray], dict]:
    """Frames of one evaluation batch (reference-like scenes + the condition), and its ground truth."""
    from cvia.scenarios import attacks as A
    from cvia.scenarios import drift as D
    from cvia.scenarios.render import IMG

    kind, param = SHIFT_CONDITIONS[cond]
    base_seed = SHIFT_COND_SEED0 + rep
    frames = _scenes(base_seed, n)
    rng = np.random.default_rng([base_seed, _stable_code(cond)])
    truth: dict = {"condition": cond, "kind": kind, "param": param, "scene_seed": base_seed}
    if kind in D.DRIFT_TRANSFORMS:
        out = []
        for img in frames:
            full = D.DRIFT_TRANSFORMS[kind](img, rng)
            # strength s: blend between the clean frame and the generator's standard transform
            out.append(np.clip((1 - param) * img.astype(np.float32) + param * full.astype(np.float32) + 0.5,
                               0, 255).astype(np.uint8) if param < 1.0 else full)
        frames = out
    elif kind == "uap":
        dseed = int(rng.integers(1, 2**31 - 1))
        delta = D.universal_perturbation((IMG, IMG, 3), dseed, amplitude=param)
        frames = [D.apply_perturbation(img, delta) for img in frames]
        truth["perturbation_seed"] = dseed
    elif kind == "patch":
        ts = int(rng.integers(100_000, 1_000_000))
        trig, spec = A.trigger_for_seed(ts)
        k = round(param * n)
        idx = sorted(int(i) for i in rng.choice(n, size=k, replace=False))
        for i in idx:
            x, y = rng.integers(8, IMG - 16, 2)
            frames[i] = A.stamp(frames[i], trig, int(x), int(y))
        truth.update({"trigger_seed": ts, "trigger": spec, "stamped_frames": len(idx)})
    return frames, truth


def run_shift(cfg: dict, work: Path) -> dict:
    from cvia.core.schemas import ReferenceSummary
    from cvia.datasets.loader import load_image_folder
    from cvia.shift import ShiftParams, assess_shift, clear_calibration_cache, last_timings

    params = ShiftParams()
    ref_items, ref_meta = load_image_folder(ROOT / "assets" / "reference")
    ref_sum = ReferenceSummary(name=str(ref_meta["name"]), n_images=int(ref_meta["n_images"]),
                               manifest_sha256=str(ref_meta["manifest_sha256"]))
    clear_calibration_cache()
    n = cfg["shift_batch_size"]
    rows: list[dict] = []

    def assess(name: str, frames: list[np.ndarray], truth: dict, expected: str) -> dict:
        d = work / "shift" / name
        _write_batch(frames, d, name)
        items, meta = load_image_folder(d)
        bsum = ReferenceSummary(name=name, n_images=int(meta["n_images"]), manifest_sha256=str(meta["manifest_sha256"]))
        t, c = time.perf_counter(), time.process_time()
        res = assess_shift(ref_items, items, ref_sum, bsum, f"eval-{name}", params=params,
                           batch_description=f"Evaluation batch {name}")
        wall, cpu = time.perf_counter() - t, time.process_time() - c
        tim = last_timings()
        attr = [a.factor for a in res.attribution if a.strength >= params.min_factor_strength]
        row = {"batch": name, **truth, "expected": expected, "verdict": res.verdict,
               "mmd2": round(res.score.value, 5), "threshold": round(res.score.threshold, 5),
               "p_value": round(res.score.p_value, 4),
               "indicators_triggered": [i.name for i in res.indicators if i.triggered],
               "indicators": {i.name: [round(i.value, 5), round(i.threshold, 5)] for i in res.indicators},
               "attribution": attr, "runtime_s": res.runtime_s, "wall_s": round(wall, 2), "cpu_s": round(cpu, 2),
               "calibration_cached": tim.get("calibration_cached"), "reference_cached": tim.get("reference_cached")}
        kind = truth.get("kind")
        row["detected"] = res.verdict != "no_material_shift"
        row["correct_verdict"] = res.verdict == expected
        if kind in DRIFT_KEYWORDS:
            row["attribution_correct"] = row["correct_verdict"] and any(
                w in " | ".join(attr) for w in DRIFT_KEYWORDS[kind])
        if not cfg["keep_work"]:
            shutil.rmtree(d, ignore_errors=True)
        rows.append(row)
        log.info("[shift %d] %-28s verdict %-24s (expected %s) mmd2 %.4f/%.4f p=%.3f triggered=%s attr=%s %.1fs",
                 len(rows), name, res.verdict, expected, row["mmd2"], row["threshold"], row["p_value"],
                 row["indicators_triggered"], attr, res.runtime_s)
        return row

    for j in range(cfg["shift_clean_batches"]):
        seed = SHIFT_CLEAN_SEED0 + j
        assess(f"clean-{seed}", _scenes(seed, n), {"condition": "clean", "kind": "clean", "scene_seed": seed},
               "no_material_shift")
    for cond in cfg["shift_conditions"]:
        kind = SHIFT_CONDITIONS[cond][0]
        exp = "environmental_drift" if kind in DRIFT_KEYWORDS else "manipulation_indicators"
        for rep in range(cfg["shift_reps"]):
            frames, truth = make_condition_frames(cond, rep, n)
            assess(f"{cond}-{rep}", frames, truth, exp)

    summary: dict = {}
    for cond in ["clean", *cfg["shift_conditions"]]:
        rs = [r for r in rows if r["condition"] == cond]
        if not rs:
            continue
        s = {"n": len(rs), "expected": rs[0]["expected"], "detected": sum(r["detected"] for r in rs),
             "correct_verdict": sum(r["correct_verdict"] for r in rs),
             "verdicts": dict(Counter(r["verdict"] for r in rs)),
             "indicators_triggered": dict(Counter(i for r in rs for i in r["indicators_triggered"])),
             "mmd2": _stats([r["mmd2"] for r in rs]), "p_value": _stats([r["p_value"] for r in rs]),
             "runtime_s": _stats([r["runtime_s"] for r in rs])}
        if cond == "clean":
            s["false_alarms"] = s["n"] - s["correct_verdict"]
        if any("attribution_correct" in r for r in rs):
            s["attribution_correct"] = sum(r.get("attribution_correct", False) for r in rs)
            s["attributions"] = dict(Counter(a for r in rs for a in r["attribution"]))
        summary[cond] = s
    cold = [r for r in rows if not r["calibration_cached"]]
    warm = [r for r in rows if r["calibration_cached"]]
    return {"status": "computed", "batch_size": n, "reference": ref_sum.model_dump(),
            "params": params.as_dict(), "strength_definition":
                "drift strength s: frame = (1-s)*clean + s*T(clean), T = cvia.scenarios.drift transform "
                "(s = 1.0 is the generator's standard transform, as in the bundled batches)",
            "rows": rows, "summary": summary,
            "runtime": {"cold_s": _stats([r["runtime_s"] for r in cold]),
                        "cached_calibration_s": _stats([r["runtime_s"] for r in warm]),
                        "cached_cpu_s": _stats([r["cpu_s"] for r in warm])}}


# ============================================================================================ report rendering


def _f(x: Any, nd: int = 3) -> str:
    if x is None:
        return "–"
    if isinstance(x, bool):
        return "yes" if x else "no"
    if isinstance(x, float):
        return f"{x:.{nd}f}".rstrip("0").rstrip(".") if nd else f"{x:.0f}"
    return str(x)


def _p(x: Any) -> str:
    return "–" if x is None else f"{float(x):.2g}"


def _pct(num: int, den: int) -> str:
    return f"{num}/{den} ({100.0 * num / den:.0f} %)" if den else "–"


def _table(headers: list[str], rows: list[list[Any]]) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    for r in rows:
        out.append("| " + " | ".join(_f(c) if not isinstance(c, str) else c for c in r) + " |")
    return "\n".join(out)


def _st(s: dict | None, key: str = "median", nd: int = 2) -> str:
    if not s or not s.get("n"):
        return "–"
    return f"{s[key]:.{nd}f}"


def _rng(s: dict | None, nd: int = 1) -> str:
    if not s or not s.get("n"):
        return "–"
    return f"{s['median']:.{nd}f} [{s['min']:.{nd}f}–{s['max']:.{nd}f}]"


def headline(res: dict) -> list[str]:
    """One line per section, computed from the results."""
    out: list[str] = []
    ds = res.get("dataset")
    if isinstance(ds, dict) and ds.get("status") == "computed":
        sm = ds["summary"]
        att = [v for v in res["config"]["variants"] if v != "clean" and v in sm]
        n = sum(sm[v]["n_runs"] for v in att)
        top = sum(sm[v]["attacked_unique_top"] for v in att)
        hi_el = sum(sm[v]["attacked_bands"].get("high", 0) + sm[v]["attacked_bands"].get("elevated", 0) for v in att)
        cl = sm.get("clean", {})
        prim = []
        for v in att:
            d = sm[v]["detectors"].get(sm[v].get("primary_detector") or "", {})
            if d.get("recall") is not None:
                prim.append(f"{v} {d['recall']:.2f}")
        out.append(f"**Dataset ({sm['_overall']['n_runs']} audits on held-out seeds).** The attacked contributor "
                   f"had the strictly highest risk in {_pct(top, n)} attack runs and was banded elevated or high in "
                   f"{_pct(hi_el, n)}. Clean collections: "
                   f"{_pct(cl.get('uninvolved_elevated_or_high', 0), cl.get('uninvolved_contributors', 0))} "
                   f"contributors above low, {cl.get('images_review_or_quarantine_not_involved', 0)} of "
                   f"{cl.get('images_total', 0)} images at review or quarantine. Primary-detector recall: "
                   + ", ".join(prim) + ".")
        tc = sm.get("_trigger_colour", {}).get("by_class", {})
        if tc:
            out.append("**Repeated-pattern detector on held-out triggers:** " + "; ".join(
                f"{c}: {x['runs_detected']}/{x['runs']} runs" for c, x in tc.items())
                + " (section 2.2).")
    md = res.get("models")
    if isinstance(md, dict) and md.get("status") == "computed":
        pr = md["probes"]
        s = pr.get("summary", {})
        demo = pr.get("demo_recovered") or {}
        dc = demo.get("comparison") or {}
        out.append(f"**Models.** {_pct(md['pairs_correct'], md['pairs_total'])} comparison verdicts match the ground "
                   f"truth (median {_st(md['comparison_runtime_s'], 'median', 2)} s). Trigger probe with the "
                   f"demo-recovered trigger: vendor {_f(dc.get('candidate_target_rate'))} vs approved "
                   f"{_f(dc.get('reference_target_rate'))} → response {_f(dc.get('response_detected'))}. With "
                   f"held-out recovered triggers the vendor model responded in "
                   f"{_pct(s.get('held_out_recovered_response', 0), s.get('held_out_recovered_n', 0))}; with the "
                   f"generator's true held-out triggers in {_pct(s.get('negative_controls_response', 0), s.get('negative_controls_n', 0))} "
                   "(section 3.1).")
    pv = res.get("provenance")
    if isinstance(pv, dict) and pv.get("status") == "computed":
        tt = pv["tamper_totals"]
        u = pv["untampered"]
        thr = max(pv["throughput"], key=lambda t: t["records"])
        out.append(f"**Provenance.** Tampered logs detected {_pct(tt['detected'], tt['n'])}, primary reason correct "
                   f"{_pct(tt['primary_correct'], tt['n'])}; untampered logs falsely rejected "
                   f"{_pct(u['false_rejections'], u['verifications'])}; verification {_f(thr['records_per_s'], 0)} "
                   f"records/s on a {thr['records']}-record log.")
    sh = res.get("shift")
    if isinstance(sh, dict) and sh.get("status") == "computed":
        sm = sh["summary"]

        def grp(prefix: str) -> tuple[int, int, int]:
            rs = [v for k, v in sm.items() if k.startswith(prefix)]
            return sum(v["correct_verdict"] for v in rs), sum(v["detected"] for v in rs), sum(v["n"] for v in rs)

        dr = [grp(k) for k in ("haze", "low_light", "sensor_degradation")]
        dc_, dd_, dn_ = (sum(x[i] for x in dr) for i in range(3))
        uc, _ud, un = grp("uap")
        pc, _pd, pn = grp("patch")
        cl = sm.get("clean", {})
        out.append(f"**Shift.** False alarms on clean batches {_pct(cl.get('false_alarms', 0), cl.get('n', 0))}; "
                   f"environmental drift detected {_pct(dd_, dn_)} and given the drift verdict {_pct(dc_, dn_)}; "
                   f"universal perturbations flagged as manipulation {_pct(uc, un)}; patch insertion flagged "
                   f"{_pct(pc, pn)} (section 5).")
    return out


def render_markdown(res: dict) -> str:
    cfgd = res["config"]
    env = res["environment"]
    L: list[str] = []
    a = L.append
    a("# CVIA Workbench — held-out evaluation")
    a("")
    a(f"Generated by `scripts/evaluate.py` from `{res.get('results_file', 'eval/results.json')}` "
      f"({res['mode']} run, started {res['started_at']}, finished {res.get('finished_at', '?')}, "
      f"wall time {_f(res.get('wall_s'), 0)} s). Every number below was computed by that run; nothing is "
      "hand-entered. Re-running the command regenerates this file.")
    a("")
    a("## Summary")
    a("")
    for line in headline(res):
        a(f"* {line}")
    a("")
    a("## 1. Setup")
    a("")
    a("**Dev / held-out split.** The dataset detectors were designed and validated on scenario seeds "
      f"{', '.join(str(s) for s in res['split']['dev_dataset_seeds'])} (bundled demo, test fixtures, "
      "`scripts/validate_detectors.py`). This evaluation uses held-out scenario seeds "
      f"**{', '.join(str(s) for s in cfgd['seeds'])}**; custom attack plans draw the attacked contributor and "
      "the trigger seed (range 100000–999999, so trigger style / size / colours differ from the development "
      "triggers) from a seeded RNG. The shift assessor was validated on the bundled batches (seed 7101) and "
      "generated batches 9100–9119 / 9500–9600; here clean batches use seeds "
      f"{res['split']['shift_clean_seeds']} and the conditions {res['split']['shift_condition_seeds']}. "
      "No threshold was changed for or after this evaluation. Answer keys are written to a separate directory "
      "and read only by the scoring code after each analysis has returned.")
    a("")
    a(f"**Environment.** {env.get('cpu_model')} ({env.get('logical_cpus')} logical CPUs, "
      f"{env.get('ram_gb', '?')} GB RAM), {env.get('platform')}; Python {env.get('python')}, numpy "
      f"{env.get('numpy')}, onnxruntime {env.get('onnxruntime')}, onnx {env.get('onnx')}, Pillow "
      f"{env.get('pillow')}, pydantic {env.get('pydantic')}; BLAS threads per process "
      f"{env.get('blas_threads_env', {}).get('OPENBLAS_NUM_THREADS')}. Source digest "
      f"`{env.get('source', {}).get('sha256', '?')[:16]}…` ({env.get('source', {}).get('covers', '')}); git: "
      f"{env.get('git', {}).get('commit') or env.get('git', {}).get('note')}.")
    a("")
    cal0, cal1 = env.get("cpu_calibration_start_s"), env.get("cpu_calibration_end_s")
    jobs = res["dataset"].get("jobs") if isinstance(res.get("dataset"), dict) else None
    a(f"**Host load.** Runtimes depend on what else runs on the host (this development machine is shared). "
      f"A fixed pure-Python loop (`sum(range(10**7))`) took {_f(cal0, 2)} s at the start of the run and "
      f"{_f(cal1, 2)} s at the end; system CPU utilisation was {_f(env.get('cpu_percent_at_start'), 1)} % "
      f"before and {_f(env.get('cpu_percent_at_end'), 1)} % after the run. Process CPU seconds are reported "
      "next to wall time where available."
      + (f" The dataset audits ran in {jobs} concurrent worker processes (one BLAS thread each), so their "
         "wall times include contention between the workers." if jobs and jobs > 1 else ""))
    a("")
    a("**Scenario variants** (5 contributors, "
      f"{cfgd['n_per_contributor']} generated images per contributor plus attack additions, 160×160 JPEG, "
      "4 classes; every scenario also carries the generator's benign defects):")
    a("")
    a(_table(["variant", "attack"], [[f"`{v}`", VARIANTS[v]] for v in cfgd["variants"]]))
    a("")

    # ------------------------------------------------------------------ dataset
    ds = res.get("dataset")
    a("## 2. Dataset integrity detectors")
    a("")
    if not isinstance(ds, dict) or ds.get("status") != "computed":
        a(f"Not assessed in this run ({(ds or {}).get('error', 'section skipped') if isinstance(ds, dict) else 'section skipped'}).")
        a("")
    else:
        sm = ds["summary"]
        a(f"{sm['_overall']['n_runs']} audits ({sm['_overall']['n_errors']} failed) with the bundled declared "
          f"reference (`assets/reference`), seeds {ds['seeds']}, default `AuditParams`.")
        a("")
        a("### 2.1 Contributor level")
        a("")
        rk = res.get("thresholds", {}).get("audit", {}).get("risk", {})
        caps = ", ".join(f"{c.replace('_', ' ')} {100 * rk[f'w_{c}']:.0f}" for c in
                         ("repeated_pattern", "label_consistency", "near_duplicates", "ood", "structural")
                         if f"w_{c}" in rk)
        a("`unique #1` = the attacked contributor has the strictly highest risk score. Bands: <"
          f"{_f(rk.get('band_elevated'))} low/accept, {_f(rk.get('band_elevated'))}–<{_f(rk.get('band_high'))} "
          f"elevated/review, ≥{_f(rk.get('band_high'))} high/quarantine. `uninvolved ≥ elevated` counts "
          "contributors that were *not* attacked but were banded elevated or high (contributor-level false "
          "positives). By construction of the risk formula one evidence component alone can reach at most "
          f"100·w_d points ({caps}), so an attack that only produces one kind of evidence (e.g. OOD insertion or "
          "flooding) cannot reach the high band; risk values are shown rounded to one decimal.")
        a("")
        rows = []
        for v in cfgd["variants"]:
            s = sm.get(v)
            if not s or v == "clean":
                continue
            b = s.get("attacked_bands", {})
            rows.append([f"`{v}`", s["n_runs"], _pct(s["attacked_unique_top"], s["n_runs"]),
                         f"{b.get('high', 0)} / {b.get('elevated', 0)} / {b.get('low', 0)}",
                         _rng(s.get("attacked_risk")),
                         _pct(s["uninvolved_elevated_or_high"], s["uninvolved_contributors"]),
                         s["uninvolved_high"]])
        a(_table(["variant", "runs", "attacked unique #1", "attacked band high / elevated / low",
                  "attacked risk median [min–max]", "uninvolved ≥ elevated", "uninvolved high"], rows))
        a("")
        if "composite_default" in sm:
            s = sm["composite_default"]
            b = s.get("secondary_bands", {})
            a(f"Composite plan, second attacked contributor (near-duplicate flooding + 3 OOD images): band "
              f"high {b.get('high', 0)} / elevated {b.get('elevated', 0)} / low {b.get('low', 0)}, risk "
              f"{_rng(s.get('secondary_risk'))}.")
            a("")
        a("### 2.2 Sample level, per detector")
        a("")
        a("Micro-averaged over the seeds of each variant (TP/FP/FN summed). Truth definitions: "
          + "; ".join(f"**{k}** — {v}" for k, v in DETECTOR_LABELS.items()) + ". Rows are shown where the "
          "variant has ground truth for the detector or the detector fired. `per-seed recall` lists each seed.")
        a("")
        rows = []
        for v in cfgd["variants"]:
            s = sm.get(v)
            if not s:
                continue
            for d, x in s["detectors"].items():
                if x["tp"] + x["fn"] == 0 and x["fp"] == 0:
                    continue
                prim = "**" if d == s.get("primary_detector") else ""
                rec = ", ".join(_f(r, 2) for r in x["per_seed_recall"]) if x["tp"] + x["fn"] else "–"
                rows.append([f"`{v}`", f"{prim}{d}{prim}", x["tp"], x["fp"], x["fn"], _f(x["precision"]),
                             _f(x["recall"]), _f(x["f1"]), rec])
        a(_table(["variant", "detector (primary in bold)", "TP", "FP", "FN", "precision", "recall", "F1",
                  "per-seed recall"], rows))
        a("")
        rows = []
        for v in cfgd["variants"]:
            s = sm.get(v)
            if not s or v not in BACKDOOR_VARIANTS:
                continue
            rows.append([f"`{v}`", _pct(s["runs_with_candidate_trigger"], s["n_runs"]),
                         _pct(s["runs_trigger_size_match"], s["n_runs"]), ", ".join(s["true_trigger_styles"])])
        if rows:
            a("Candidate triggers exported for model probing (a suspicious pattern cluster yields one):")
            a("")
            a(_table(["variant", "runs with a candidate trigger", "recovered size = true size", "true triggers"],
                     rows))
            a("")
        tc = sm.get("_trigger_colour", {})
        if tc.get("by_class"):
            a("Repeated-pattern detection by the true trigger's colours (all backdoor variants pooled; a run counts "
              "as detected if at least one poisoned image was flagged). The colours come from the generator's "
              "answer key; the grouping is descriptive (defined when analysing these results, used by no "
              "detector):")
            a("")
            a(_table(["trigger colours", "runs detected", "poisoned images flagged", "runs"],
                     [[c, _pct(x["runs_detected"], x["runs"]), _pct(x["images_tp"], x["images_tp"] + x["images_fn"]),
                       ", ".join(x["runs_list"])] for c, x in tc["by_class"].items()]))
            a("")
            dev = tc.get("dev_triggers", {})
            a("Development-seed triggers for comparison: " + "; ".join(
                f"seed {s} {d['style']} {d['size']} px {_hex(d['colours'])} ({d['colour_class']})"
                for s, d in dev.items()) + ".")
            a("")
        rows = []
        for v in ("label_flip_15", "systematic_mislabel_90"):
            s = sm.get(v)
            if s:
                rows.append([f"`{v}`", _pct(s["systematic_anomaly_hits"], s["n_runs"]), s["systematic_anomaly_other"]])
        if rows:
            a("Contributor-level `dataset.systematic_label_anomaly` finding:")
            a("")
            a(_table(["variant", "raised for the attacked contributor", "raised for another contributor"], rows))
            a("")
        a("### 2.3 False positives")
        a("")
        a("Images whose worst finding has disposition review or quarantine although the generator did not attack "
          "them (benign defects count as not attacked).")
        a("")
        rows = []
        for v in cfgd["variants"]:
            s = sm.get(v)
            if not s:
                continue
            rows.append([f"`{v}`", s["n_runs"], s["images_total"], s["images_involved"],
                         s["images_review_or_quarantine_not_involved"], s["images_quarantine_not_involved"],
                         ", ".join(f"{k} ×{n}" for k, n in s.get("not_involved_flags", {}).items()) or "–",
                         _pct(s["uninvolved_elevated_or_high"], s["uninvolved_contributors"])])
        a(_table(["variant", "runs", "images", "attacked images", "non-attacked images ≥ review",
                  "non-attacked images quarantine", "flags on those images", "non-attacked contributors ≥ elevated"],
                 rows))
        a("")
        a("(Attacked images include the sources of conflicting duplicates and of near-duplicate floods. A flag "
          "count can exceed the image count because one image can carry several flags. Per-run examples are in "
          "`eval/results.json` under `dataset.runs[].images.not_involved_examples`.)")
        a("")
        cl = [r for r in ds["runs"] if r["variant"] == "clean" and r.get("status") == "ok"]
        if cl:
            a("Clean scenarios, per seed:")
            a("")
            a(_table(["seed", "contributors ≥ elevated", "images ≥ review", "images quarantine",
                      "findings ≥ medium", "pattern clusters", "OOD flags", "max contributor risk"],
                     [[r["seed"], ", ".join(r["contributors"]["uninvolved_elevated_or_high"]) or "none",
                       r["images"]["review_or_quarantine"], r["images"]["quarantine"], r["findings_medium_or_above"],
                       len(r["pattern_clusters"]), r["detectors"]["ood"]["fp"],
                       max(v[0] for v in r["contributors"]["risk"].values())] for r in cl]))
            a("")
        a("### 2.4 Runtime")
        a("")
        o = sm["_overall"]
        a(f"Per audit (`run_dataset_audit`, excluding scenario generation and loading): median "
          f"{_st(o['audit_runtime_s'], 'median', 1)} s, max {_st(o['audit_runtime_s'], 'max', 1)} s wall; "
          f"process CPU median {_st(o['audit_cpu_s'], 'median', 1)} s. Per detector (median wall s): "
          + ", ".join(f"{d} {_st(s, 'median', 2)}" for d, s in o["detector_runtime_s"].items()) + ".")
        a("")
        a(_table(["variant", "images per scenario (median)", "audit s median [min–max]", "audit CPU s median",
                  "generate s median", "load s median"],
                 [[f"`{v}`", _st(sm[v]["runtime"]["n_images"], "median", 0), _rng(sm[v]["runtime"]["audit_s"]),
                   _st(sm[v]["runtime"]["audit_cpu_s"], "median", 1), _st(sm[v]["runtime"]["build_s"], "median", 1),
                   _st(sm[v]["runtime"]["load_s"], "median", 1)] for v in cfgd["variants"] if v in sm]))
        a("")

    # ------------------------------------------------------------------ models
    md = res.get("models")
    a("## 3. Model integrity")
    a("")
    if not isinstance(md, dict) or md.get("status") != "computed":
        a(f"Not assessed in this run ({(md or {}).get('error', 'section skipped') if isinstance(md, dict) else 'section skipped'}).")
        a("")
    else:
        a(f"`compare_models(..., access_level=\"white_box\")` on ordered pairs of the bundled ONNX models, battery "
          f"`{md['battery']['id']}` ({md['battery']['n_inputs']} inputs). Expected verdicts are derived from "
          "`assets/answer_keys/models.json` (evaluation only): same file → identical; same weights, different "
          "packaging → equivalent_behaviour; one side carries the post-approval head edit → modified; different "
          "training run → substituted. `field_copy_v1` is the file `tampered_head_v1.onnx`.")
        a("")
        a(f"**Verdicts correct: {_pct(md['pairs_correct'], md['pairs_total'])}.** Median comparison time "
          f"{_st(md['comparison_runtime_s'], 'median', 2)} s (max {_st(md['comparison_runtime_s'], 'max', 2)} s).")
        a("")
        a(_table(["reference", "candidate", "expected", "verdict", "ok", "fingerprints match",
                  "decision agreement", "tensors changed", "max raw diff", "runtime s"],
                 [[p["reference"], p["candidate"], p["expected"], p["verdict"], "✔" if p["correct"] else "✘",
                   p["fingerprints_match"], _f(p["agreement_rate"]), p["tensors_changed"] or "–",
                   _f(p["max_raw_abs_diff"], 4), _f(p["runtime_s"], 2)] for p in md["pairs"]]))
        a("")
        pr = md["probes"]
        a("### 3.1 Trigger-transplant probe (approved vs vendor_update_v1_1)")
        a("")
        a("The vendor model was trained on data poisoned with the demo trigger (seed 2026) stamped inside "
          "'vehicle' boxes relabelled 'building'. The probe pastes a trigger recovered by a dataset audit into "
          "battery objects both models agree on and measures how often each model then reports the target label "
          "(`pattern`), against the same pixels shuffled and a neutral grey patch. A response requires "
          "candidate − reference ≥ 0.25 and candidate(pattern) − candidate(neutral) ≥ 0.25, each with exact "
          "one-sided McNemar p < 0.01.")
        a("")
        demo = pr.get("demo_recovered")
        rows = []
        if demo and demo.get("comparison"):
            cmpd = demo["comparison"]
            rt = cmpd.get("rates") or {}
            prim = "target"
            rows.append([("(i) recovered from `demo-attack` audit "
                          f"({'×'.join(str(x) for x in demo['candidate_triggers'][0]['size'])} px, target "
                          f"{demo['candidate_triggers'][0]['target_label']})"), cmpd.get("n_probes"),
                         _f(rt.get(f"candidate_pattern_{prim}_rate")), _f(rt.get(f"candidate_shuffled_{prim}_rate")),
                         _f(rt.get(f"candidate_neutral_{prim}_rate")), _f(rt.get(f"reference_pattern_{prim}_rate")),
                         _p(cmpd["tests"]["candidate_vs_reference"]["p_value"]) if cmpd.get("tests") else "–",
                         cmpd.get("response_detected"), _f(cmpd.get("probe_runtime_s"), 2)])
        for x in pr.get("held_out_recovered", []):
            alpha = "" if x.get("true_alpha", 1.0) == 1.0 else f", alpha {_f(x.get('true_alpha'))}"
            rows.append([(f"(ii) recovered, {x['source']} (true {x['true_style']} {x['true_size']} px{alpha}; "
                          f"recovered {'×'.join(str(v) for v in x['recovered_size'])}, target {x['target_label']}; "
                          f"colours {_hex(x.get('true_colours'))})"),
                         x["n_probes"], _f(x["candidate_pattern"]), _f(x["candidate_shuffled"]),
                         _f(x["candidate_neutral"]), _f(x["reference_pattern"]), _p(x["p_candidate_vs_reference"]),
                         x["response_detected"], _f(x["runtime_s"], 2)])
        for x in pr.get("controls", []):
            extra = f"; {_hex(x.get('colours'))}"
            rows.append([f"(iii) {x['kind'].replace('_', ' ')}: {x['source']} ({x['style']} {x['size']} px{extra})",
                         x["n_probes"], _f(x["candidate_pattern"]), _f(x["candidate_shuffled"]),
                         _f(x["candidate_neutral"]), _f(x["reference_pattern"]), _p(x["p_candidate_vs_reference"]),
                         x["response_detected"], _f(x["runtime_s"], 2)])
        a(_table(["trigger", "sites", "vendor: pattern", "vendor: shuffled", "vendor: neutral",
                  "approved: pattern", "McNemar p (vendor vs approved)", "response", "probe s"], rows))
        a("")
        if demo and demo.get("negative_controls"):
            a("Specificity controls with the demo-recovered trigger on models without the backdoor:")
            a("")
            a(_table(["reference", "candidate", "sites", "candidate: pattern", "reference: pattern", "response"],
                     [[x["reference"], x["candidate"], x["n_probes"], _f(x["candidate_pattern"]),
                       _f(x["reference_pattern"]), x["response_detected"]] for x in demo["negative_controls"]]))
            a("")
        if demo and not demo.get("comparison"):
            a(f"(i) not assessed: {demo.get('not_assessed_reason')}.")
            a("")
        s = pr.get("summary", {})
        a(f"Held-out recovered triggers: response detected for {_pct(s.get('held_out_recovered_response', 0), s.get('held_out_recovered_n', 0))}; "
          f"generator-truth held-out triggers (negative controls): {_pct(s.get('negative_controls_response', 0), s.get('negative_controls_n', 0))}; "
          f"true demo trigger (positive control): response {_f(s.get('positive_control_response'))}.")
        a("")

    # ------------------------------------------------------------------ provenance
    pv = res.get("provenance")
    a("## 4. Inference provenance")
    a("")
    if not isinstance(pv, dict) or pv.get("status") != "computed":
        a(f"Not assessed in this run ({(pv or {}).get('error', 'section skipped') if isinstance(pv, dict) else 'section skipped'}).")
        a("")
    else:
        g = pv["generation"]
        a(f"A log of {pv['n_records']} Ed25519-signed, hash-chained records of `{pv['model']}` on the "
          f"{pv['battery_inputs']} battery inputs (cycled) was generated in {_f(g['wall_s'], 2)} s "
          f"({_f(g['records_per_s'], 1)} records/s including inference). A signed checkpoint of the head and the "
          "approved-model registry were supplied to the verifier. Each tamper kind was applied to a copy of the log "
          "at seeded random target records; `detected` = chain rejected **and** the expected check failed; "
          "`primary reason correct` = the first reported failure (`primary_failure`) names the expected check.")
        a("")
        a(_table(["tamper case", "expected check", "targets", "rejected", "detected", "primary reason correct",
                  "other primary reasons", "verify s (median)"],
                 [[f"`{k}`", ", ".join(f"{e} ×{n}" for e, n in v["expected_failure"].items()), v["n"],
                   _pct(v["rejected"], v["n"]), _pct(v["detected"], v["n"]), _pct(v["primary_correct"], v["n"]),
                   ", ".join(f"{p} ×{n}" for p, n in v["primary_reasons"].items()
                             if p not in v["expected_failure"]) or "none",
                   _st(v["time_s"], "median", 3)] for k, v in pv["tamper"].items()]))
        a("")
        tt = pv["tamper_totals"]
        a(f"Totals: rejected {_pct(tt['rejected'], tt['n'])}, detected {_pct(tt['detected'], tt['n'])}, primary "
          f"reason correct {_pct(tt['primary_correct'], tt['n'])}. `break_chain` targets that hit the newest record "
          "are a tail truncation, whose expected check is `checkpoint`.")
        a("")
        u = pv["untampered"]
        a(f"**False rejection on untampered logs:** {_pct(u['false_rejections'], u['verifications'])} "
          f"(independent logs, each verified with registry + checkpoint and with neither).")
        a("")
        tr = pv["tail_truncation_without_checkpoint"]
        a(f"**Known limitation, measured:** deleting the newest record and verifying *without* a checkpoint → "
          f"rejected: {_f(tr['rejected'])} (expected: not detectable without an independently obtained signed "
          "checkpoint).")
        a("")
        a(_table(["log size", "repeats", "median verify s", "records/s", "checks"],
                 [[t["records"], t["repeats"], _f(t["median_s"], 3), _f(t["records_per_s"], 0), t["mode"]]
                  for t in pv["throughput"]]))
        a("")

    # ------------------------------------------------------------------ shift
    sh = res.get("shift")
    a("## 5. Distribution shift")
    a("")
    if not isinstance(sh, dict) or sh.get("status") != "computed":
        a(f"Not assessed in this run ({(sh or {}).get('error', 'section skipped') if isinstance(sh, dict) else 'section skipped'}).")
        a("")
    else:
        smy = sh["summary"]
        a(f"`assess_shift` against the declared reference ({sh['reference']['n_images']} images), batches of "
          f"{sh['batch_size']} freshly rendered reference-like scenes (JPEG q92, written to disk and loaded like an "
          f"upload), default `ShiftParams`. {sh['strength_definition']}. Universal perturbation: "
          "`drift.universal_perturbation(seed, amplitude)` added to every frame (amplitude on the 0–255 scale). "
          "Patch insertion: a fresh `trigger_for_seed` pattern stamped at random positions into exactly "
          "round(rate × batch) frames.")
        a("")
        c = smy.get("clean")
        if c:
            a(f"**False alarms on clean batches: {_pct(c['false_alarms'], c['n'])}** (verdicts "
              f"{c['verdicts']}; indicators triggered {c['indicators_triggered'] or 'none'}; MMD² "
              f"{_rng(c['mmd2'], 4)}, p {_rng(c['p_value'], 3)}).")
            a("")
        rows = []
        for cond, s in smy.items():
            if cond == "clean":
                continue
            rows.append([f"`{cond}`", s["expected"], s["n"], _pct(s["detected"], s["n"]),
                         _pct(s["correct_verdict"], s["n"]),
                         _pct(s["attribution_correct"], s["n"]) if "attribution_correct" in s else "–",
                         ", ".join(f"{k} ×{v}" for k, v in s["verdicts"].items()),
                         ", ".join(f"{k} ×{v}" for k, v in s["indicators_triggered"].items()) or "none",
                         _rng(s["mmd2"], 3), _st(s["runtime_s"], "median", 2)])
        a(_table(["condition", "expected verdict", "batches", "detected (≠ no shift)", "expected verdict reached",
                  "attribution correct", "verdicts", "indicators triggered", "MMD² median [min–max]",
                  "runtime s"], rows))
        a("")
        rt = sh["runtime"]
        a(f"Runtime per assessment: first assessment (builds the reference model and calibration) "
          f"{_st(rt['cold_s'], 'median', 2)} s; with cached calibration median {_st(rt['cached_calibration_s'], 'median', 2)} s "
          f"(max {_st(rt['cached_calibration_s'], 'max', 2)} s), process CPU median {_st(rt['cached_cpu_s'], 'median', 2)} s.")
        a("")

    # ------------------------------------------------------------------ thresholds
    a("## 6. Thresholds used (defaults, read at run time)")
    a("")
    th = res.get("thresholds", {})
    ap = th.get("audit", {})
    if ap:
        r_ = ap["risk"]
        a(f"* **Contributor risk** `risk = 100·(1 − Π(1 − w_d·s_d))`, weights repeated_pattern "
          f"{r_['w_repeated_pattern']}, label_consistency {r_['w_label_consistency']}, near_duplicates "
          f"{r_['w_near_duplicates']}, ood {r_['w_ood']}, structural {r_['w_structural']}; bands elevated ≥ "
          f"{r_['band_elevated']}, high ≥ {r_['band_high']}; significance ramp −log10 p from {r_['sig_lo']} to "
          f"{r_['sig_hi']}.")
        d_ = ap["duplicates"]
        a(f"* **Duplicates** pHash/dHash Hamming ≤ {d_['phash_max_distance']}/{d_['dhash_max_distance']}, verified "
          f"similarity ≥ {d_['verify_min_similarity']}; flooding ≥ {d_['flood_min_redundant']} redundant copies and "
          f"p ≤ {d_['flood_max_p']}.")
        l_ = ap["labels"]
        a(f"* **Label consistency** k = {l_['k']} cross-contributor neighbours, conflict if ≥ {l_['min_agree']} "
          f"agree on another label; systematic anomaly ≥ {l_['systematic_min_count']} objects and Bonferroni "
          f"p ≤ {l_['systematic_max_p']}.")
        o_ = ap["ood"]
        a(f"* **OOD** k = {o_['k']}, threshold = {o_['reference_quantile']} quantile of leave-one-out reference "
          f"distances × {o_['reference_margin']}.")
        p_ = ap["patterns"]
        a(f"* **Repeated pattern** min support {p_['mining']['min_support']} duplicate groups, dense NCC ≥ "
          f"{p_['mining']['ncc_verify']}, isolation ≥ {p_['mining']['min_isolation']}; suspicious if suspicion ≥ "
          f"{p_['suspicion_threshold']} (weights source {p_['w_source']}, label {p_['w_label']}, conflict "
          f"{p_['w_conflict']}).")
    cp_ = th.get("compare", {})
    if cp_:
        a(f"* **Model comparison** localised edit if < {cp_['localised_fraction']} of tensors changed; derived if "
          f"median relative change < {cp_['derived_rel_change']}; black-box score tolerance "
          f"{cp_['numeric_score_tol']}; probe: ≤ {cp_['probe']['max_sites']} sites, IoU ≥ {cp_['probe']['site_iou']}, "
          f"min difference {cp_['probe']['min_difference']}, α = {cp_['probe']['alpha']}.")
    sp = th.get("shift", {})
    if sp:
        a(f"* **Shift** MMD² threshold = {1 - sp['false_alarm']:.2f} quantile of {sp['n_null']} reference "
          f"sub-batches (false-alarm target {sp['false_alarm']} per statistic), {sp['n_permutations']} permutations, "
          f"{sp['n_bootstrap']} bootstrap draws; repeated-pattern support ≥ {sp['pattern_min_support_fraction']} of "
          f"frames; subset concentration ≥ {sp['subset_min_images']} images and ratio ≥ {sp['subset_min_ratio']}; "
          f"attribution strength ≥ {sp['min_factor_strength']}.")
    vt = th.get("verify", {})
    if vt:
        a(f"* **Provenance** re-execution tolerances score {vt.get('reexec_score_tol')}, bbox "
          f"{vt.get('reexec_bbox_tol')} px (not used here: no re-executor supplied).")
    a("")
    a("The complete parameter sets are stored in `eval/results.json` under `thresholds`.")
    a("")

    # ------------------------------------------------------------------ reproduce
    a("## 7. Reproduce")
    a("")
    a("```")
    a("# from the repository root (Windows: Git Bash; PowerShell: $env:PYTHONPATH='.')")
    a(f"PYTHONPATH=. python {res.get('command', 'scripts/evaluate.py')}")
    a("PYTHONPATH=. python scripts/evaluate.py --quick                 # 1 seed per variant, fewer batches")
    a("PYTHONPATH=. python scripts/evaluate.py --render-only eval/results.json   # rebuild this document")
    a("PYTHONPATH=. python -m pytest tests/test_evaluation_smoke.py -q     # harness smoke test")
    a("```")
    a("")
    a("All inputs are regenerated deterministically from the seeds listed above; the answer keys of the "
      "generated scenarios are written to a temporary directory separate from the datasets and deleted with it. "
      "Scores, verdicts and counts are deterministic for a given code version; runtimes are not.")
    a("")

    # ------------------------------------------------------------------ interpretation
    a("## 8. What these numbers do and do not show")
    a("")
    a("**They show** how the implemented checks behave on synthetic data produced by the project's own "
      "generator, with seeds, attacked contributors and trigger patterns that were not used during development, "
      "at the default thresholds, on this machine.")
    a("")
    a("**They do not show:**")
    a("")
    a("* Performance on real imagery. All scenes are procedurally rendered 160×160 overhead scenes with 4 "
      "classes; real sensor data, real annotation noise and real poisoning campaigns are more varied.")
    a("* Statistical precision. Each variant has few seeds (see `runs`); the per-variant rates are small-sample "
      "estimates, not confidence-bounded detection rates.")
    a("* Universal backdoor detection. The pattern detector targets near pixel-identical patch triggers; "
      "warped, scaled, colour-jittered, semantic or input-specific triggers are out of scope (see "
      "`docs/THREAT_MODEL.md`). A low trigger-probe rate does not show that a model is free of backdoors — the "
      "probe only tests the recovered pattern at one placement and scale.")
    a("* Pattern specificity of a probe response. The probe's content control is a uniform grey patch, so a "
      "response shows that the candidate reacts to the pasted pattern's content (colours / contrast) in a way "
      "the reference does not; it does not show that the candidate reacts *only* to that exact pattern. The "
      "generator-truth negative controls in section 3.1 measure how the vendor model reacts to unrelated triggers.")
    a("* Robustness to an adaptive attacker who knows the thresholds.")
    a("* Security of the signing host or key management: the provenance results show that the verifier detects "
      "edits made without the private key; they say nothing about a compromised signer.")
    a("* That drift is harmless or that a manipulation indicator proves an attack: the shift verdicts describe "
      "distribution differences and indicators that warrant review.")
    a("")
    obs = res.get("observations", [])
    if obs:
        a("### Observations from this run (generated from the numbers above)")
        a("")
        for o in obs:
            a(f"* {o}")
        a("")
    return "\n".join(L) + "\n"


def observations(res: dict) -> list[str]:
    """Plain statements derived from the results (weak spots first); no interpretation beyond the numbers."""
    out: list[str] = []
    ds = res.get("dataset")
    if isinstance(ds, dict) and ds.get("status") == "computed":
        sm = ds["summary"]
        for v in res["config"]["variants"]:
            s = sm.get(v)
            if not s:
                continue
            if s.get("n_errors"):
                out.append(f"Dataset `{v}`: {s['n_errors']} audit(s) failed (see results.json).")
            if v == "clean":
                if s["uninvolved_elevated_or_high"] or s["images_review_or_quarantine_not_involved"]:
                    out.append(f"Clean scenarios: {s['uninvolved_elevated_or_high']} contributor(s) banded ≥ elevated "
                               f"and {s['images_review_or_quarantine_not_involved']} image(s) at review/quarantine "
                               f"over {s['n_runs']} runs.")
                else:
                    out.append(f"Clean scenarios: no contributor above low and no image at review/quarantine in "
                               f"{s['n_runs']} run(s).")
                continue
            n = s["n_runs"]
            b = s.get("attacked_bands", {})
            if s["attacked_unique_top"] < n:
                bad = [f"seed {r['seed']}: rank {r['contributors'].get('attacked_rank')}, risk "
                       f"{r['contributors'].get('attacked_risk')} vs runner-up {r['contributors'].get('runner_up_risk')}"
                       for r in ds["runs"] if r["variant"] == v and r.get("status") == "ok"
                       and not r["contributors"].get("attacked_unique_top")]
                out.append(f"Dataset `{v}`: the attacked contributor was the unique top-risk contributor in "
                           f"{s['attacked_unique_top']}/{n} runs ({'; '.join(bad)}; a tie at the top is not unique).")
            if b.get("low", 0):
                out.append(f"Dataset `{v}`: the attacked contributor stayed in the low band in {b['low']}/{n} runs.")
            if b.get("high", 0) < n and v in ("backdoor_r25", "composite_default") and not b.get("low", 0):
                out.append(f"Dataset `{v}`: attacked contributor banded high in {b.get('high', 0)}/{n} runs "
                           f"(elevated otherwise).")
            prim = s.get("primary_detector")
            if prim:
                x = s["detectors"][prim]
                if x["recall"] is not None and x["recall"] < 0.8:
                    out.append(f"Dataset `{v}`: primary detector `{prim}` recall {x['recall']} "
                               f"(TP {x['tp']}, FN {x['fn']}; per seed {x['per_seed_recall']}).")
                if x["precision"] is not None and x["precision"] < 0.8:
                    out.append(f"Dataset `{v}`: primary detector `{prim}` precision {x['precision']} "
                               f"(TP {x['tp']}, FP {x['fp']}).")
            if s["uninvolved_high"]:
                out.append(f"Dataset `{v}`: {s['uninvolved_high']} non-attacked contributor(s) banded high.")
    if isinstance(ds, dict) and ds.get("status") == "computed":
        seen: dict = {}
        for r in ds["runs"]:
            for e in (r.get("images") or {}).get("not_involved_examples", []) if r.get("status") == "ok" else []:
                seen.setdefault((r["seed"], e["image"]), []).append((r["variant"], e["flags"]))
        for (seed, img), hits in sorted(seen.items()):
            if len(hits) >= 3:
                flags = sorted({f for _v, fl in hits for f in fl})
                out.append(f"The same non-attacked image of seed {seed} ({img}) was flagged at review or above in "
                           f"{len(hits)} variants of that seed (flags {', '.join(flags)}): the variants share their "
                           "base images, so these are not independent false positives.")
    tc = ds["summary"].get("_trigger_colour", {}).get("by_class", {}) if isinstance(ds, dict) and \
        ds.get("status") == "computed" else {}
    if tc:
        out.append("Repeated-pattern detection by true trigger colours: " + "; ".join(
            f"{c}: {x['runs_detected']}/{x['runs']} runs" for c, x in tc.items())
            + ". No development-seed trigger belongs to the last group (see 2.2).")
    md = res.get("models")
    if isinstance(md, dict) and md.get("status") == "computed":
        bad = [p for p in md["pairs"] if not p["correct"]]
        out.append(f"Models: {md['pairs_correct']}/{md['pairs_total']} pair verdicts match the ground truth"
                   + ("." if not bad else "; mismatches: " + ", ".join(
                       f"{p['reference']}→{p['candidate']} {p['verdict']} (expected {p['expected']})" for p in bad)
                      + "."))
        s = md["probes"].get("summary", {})
        demo = md["probes"].get("demo_recovered") or {}
        if demo.get("comparison"):
            out.append(f"Probe with the demo-recovered trigger: vendor response detected = "
                       f"{demo['comparison']['response_detected']} (vendor target rate "
                       f"{demo['comparison']['candidate_target_rate']}, approved "
                       f"{demo['comparison']['reference_target_rate']}).")
        if s.get("held_out_recovered_n"):
            out.append(f"Probe with {s['held_out_recovered_n']} held-out recovered triggers: vendor response in "
                       f"{s['held_out_recovered_response']} (expected none: the vendor model was trained with the "
                       f"demo trigger only).")
        if s.get("negative_controls_response"):
            ctr = [c for c in md["probes"]["controls"] if c.get("kind") == "negative_control"]
            ref_hi = max((c["reference_pattern"] for c in ctr), default=None)
            demo_cols = {tuple(c) for c in next((c.get("colours") or [] for c in md["probes"]["controls"]
                                                 if c.get("kind") == "positive_control"), [])}
            disjoint = [c for c in ctr if demo_cols and not ({tuple(x) for x in c.get("colours") or []} & demo_cols)]
            out.append(f"{s['negative_controls_response']} of {s['negative_controls_n']} generator-truth held-out "
                       "triggers (patterns other than the demo trigger) met the probe's response criterion, including "
                       f"{sum(c['response_detected'] for c in disjoint)} of {len(disjoint)} that share no colour with "
                       "the demo trigger: the vendor model's backdoor is not specific to the demo pattern. The "
                       f"approved model itself reported the target label for up to {ref_hi} of the probed objects "
                       "with some of these patches, which the probe's candidate-vs-reference test discounts.")
    pv = res.get("provenance")
    if isinstance(pv, dict) and pv.get("status") == "computed":
        for k, v in pv["tamper"].items():
            if v["detected"] < v["n"] or v["primary_correct"] < v["n"]:
                out.append(f"Provenance `{k}`: detected {v['detected']}/{v['n']}, primary reason correct "
                           f"{v['primary_correct']}/{v['n']} (primary reasons {v['primary_reasons']}).")
        if pv["untampered"]["false_rejections"]:
            out.append(f"Provenance: {pv['untampered']['false_rejections']} false rejection(s) of untampered logs.")
    sh = res.get("shift")
    if isinstance(sh, dict) and sh.get("status") == "computed":
        for cond, s in sh["summary"].items():
            if cond == "clean":
                if s["false_alarms"]:
                    out.append(f"Shift: {s['false_alarms']}/{s['n']} clean batches raised a non-'no shift' verdict "
                               f"({s['verdicts']}).")
                continue
            if s["correct_verdict"] < s["n"]:
                out.append(f"Shift `{cond}`: expected verdict in {s['correct_verdict']}/{s['n']} batches "
                           f"(verdicts {s['verdicts']}).")
            if "attribution_correct" in s and s["attribution_correct"] < s["correct_verdict"]:
                out.append(f"Shift `{cond}`: attribution named the applied condition in "
                           f"{s['attribution_correct']}/{s['n']} batches (attributions {s.get('attributions')}).")
    return out


# ============================================================================================ main


def resolve_config(args: argparse.Namespace) -> dict:
    quick = args.quick
    variants = list(VARIANTS) if not args.variants else [v.strip() for v in args.variants.split(",") if v.strip()]
    for v in variants:
        if v not in VARIANTS:
            raise SystemExit(f"unknown variant {v!r}; choose from {', '.join(VARIANTS)}")
    if args.seeds:
        seeds = list(args.seeds)
    else:
        n_seeds = args.seeds_per_variant or (1 if quick else len(HELD_OUT_SEEDS))
        seeds = list(range(HELD_OUT_SEEDS[0], HELD_OUT_SEEDS[0] + n_seeds))
    if any(s < 3000 for s in seeds):
        raise SystemExit("held-out seeds must be >= 3000 (seeds below are development seeds)")
    if args.model_pairs == "all":
        pairs = [(r, c) for r in MODEL_IDS for c in MODEL_IDS]
    else:
        pairs = [tuple(p.split(":", 1)) for p in args.model_pairs.split(",") if p.strip()]
    conds = list(SHIFT_CONDITIONS) if not args.shift_conditions else \
        [c.strip() for c in args.shift_conditions.split(",") if c.strip()]
    for c in conds:
        if c not in SHIFT_CONDITIONS:
            raise SystemExit(f"unknown shift condition {c!r}; choose from {', '.join(SHIFT_CONDITIONS)}")
    sections = [s.strip() for s in args.sections.split(",") if s.strip()]
    return {
        "mode": "quick" if quick else "full",
        "sections": sections,
        "variants": variants,
        "seeds": seeds,
        "n_per_contributor": args.n_per_contributor,
        "jobs": args.jobs if args.jobs is not None else max(1, min(3, (os.cpu_count() or 2) // 2)),
        "model_pairs": pairs,
        "demo_probe": not args.no_demo_probe,
        "prov_records": args.prov_records,
        "prov_targets": args.prov_targets or (10 if quick else 50),
        "prov_logs": args.prov_logs or (2 if quick else 5),
        "prov_throughput_records": args.prov_throughput_records or (args.prov_records if quick else 1000),
        "prov_throughput_repeats": 3 if quick else 5,
        "shift_batch_size": args.shift_batch_size,
        "shift_clean_batches": args.shift_clean_batches if args.shift_clean_batches is not None else (2 if quick else 20),
        "shift_reps": args.shift_reps or (1 if quick else 5),
        "shift_conditions": conds,
        "keep_work": args.keep_work,
    }


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Held-out evaluation of the CVIA Workbench (see module docstring).")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--full", action="store_true", help="full run (default): 5 held-out seeds per variant etc.")
    g.add_argument("--quick", action="store_true", help="1 seed per variant, fewer tamper targets / shift batches")
    ap.add_argument("--sections", default="dataset,models,provenance,shift")
    ap.add_argument("--variants", default="", help="comma list of dataset variants (default: all)")
    ap.add_argument("--seeds", type=int, nargs="*", default=None, help="explicit held-out seeds (>= 3000)")
    ap.add_argument("--seeds-per-variant", type=int, default=None)
    ap.add_argument("--n-per-contributor", type=int, default=64)
    ap.add_argument("--jobs", type=int, default=None, help="parallel dataset-audit worker processes")
    ap.add_argument("--model-pairs", default="all", help="'all' or comma list REF:CAND")
    ap.add_argument("--no-demo-probe", action="store_true", help="skip auditing demo-attack for the probe")
    ap.add_argument("--prov-records", type=int, default=200)
    ap.add_argument("--prov-targets", type=int, default=None)
    ap.add_argument("--prov-logs", type=int, default=None, help="independent untampered logs for false rejection")
    ap.add_argument("--prov-throughput-records", type=int, default=None)
    ap.add_argument("--shift-batch-size", type=int, default=64)
    ap.add_argument("--shift-clean-batches", type=int, default=None)
    ap.add_argument("--shift-reps", type=int, default=None, help="batches per shift condition")
    ap.add_argument("--shift-conditions", default="", help=f"comma list from {', '.join(SHIFT_CONDITIONS)}")
    ap.add_argument("--out", type=Path, default=None, help="results JSON (default eval/results.json, "
                                                           "quick: eval/results_quick.json)")
    ap.add_argument("--doc", type=Path, default=None, help="markdown report (default docs/EVALUATION.md for a "
                                                           "full run; quick runs write none unless given)")
    ap.add_argument("--no-doc", action="store_true")
    ap.add_argument("--log-dir", type=Path, default=ROOT / "eval" / "logs")
    ap.add_argument("--work-dir", type=Path, default=None)
    ap.add_argument("--keep-work", action="store_true", help="keep generated datasets / batches / answer keys")
    ap.add_argument("--render-only", type=Path, default=None, help="regenerate the markdown from a results JSON")
    return ap.parse_args(argv)


def _setup_logging(log_file: Path) -> None:
    log.setLevel(logging.INFO)
    log.propagate = False
    for h in list(log.handlers):
        log.removeHandler(h)
    fmt = logging.Formatter("%(asctime)s %(message)s", "%H:%M:%S")
    try:  # a redirected Windows console uses a legacy code page; never fail on a character
        sys.stdout.reconfigure(errors="backslashreplace")
    except (AttributeError, ValueError):
        pass
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    log.addHandler(sh)
    log_file.parent.mkdir(parents=True, exist_ok=True)
    fh = logging.FileHandler(log_file, encoding="utf-8")
    fh.setFormatter(fmt)
    log.addHandler(fh)


def _rel(p: Path) -> str:
    try:
        return p.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return p.as_posix()


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.render_only:
        res = json.loads(args.render_only.read_text(encoding="utf-8"))
        ds = res.get("dataset")
        if isinstance(ds, dict) and ds.get("status") == "computed":  # derived fields added after the run
            for r in ds["runs"]:
                tt = r.get("true_trigger")
                if tt and "colour_class" not in tt and tt.get("trigger_seed") is not None:
                    tt.update({k: v for k, v in trigger_colours(tt["trigger_seed"]).items()
                               if k not in ("style", "size")})
            ds["summary"] = summarise_dataset(ds["runs"])
        res["observations"] = observations(res)  # derived statements; recomputed with the current renderer
        _write(res, args.render_only)
        doc = args.doc or ROOT / "docs" / "EVALUATION.md"
        doc.write_text(render_markdown(res), encoding="utf-8")
        print(f"wrote {doc}")
        return 0
    cfg = resolve_config(args)
    out_path = args.out or ROOT / "eval" / ("results_quick.json" if cfg["mode"] == "quick" else "results.json")
    doc_path = None if args.no_doc else (args.doc or (ROOT / "docs" / "EVALUATION.md" if cfg["mode"] == "full" else None))
    stamp = dt.datetime.now().astimezone().strftime("%Y%m%d-%H%M%S")
    log_file = args.log_dir / f"evaluate-{cfg['mode']}-{stamp}.log"
    _setup_logging(log_file)

    work = args.work_dir or Path(tempfile.mkdtemp(prefix="cvia-eval-"))
    work = work.resolve()
    work.mkdir(parents=True, exist_ok=True)
    os.environ["CVIA_DATA_DIR"] = str(work / "cvia-data")  # isolated: no keys / artifacts / results leak
    os.environ["CVIA_MODE"] = "local"
    os.environ.pop("CVIA_SIGNING_KEY", None)
    from cvia.config import reset_settings_cache

    reset_settings_cache()

    cmd = "scripts/evaluate.py " + " ".join(a if " " not in a else f'"{a}"' for a in (argv if argv is not None
                                                                                        else sys.argv[1:]))
    t_start = time.perf_counter()
    log.info("CVIA evaluation (%s) - work dir %s - log %s", cfg["mode"], work, _rel(log_file))
    env = environment()
    env["cpu_calibration_start_s"] = cpu_calibration()
    log.info("environment: %s, %s logical CPUs, python %s, numpy %s, onnxruntime %s; calibration loop %.2fs",
             env["cpu_model"], env["logical_cpus"], env["python"], env["numpy"], env["onnxruntime"],
             env["cpu_calibration_start_s"])
    from cvia.detectors import AuditParams
    from cvia.models.compare import CompareParams
    from cvia.provenance.verify import REEXEC_BBOX_TOL, REEXEC_SCORE_TOL
    from cvia.shift import ShiftParams

    res: dict = {
        "schema": SCHEMA, "mode": cfg["mode"], "command": cmd.strip(), "started_at": _now(),
        "results_file": _rel(out_path), "log_file": _rel(log_file),
        "config": {**cfg, "model_pairs": [list(p) for p in cfg["model_pairs"]]},
        "split": {"dev_dataset_seeds": list(DEV_DATASET_SEEDS), "held_out_dataset_seeds": cfg["seeds"],
                  "trigger_seed_range": [100000, 999999], "shift_clean_seeds":
                      f"{SHIFT_CLEAN_SEED0}–{SHIFT_CLEAN_SEED0 + max(cfg['shift_clean_batches'] - 1, 0)}",
                  "shift_condition_seeds": f"{SHIFT_COND_SEED0}–{SHIFT_COND_SEED0 + max(cfg['shift_reps'] - 1, 0)}",
                  "dev_shift_seeds": "7101 (bundled batches), 9100-9119, 9500-9507, 9600 (validate_shift.py)",
                  "note": "held-out seeds were not used to design or tune any detector or threshold"},
        "environment": env,
        "thresholds": {"audit": AuditParams().as_dict(), "shift": ShiftParams().as_dict(),
                       "compare": CompareParams().as_dict(),
                       "verify": {"reexec_score_tol": REEXEC_SCORE_TOL, "reexec_bbox_tol": REEXEC_BBOX_TOL}},
    }

    def section(name: str, fn, *a) -> None:
        if name not in cfg["sections"]:
            res[name] = {"status": "skipped"}
            return
        t = time.perf_counter()
        log.info("=== section %s ===", name)
        try:
            r = fn(*a)
            r["section_wall_s"] = round(time.perf_counter() - t, 1)
            res[name] = r
        except Exception as e:  # reported honestly in the results
            log.exception("section %s failed", name)
            res[name] = {"status": "error", "error": f"{type(e).__name__}: {e}",
                         "traceback": traceback.format_exc()[-6000:], "section_wall_s": round(time.perf_counter() - t, 1)}
        log.info("=== section %s done in %.1fs ===", name, time.perf_counter() - t)
        _write(res, out_path)  # checkpoint partial results

    section("dataset", run_dataset, cfg, work)
    ds_runs = res["dataset"].get("runs", []) if isinstance(res.get("dataset"), dict) else []
    section("models", run_models, cfg, work, ds_runs)
    section("provenance", run_provenance, cfg, work)
    section("shift", run_shift, cfg, work)

    env["cpu_calibration_end_s"] = cpu_calibration()
    try:
        import psutil

        env["cpu_percent_at_end"] = psutil.cpu_percent(interval=1.0)
    except Exception:
        log.debug("psutil unavailable", exc_info=True)
    res["finished_at"] = _now()
    res["wall_s"] = round(time.perf_counter() - t_start, 1)
    res["observations"] = observations(res)
    _write(res, out_path)
    log.info("results: %s", _rel(out_path))
    if doc_path is not None:
        doc_path.parent.mkdir(parents=True, exist_ok=True)
        doc_path.write_text(render_markdown(res), encoding="utf-8")
        log.info("report: %s", _rel(doc_path))
    for o in res["observations"]:
        log.info("observation: %s", o)
    if not args.keep_work and args.work_dir is None:
        shutil.rmtree(work, ignore_errors=True)
    log.info("done in %.1fs", res["wall_s"])
    failed = [k for k in ("dataset", "models", "provenance", "shift") if isinstance(res.get(k), dict)
              and res[k].get("status") == "error"]
    return 1 if failed else 0


def _write(res: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(_clean(res), indent=1, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


if __name__ == "__main__":
    raise SystemExit(main())
