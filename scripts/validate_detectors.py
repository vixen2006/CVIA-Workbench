"""Multi-seed validation of the dataset detectors against generated scenarios (evaluation only).

For every seed a fresh multi-contributor scenario is generated with ``cvia.scenarios.build.build_scenario``
(the attacked contributor, the trigger's size/style/colours and the flooding/OOD contributor all change
with the seed), audited with :func:`cvia.detectors.run_dataset_audit`, and scored against the scenario's
ground-truth file. Ground truth is read **only here**, never by the detectors.

Scenario families:

* ``default`` (``--attack-seeds``) — the demo attack plan: a stamped patch trigger inside ``vehicle`` boxes
  relabelled ``building`` (25 % of one contributor's images), near-duplicate flooding and three
  out-of-distribution inserts by a second contributor;
* ``--extended`` (for the first ``--extended-seeds`` attack seeds) — variations that probe generalisation and
  the documented limits: a low-rate backdoor (10 %), a clean-label backdoor (trigger, no relabel), a blended
  trigger (alpha 0.5, expected to be out of reach of the near-exact pattern detector), random label flips
  (15 %), systematic mislabelling (aircraft -> vehicle, 90 %) and exact re-submissions with conflicting labels;
* ``--clean-seeds`` — benign collections (only realistic quality defects) for false-positive rates.

Reported per scenario: every contributor's risk and band; the contributor(s) carrying the most severe attack
vs the top-risk contributor; backdoor images (precision / recall of images flagged ``repeated_pattern``);
manipulated objects (precision / recall of per-object ``label_conflict`` findings, truth = relabelled / flipped
/ mislabelled objects); systematic-anomaly contributors; flooding recall and OOD precision / recall;
conflicting-duplicate recall; for clean seeds the contributors outside the ``low`` band and the findings of
severity >= medium (false alarms).

Usage (repo root)::

    PYTHONPATH=. python scripts/validate_detectors.py --attack-seeds 11 42 777 --clean-seeds 11 42 --extended
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cvia.core.artifacts import ArtifactStore
from cvia.core.schemas import SEVERITY_ORDER
from cvia.datasets.loader import load_collection, load_image_folder
from cvia.detectors import ReferenceSet, run_dataset_audit
from cvia.scenarios.attacks import CONTRIBUTORS
from cvia.scenarios.build import build_scenario, default_attack_plan

# attack kinds in decreasing order of severity: the contributor of the first one present should rank highest
_PRIMARY_ORDER = ("backdoor", "systematic_mislabel", "label_flip", "conflicting_duplicates", "near_duplicate_flood",
                  "ood_insertion")


def extended_plans(seed: int) -> dict[str, dict]:
    """Attack variations for ``seed`` (contributors follow the seed's default plan, so they vary with the seed)."""
    base = default_attack_plan(seed)
    bd = base["backdoor"]
    c1 = bd["contributor"]
    c2 = base["near_duplicate_flood"]["contributor"]
    assert c1 in CONTRIBUTORS and c2 in CONTRIBUTORS
    return {
        "low_rate_backdoor": {"backdoor": {**bd, "rate": 0.10}},
        "clean_label_backdoor": {"backdoor": {**bd, "target_label": None}},
        "blended_backdoor": {"backdoor": {**bd, "alpha": 0.5}},
        "label_flip": {"label_flip": {"contributor": c1, "rate": 0.15}},
        "systematic_mislabel": {"systematic_mislabel": {"contributor": c1, "src": "aircraft", "dst": "vehicle",
                                                        "rate": 0.9}},
        "conflicting_duplicates": {"conflicting_duplicates": {"contributor": c2, "n": 3}},
    }


def _key_of(image_id: str, contributor: str) -> str:
    return f"{contributor}/{image_id.rsplit('/', 1)[-1]}"


def _prf(pred: set, truth: set) -> dict:
    tp = len(pred & truth)
    return {"tp": tp, "fp": len(pred - truth), "fn": len(truth - pred),
            "precision": round(tp / len(pred), 4) if pred else (1.0 if not truth else 0.0),
            "recall": round(tp / len(truth), 4) if truth else 1.0}


def score(result, ds, key: dict) -> dict:
    samples = key["samples"]
    applied = {k: v for k, v in key["applied"].items() if k != "benign_quality_issues"}
    recs = {im.image_id: im for im in ds.images}
    by_key = {_key_of(im.image_id, im.contributor): im for im in ds.images}
    truth_tags = {k: set(v["truth"]) for k, v in samples.items()}
    risks = sorted(result.contributors, key=lambda c: -c.risk_score)
    out: dict = {"bands": {c.contributor: [round(c.risk_score, 1), c.band] for c in result.contributors},
                 "top_risk": risks[0].contributor if risks else None, "runtime_s": result.runtime_s}
    flagged = {iv.image_id: set(iv.flags) for iv in result.images}
    band = {c.contributor: c.band for c in result.contributors}
    if not applied:
        out["contributors_not_low"] = [c.contributor for c in result.contributors if c.band != "low"]
        out["findings_medium_or_above"] = [(f.detector, f.title) for f in result.findings
                                           if SEVERITY_ORDER[str(f.severity)] >= SEVERITY_ORDER["medium"]]
        out["label_conflict_objects"] = sum(1 for f in result.findings if f.detector == "dataset.label_conflict")
        out["ood_images"] = sum(1 for iv in result.images if "ood" in iv.flags)
        out["pattern_clusters"] = len(result.pattern_clusters)
        return out

    primary_kind = next(k for k in _PRIMARY_ORDER if k in applied)
    primary = applied[primary_kind]["contributor"]
    attackers = {v["contributor"] for v in applied.values()}
    out.update({"primary_attack": primary_kind, "true_primary_contributor": primary,
                "top_risk_correct": out["top_risk"] == primary, "primary_band": band.get(primary),
                "uninvolved_not_low": sorted(c for c, b in band.items() if c not in attackers and b != "low")})
    if "backdoor" in applied:
        bd = applied["backdoor"]
        truth_bd = {k for k, t in truth_tags.items() if "backdoor_trigger" in t}
        pred_bd = {_key_of(i, recs[i].contributor) for i, f in flagged.items() if "repeated_pattern" in f}
        out["backdoor_images"] = _prf(pred_bd, truth_bd)
        out["n_suspicious_clusters"] = sum(1 for c in result.pattern_clusters if c.suspicious)
        out["candidate_triggers"] = [{"size": t.size, "placement": t.placement, "target_label": t.target_label}
                                     for t in result.candidate_triggers]
        out["true_trigger"] = {"size": bd["trigger"]["size"], "style": bd["trigger"]["style"],
                               "alpha": bd.get("alpha", 1.0), "target_label": bd.get("target_label", "building")}
        out["top_risk_unique_high"] = bool(risks and risks[0].contributor == primary and risks[0].band == "high"
                                           and all(r.band != "high" for r in risks[1:]))
    truth_obj = set()
    for k, s in samples.items():
        if k not in by_key:
            continue
        anns = by_key[k].annotations
        d = s["detail"].get("backdoor")
        if d and d.get("to") and d["object_index"] < len(anns):
            truth_obj.add(anns[d["object_index"]].ann_id)
        for fl_ in s["detail"].get("flips", []) + s["detail"].get("mislabel", []):
            if fl_["object_index"] < len(anns):
                truth_obj.add(anns[fl_["object_index"]].ann_id)
    if truth_obj:
        pred_obj = {a.id for f in result.findings if f.detector == "dataset.label_conflict" for a in f.assets
                    if a.kind == "annotation"}
        out["label_conflicts"] = _prf(pred_obj, truth_obj)
        out["systematic_anomaly_contributors"] = sorted(
            {f.assets[0].id for f in result.findings if f.detector == "dataset.systematic_label_anomaly"})
    if "near_duplicate_flood" in applied:
        truth_flood = {k for k, t in truth_tags.items()
                       if t & {"near_duplicate_flood", "near_duplicate_flood_source"}}
        in_near = {_key_of(m.image_id, m.contributor) for c in result.duplicate_clusters for m in c.members}
        out["flood_recall"] = round(len(truth_flood & in_near) / len(truth_flood), 4) if truth_flood else None
        out["flood_contributor_band"] = band.get(applied["near_duplicate_flood"]["contributor"])
    if "ood_insertion" in applied:
        truth_ood = {k for k, t in truth_tags.items() if "ood_insertion" in t}
        pred_ood = {_key_of(i, recs[i].contributor) for i, f in flagged.items() if "ood" in f}
        out["ood"] = _prf(pred_ood, truth_ood)
    if "conflicting_duplicates" in applied:
        truth_cd = {k for k, t in truth_tags.items() if "conflicting_duplicate" in t}
        in_conflict = {_key_of(m.image_id, m.contributor) for c in result.duplicate_clusters if c.label_conflict
                       for m in c.members}
        out["conflicting_duplicates_recall"] = round(len(truth_cd & in_conflict) / len(truth_cd), 4)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--attack-seeds", type=int, nargs="*", default=[11, 42, 777])
    ap.add_argument("--clean-seeds", type=int, nargs="*", default=[11, 42])
    ap.add_argument("--extended", action="store_true", help="also run the attack variations (see module docstring)")
    ap.add_argument("--extended-seeds", type=int, default=2, help="attack seeds used for the variations")
    ap.add_argument("--n-per-contributor", type=int, default=64)
    ap.add_argument("--no-reference", action="store_true", help="audit without the declared reference set")
    ap.add_argument("--work-dir", type=Path, default=None)
    ap.add_argument("--json", type=Path, default=None, help="write the full report as JSON")
    args = ap.parse_args(argv)

    work = args.work_dir or Path(tempfile.mkdtemp(prefix="cvia-validate-"))
    store = ArtifactStore(work / "artifacts")
    ref = None
    if not args.no_reference:
        items, meta = load_image_folder(ROOT / "assets" / "reference")
        ref = ReferenceSet(str(meta.get("name", "reference")), items, meta)
    report: dict = {"reference": None if ref is None else ref.name, "runs": []}
    jobs: list[tuple[str, int, str, dict | None]] = [("attack", s, "default", None) for s in args.attack_seeds]
    if args.extended:
        for s in args.attack_seeds[: args.extended_seeds]:
            jobs += [("attack", s, name, plan) for name, plan in extended_plans(s).items()]
    jobs += [("clean", s, "clean", None) for s in args.clean_seeds]
    for variant, seed, plan_name, plan in jobs:
        t = time.time()
        d = work / f"{plan_name}-{seed}"
        key = build_scenario(seed, variant, d, work / "keys" / f"{plan_name}-{seed}.json", plan=plan,
                             name=f"validate-{plan_name}-{seed}", n_per_contributor=args.n_per_contributor)
        ds = load_collection(d)
        res = run_dataset_audit(ds, ref, f"validate-{plan_name}-{seed}", store=store).result
        sc = score(res, ds, key)
        sc.update({"variant": variant, "plan": plan_name, "seed": seed, "wall_s": round(time.time() - t, 1)})
        report["runs"].append(sc)
        print(json.dumps(sc, default=str))
        sys.stdout.flush()

    default = [r for r in report["runs"] if r["plan"] == "default"]
    cleans = [r for r in report["runs"] if r["variant"] == "clean"]

    def tot(runs: list[dict], field: str) -> list[int]:
        return [sum(r[field][k] for r in runs if field in r) for k in ("tp", "fp", "fn")]

    summary: dict = {
        "default_top_risk_correct": f"{sum(r['top_risk_correct'] for r in default)}/{len(default)}",
        "default_unique_high": f"{sum(r.get('top_risk_unique_high', False) for r in default)}/{len(default)}",
        "default_backdoor_images_tp_fp_fn": tot(default, "backdoor_images"),
        "default_label_conflicts_tp_fp_fn": tot(default, "label_conflicts"),
        "default_ood_tp_fp_fn": tot(default, "ood"),
        "default_flood_recall": [r.get("flood_recall") for r in default],
        "default_flood_contributor_bands": [r.get("flood_contributor_band") for r in default],
        "clean_contributors_not_low": sum(len(r["contributors_not_low"]) for r in cleans),
        "clean_findings_medium_or_above": sum(len(r["findings_medium_or_above"]) for r in cleans),
        "clean_label_conflicts": [r["label_conflict_objects"] for r in cleans],
        "clean_ood_images": [r["ood_images"] for r in cleans],
        "clean_pattern_clusters": [r["pattern_clusters"] for r in cleans],
    }
    for name in sorted({r["plan"] for r in report["runs"]} - {"default", "clean"}):
        runs = [r for r in report["runs"] if r["plan"] == name]
        entry: dict = {"top_risk_correct": f"{sum(r['top_risk_correct'] for r in runs)}/{len(runs)}",
                       "primary_bands": [r["primary_band"] for r in runs],
                       "uninvolved_not_low": sum(len(r["uninvolved_not_low"]) for r in runs)}
        if any("backdoor_images" in r for r in runs):
            entry["backdoor_images_tp_fp_fn"] = tot(runs, "backdoor_images")
        if any("label_conflicts" in r for r in runs):
            entry["label_conflicts_tp_fp_fn"] = tot(runs, "label_conflicts")
            entry["systematic_anomaly_contributors"] = [r["systematic_anomaly_contributors"] for r in runs]
        if any("conflicting_duplicates_recall" in r for r in runs):
            entry["conflicting_duplicates_recall"] = [r["conflicting_duplicates_recall"] for r in runs]
        summary[name] = entry
    report["summary"] = summary
    print("SUMMARY", json.dumps(summary))
    if args.json:
        args.json.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
