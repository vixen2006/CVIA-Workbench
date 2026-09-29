"""Smoke test of the held-out evaluation harness (scripts/evaluate.py).

Runs ``--quick`` on a tiny configuration (small scenarios, one model pair, a short signed log, small shift
batches) in a subprocess and checks that every section is computed, that the scoring is structurally sound and
that the markdown report renders. It does not assert detection quality: at this size the numbers are not
meaningful (the real evaluation is ``PYTHONPATH=. python scripts/evaluate.py``).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent

TINY = [
    "--quick", "--variants", "backdoor_r25,clean", "--n-per-contributor", "12", "--jobs", "1",
    "--model-pairs", "approved_detector_v1:reexport_v1,approved_detector_v1:field_copy_v1", "--no-demo-probe",
    "--prov-records", "12", "--prov-targets", "2", "--prov-logs", "1",
    "--shift-clean-batches", "1", "--shift-reps", "1", "--shift-conditions", "uap_a7", "--shift-batch-size", "16",
]


@pytest.mark.slow
def test_evaluate_quick_tiny(tmp_path):
    out, doc = tmp_path / "results.json", tmp_path / "EVALUATION.md"
    env = {**os.environ, "PYTHONPATH": str(ROOT)}
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "evaluate.py"), *TINY, "--out", str(out), "--doc", str(doc),
         "--log-dir", str(tmp_path / "logs"), "--work-dir", str(tmp_path / "work")],
        cwd=ROOT, env=env, capture_output=True, text=True, timeout=240, check=False)
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-3000:]
    res = json.loads(out.read_text(encoding="utf-8"))

    assert res["schema"] == "cvia.evaluation/v1" and res["mode"] == "quick"
    assert all(s >= 3000 for s in res["split"]["held_out_dataset_seeds"])
    assert set(res["split"]["dev_dataset_seeds"]).isdisjoint(res["split"]["held_out_dataset_seeds"])
    for sec in ("dataset", "models", "provenance", "shift"):
        assert res[sec]["status"] == "computed", (sec, res[sec].get("error"))
    env_ = res["environment"]
    assert env_["python"] and env_["numpy"] and env_["onnxruntime"] and env_["cpu_model"]
    assert res["thresholds"]["audit"]["risk"]["band_high"] == 60.0

    # dataset: one attacked and one clean scenario, scored against the separately written answer key
    runs = {r["variant"]: r for r in res["dataset"]["runs"]}
    assert runs["backdoor_r25"]["status"] == "ok" and runs["clean"]["status"] == "ok"
    bd = runs["backdoor_r25"]
    assert bd["truth_counts"]["repeated_pattern"] >= 3  # the generator stamps at least 3 images
    assert bd["contributors"]["attacked"] in bd["contributors"]["risk"]
    for d, c in bd["detectors"].items():
        assert c["tp"] + c["fn"] == bd["truth_counts"][d]
    assert runs["clean"]["contributors"].get("attacked") is None
    assert runs["clean"]["truth_counts"]["repeated_pattern"] == 0
    assert "backdoor_r25" in res["dataset"]["summary"] and "clean" in res["dataset"]["summary"]

    # models: verdicts compared with the answer key's expectations
    pairs = {(p["reference"], p["candidate"]): p for p in res["models"]["pairs"]}
    assert pairs[("approved_detector_v1", "reexport_v1")]["expected"] == "equivalent_behaviour"
    assert pairs[("approved_detector_v1", "field_copy_v1")]["expected"] == "modified"
    assert all(p["verdict"] in ("identical", "equivalent_behaviour", "substituted", "modified", "inconclusive")
               for p in pairs.values())
    assert res["models"]["probes"]["controls"][0]["kind"] == "positive_control"

    # provenance: every tamper case ran on the requested number of targets
    tam = res["provenance"]["tamper"]
    assert set(tam) == {"alter_output", "alter_output_recomputed", "swap_model", "alter_config",
                        "alter_config_recomputed", "replay", "break_chain"}
    assert all(v["n"] == 2 for v in tam.values())
    assert res["provenance"]["untampered"]["verifications"] == 2

    # shift: one clean and one perturbed batch
    sm = res["shift"]["summary"]
    assert sm["clean"]["n"] == 1 and sm["uap_a7"]["n"] == 1

    text = doc.read_text(encoding="utf-8")
    for heading in ("## 2. Dataset integrity detectors", "## 3. Model integrity", "## 4. Inference provenance",
                    "## 5. Distribution shift", "## 8. What these numbers do and do not show"):
        assert heading in text
    assert list((tmp_path / "logs").glob("evaluate-quick-*.log"))


def test_expected_pair_verdicts_follow_answer_key():
    sys.path.insert(0, str(ROOT / "scripts"))
    try:
        import evaluate as ev
    finally:
        sys.path.remove(str(ROOT / "scripts"))
    key = json.loads((ROOT / "assets" / "answer_keys" / "models.json").read_text(encoding="utf-8"))
    truth = {m: key["models"][m]["truth"] for m in ev.MODEL_IDS}
    # the per-model expectations recorded in the answer key agree with the pairwise rule
    for m in ev.MODEL_IDS:
        exp = key["models"][m].get("expected_verdict")
        if exp:
            assert ev._expected_pair(truth, "approved_detector_v1", m) == exp
    assert ev._expected_pair(truth, "approved_detector_v1", "approved_detector_v1") == "identical"
    assert ev._expected_pair(truth, "reexport_v1", "field_copy_v1") == "modified"
    assert ev._expected_pair(truth, "field_copy_v1", "vendor_update_v1_1") == "substituted"


def test_variant_plans_are_held_out_and_seeded():
    sys.path.insert(0, str(ROOT / "scripts"))
    try:
        import evaluate as ev
    finally:
        sys.path.remove(str(ROOT / "scripts"))
    attacked = set()
    for seed in ev.HELD_OUT_SEEDS:
        scen, plan, meta = ev.variant_plan("backdoor_r25", seed)
        assert scen == "attack" and plan["backdoor"]["trigger_seed"] != 2026
        assert ev.variant_plan("backdoor_r25", seed) == (scen, plan, meta)  # deterministic
        attacked.add(meta["attacked"])
    assert len(attacked) > 1  # the attacked contributor varies with the seed
    assert ev.variant_plan("clean", 3001) == ("clean", None, {"attacked": None, "involved": []})
