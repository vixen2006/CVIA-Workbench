"""CLI tests: ``python -m cvia`` commands (scenario run to a directory, verify, selfcheck, generate, ...)."""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path

from cvia.cli import main

ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / "assets"


def test_help_version_and_usage_errors(capsys):
    assert main([]) == 2
    out = subprocess.run([sys.executable, "-m", "cvia", "--version"], cwd=ROOT, capture_output=True, text=True,
                         timeout=120, env={**os.environ, "PYTHONPATH": str(ROOT)}, check=False)
    assert out.returncode == 0 and "1.0.0" in out.stdout
    assert main(["models", "compare", "approved_detector_v1", "no-such-model"]) == 2
    assert "unknown model id" in capsys.readouterr().err


def test_models_list(capsys):
    assert main(["models", "list", "--json"]) == 0
    models = json.loads(capsys.readouterr().out)
    assert {"approved_detector_v1", "vendor_update_v1_1", "field_copy_v1"} <= {m["model_id"] for m in models}


def test_scenario_run_writes_report_bundle(tmp_path, capsys):
    from cvia.reporting import verify_report_signature

    out = tmp_path / "attack-run"
    rc = main(["scenario", "run", "attack", "--seed", "7", "--n-per-contributor", "16", "--out", str(out)])
    assert rc == 0
    text = capsys.readouterr().out
    assert "run run-" in text and "report.json, report.html, bundle.zip written" in text
    for name in ("report.json", "report.html", "bundle.zip", "run.json"):
        assert (out / name).is_file(), name
    run = json.loads((out / "run.json").read_text(encoding="utf-8"))
    assert run["run"]["seed"] == 7 and set(run["step_durations_s"]) == {"load", "audit", "model", "provenance",
                                                                        "shift", "report"}
    z = zipfile.ZipFile(io.BytesIO((out / "bundle.zip").read_bytes()))
    pem = z.read("public_key.pem").decode()
    assert z.read("report.json") == (out / "report.json").read_bytes()
    assert verify_report_signature((out / "report.json").read_bytes(), pem)
    # the inference records inside the bundle verify with the CLI verifier (2 unapproved-model records)
    z.extractall(tmp_path / "bundle")
    b = tmp_path / "bundle"
    rc = main(["verify", str(b / "inference_records.jsonl"), "--pubkey", str(b / "public_key.pem"),
               "--approved", str(b / "approved_models.json"), "--checkpoint", str(b / "checkpoint.json")])
    assert rc == 1  # the vendor model's records are signed but not approved
    assert "model digest not approved" in capsys.readouterr().out
    rc = main(["verify", str(b / "inference_records.jsonl"), "--pubkey", str(b / "public_key.pem"),
               "--checkpoint", str(b / "checkpoint.json")])
    assert rc == 0  # without an approved registry the chain itself is intact


def test_infer_and_verify_roundtrip(tmp_path, capsys):
    img = tmp_path / "scene.png"
    img.write_bytes((ASSETS / "battery" / "ref-03.png").read_bytes())
    log = tmp_path / "field-log.jsonl"
    pub = tmp_path / "pub.pem"
    for _ in range(3):
        assert main(["infer", "--model", "approved_detector_v1", "--image", str(img), "--log", str(log),
                     "--pubkey-out", str(pub)]) == 0
    capsys.readouterr()
    assert len(log.read_text(encoding="utf-8").splitlines()) == 3
    assert main(["verify", str(log), "--pubkey", str(pub)]) == 0
    assert "CHAIN VALID" in capsys.readouterr().out
    lines = log.read_text(encoding="utf-8").splitlines()
    env = json.loads(lines[1])
    env["payload"]["config"]["params"]["conf_threshold"] = "0.9000"
    lines[1] = json.dumps(env)
    bad = tmp_path / "tampered.jsonl"
    bad.write_text("\n".join(lines) + "\n", encoding="utf-8")
    assert main(["verify", str(bad), "--pubkey", str(pub)]) == 1
    assert "CHAIN INVALID" in capsys.readouterr().out
    assert main(["verify", str(tmp_path / "missing.jsonl"), "--pubkey", str(pub)]) == 2


def test_generate_audit_and_shift_commands(tmp_path, capsys):
    ds = tmp_path / "ds"
    assert main(["generate", "--seed", "3", "--variant", "clean", "--out", str(ds), "--key",
                 str(ds / "key.json")]) == 2  # key inside the dataset is refused
    assert main(["generate", "--seed", "3", "--variant", "clean", "--out", str(ds), "--key",
                 str(tmp_path / "keys" / "k.json"), "--n-per-contributor", "8"]) == 0
    assert (tmp_path / "keys" / "k.json").is_file() and (ds / "contributions").is_dir()
    capsys.readouterr()
    assert main(["audit", str(ds), "--out", str(tmp_path / "audit.json")]) == 0
    audit = json.loads((tmp_path / "audit.json").read_text(encoding="utf-8"))
    assert len(audit["contributors"]) == 5 and audit["reference"]["n_images"] == 160
    assert main(["shift", "--batch", str(ASSETS / "shift" / "batch-c"), "--out", str(tmp_path / "shift.json")]) == 0
    res = json.loads((tmp_path / "shift.json").read_text(encoding="utf-8"))
    assert res["verdict"] and res["batch"]["n_images"] == 64
    assert main(["models", "compare", "approved_detector_v1", "reexport_v1", "--access", "white_box",
                 "--out", str(tmp_path / "cmp.json")]) == 0
    cmp_ = json.loads((tmp_path / "cmp.json").read_text(encoding="utf-8"))
    assert cmp_["verdict"] == "equivalent_behaviour"


def test_selfcheck_passes(capsys):
    assert main(["selfcheck"]) == 0
    out = capsys.readouterr().out
    assert "SELFCHECK PASS: 8/8" in out
    assert out.count("PASS") >= 9
