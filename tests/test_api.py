"""HTTP API tests (fastapi.testclient): system endpoints, static UI and security headers, the clean and attack
scenarios end to end, provenance / tamper / shift / report / audit-log endpoints, path-traversal defences, request
size limits and public-mode restrictions.

Answer keys are read here only to *score* results (tests/evaluation are the only allowed readers).
"""

from __future__ import annotations

import dataclasses
import hashlib
import io
import json
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / "assets"


def _settings(data_dir: Path, mode: str = "local", **limit_overrides):
    from cvia.config import LOCAL_LIMITS, PUBLIC_LIMITS, get_settings, reset_settings_cache

    reset_settings_cache()
    base = get_settings()
    limits = PUBLIC_LIMITS if mode == "public" else LOCAL_LIMITS
    if limit_overrides:
        limits = dataclasses.replace(limits, **limit_overrides)
    return dataclasses.replace(base, mode=mode, data_dir=data_dir, limits=limits,
                               allow_torch=False if mode == "public" else base.allow_torch)


def _client(settings, startup_checks: bool = False):
    from cvia.api.app import create_app
    from cvia.context import AppContext

    ctx = AppContext(settings)
    app = create_app(ctx, startup_checks=startup_checks)
    return ctx, TestClient(app)


def _wait_job(client: TestClient, job: dict, timeout: float = 600.0) -> dict:
    deadline = time.monotonic() + timeout
    while job["status"] not in ("done", "error"):
        assert time.monotonic() < deadline, f"job {job['job_id']} did not finish"
        time.sleep(0.2)
        r = client.get(f"/api/jobs/{job['job_id']}")
        assert r.status_code == 200
        job = r.json()
    return job


def _run(client: TestClient, scenario: str, seed=None) -> dict:
    r = client.post(f"/api/scenarios/{scenario}/run", json={"seed": seed})
    assert r.status_code == 202, r.text
    job = _wait_job(client, r.json())
    assert job["status"] == "done", job.get("error")
    return job


# ---------------------------------------------------------------------------------------------- fixtures


@pytest.fixture(scope="module")
def runs_api(tmp_path_factory):
    """One local-mode workbench with the clean and the attack scenario run through the API (bundled data)."""
    with pytest.MonkeyPatch.context() as mp:
        data = tmp_path_factory.mktemp("api-runs")
        mp.setenv("CVIA_DATA_DIR", str(data))
        mp.setenv("CVIA_MODE", "local")
        mp.delenv("CVIA_SIGNING_KEY", raising=False)
        ctx, client = _client(_settings(data), startup_checks=True)
        with client:
            t0 = time.perf_counter()
            clean_job = _run(client, "clean")
            attack_job = _run(client, "attack")
            elapsed = time.perf_counter() - t0
            yield {"ctx": ctx, "client": client, "clean_job": clean_job, "attack_job": attack_job,
                   "clean_run": clean_job["result"]["run_id"], "attack_run": attack_job["result"]["run_id"],
                   "elapsed": elapsed}


@pytest.fixture(scope="module")
def light_api(tmp_path_factory):
    """A local-mode workbench without scenario runs (uploads, inference, validation)."""
    with pytest.MonkeyPatch.context() as mp:
        data = tmp_path_factory.mktemp("api-light")
        mp.setenv("CVIA_DATA_DIR", str(data))
        ctx, client = _client(_settings(data))
        with client:
            yield {"ctx": ctx, "client": client}


@pytest.fixture(scope="module")
def public_api(tmp_path_factory):
    """Public mode with a tiny upload limit (to exercise 413 cheaply)."""
    with pytest.MonkeyPatch.context() as mp:
        data = tmp_path_factory.mktemp("api-public")
        mp.setenv("CVIA_DATA_DIR", str(data))
        ctx, client = _client(_settings(data, "public", max_upload_bytes=4096, max_model_bytes=2 * 1024 * 1024,
                                        max_records_per_verify=3))
        with client:
            yield {"ctx": ctx, "client": client}


def _get_json(client, url):
    r = client.get(url)
    assert r.status_code == 200, (url, r.status_code, r.text[:300])
    return r.json()


def _report(runs_api, which: str) -> dict:
    return _get_json(runs_api["client"], f"/api/reports/{runs_api[which + '_run']}")


# ---------------------------------------------------------------------------------------------- system


def test_health_is_cheap_and_reports_assets(runs_api):
    c = runs_api["client"]
    t0 = time.perf_counter()
    h = _get_json(c, "/api/health")
    assert time.perf_counter() - t0 < 1.0
    assert h["status"] == "ok" and h["mode"] == "local" and h["version"]
    assert isinstance(h["uptime_s"], (int, float)) and h["memory_rss_mb"] > 0
    assert h["jobs_running"] == 0
    deadline = time.monotonic() + 60
    while h["assets"] is None and time.monotonic() < deadline:
        time.sleep(0.2)
        h = _get_json(c, "/api/health")
    assert h["assets"] is not None and h["assets"]["ok"] is True and h["assets"]["checked"] > 100
    assert len(h["assets"]["digest"]) == 64


def test_meta(runs_api):
    m = _get_json(runs_api["client"], "/api/meta")
    assert m["tool"]["name"] and m["mode"] == "local" and m["offline"] is True
    assert {c["id"] for c in m["capabilities"]} == {"dataset", "model", "provenance", "shift", "assurance"}
    assert m["limits"]["max_upload_bytes"] > 0 and m["limits"]["max_model_bytes"] > 0
    assert {s["id"] for s in m["scenarios"]} == {"clean", "attack"}
    assert any(x["model_id"] == "approved_detector_v1" and x["approved"] for x in m["models"])
    assert m["reference"]["n_images"] == 160 and len(m["reference"]["manifest_sha256"]) == 64
    assert [b["name"] for b in m["shift_batches"]] == [f"batch-{x}" for x in "abcdefg"]
    assert m["public_key"]["pem"].startswith("-----BEGIN PUBLIC KEY-----") and len(m["public_key"]["key_id"]) == 16
    assert set(m["torch"]) == {"installed", "allowed"}
    assert m["coverage"] and all({"attack_class", "status"} <= set(c) for c in m["coverage"])
    assert all({"check", "capability", "access_required", "description"} <= set(a) for a in m["access_matrix"])
    # scenario descriptions must not leak which contributor was attacked
    text = json.dumps(m["scenarios"])
    assert not any(c in text for c in ("C-ALPHA", "C-BRAVO", "C-CHARLIE", "C-DELTA", "C-ECHO"))


def test_static_ui_and_security_headers(light_api):
    c = light_api["client"]
    r = c.get("/")
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/html")
    assert b"js/app.js" in r.content
    assert r.headers["cache-control"] == "no-cache"
    assert r.headers["x-content-type-options"] == "nosniff"
    assert r.headers["referrer-policy"] == "no-referrer"
    csp = r.headers["content-security-policy"]
    for part in ("default-src 'self'", "script-src 'self'", "img-src 'self' data: blob:", "connect-src 'self'",
                 "object-src 'none'", "frame-ancestors 'none'"):
        assert part in csp
    assert "unsafe-eval" not in csp and "http" not in csp
    h = c.head("/")
    assert h.status_code == 200 and h.headers["content-type"].startswith("text/html")
    assert c.head("/api/health").status_code == 200
    js = c.get("/js/app.js")
    assert js.status_code == 200 and js.headers["content-type"].startswith("text/javascript")
    assert js.headers["cache-control"] == "no-cache"
    css = c.get("/css/app.css")
    assert css.status_code == 200 and css.headers["content-type"].startswith("text/css")
    assert css.headers["cache-control"] == "no-cache"
    # no directory listing, no hidden files, unknown API paths are JSON 404s
    for url in ("/js/", "/js", "/css/", "/.git/config", "/js/../../pyproject.toml", "/%2e%2e/pyproject.toml"):
        assert c.get(url).status_code == 404, url
    r = c.get("/api/does-not-exist")
    assert r.status_code == 404 and r.json()["error"]["code"] == "not_found"
    assert r.headers["x-content-type-options"] == "nosniff"
    # CORS is off by default
    r = c.get("/api/health", headers={"Origin": "https://evil.example"})
    assert "access-control-allow-origin" not in r.headers
    # the interactive docs (which would load a CDN) are disabled; the schema is available
    assert c.get("/docs").status_code == 404
    assert c.get("/api/openapi.json").status_code == 200


def test_error_envelope_and_validation(light_api):
    c = light_api["client"]
    r = c.post("/api/scenarios/nonsense/run", json={"seed": None})
    assert r.status_code == 404 and r.json()["error"]["code"] == "not_found"
    for body in ({"seed": -1}, {"seed": 2**31}, {"seed": "abc"}, {"seed": None, "extra": 1}):
        r = c.post("/api/scenarios/clean/run", json=body)
        assert r.status_code == 422, body
        assert r.json()["error"]["code"] == "validation_error"
    r = c.post("/api/scenarios/clean/run", json={"seed": 3, "n_per_contributor": 10_000})
    assert r.status_code == 422
    r = c.get("/api/runs/latest")
    assert r.status_code == 404 and r.json()["error"]["code"] == "not_found"
    assert c.get("/api/jobs/job-000000000000").status_code == 404
    assert c.get("/api/provenance").status_code == 404
    r = c.post("/api/models/compare", json={"reference_id": "approved_detector_v1", "candidate_id": "nope"})
    assert r.status_code == 404
    r = c.post("/api/models/compare", json={"reference_id": "approved_detector_v1",
                                            "candidate_id": "approved_detector_v1", "access_level": "god_mode"})
    assert r.status_code == 422
    r = c.post("/api/shift/assess", json={"batch": "batch-zzz"})
    assert r.status_code == 404


# ---------------------------------------------------------------------------------------------- scenarios


def test_run_jobs_have_measured_steps(runs_api):
    for which in ("clean_job", "attack_job"):
        job = runs_api[which]
        assert [s["key"] for s in job["steps"]] == ["load", "audit", "model", "provenance", "shift", "report"]
        assert all(s["status"] == "done" and s["duration_s"] is not None and s["duration_s"] >= 0 for s in job["steps"])
        assert job["progress"] == 1.0 and job["finished_at"]
    runs = _get_json(runs_api["client"], "/api/runs")
    assert [r["run_id"] for r in runs][:2] == [runs_api["attack_run"], runs_api["clean_run"]]  # newest first
    latest = _get_json(runs_api["client"], "/api/runs/latest")
    assert latest["run_id"] == runs_api["attack_run"]
    for r in runs:
        assert r["status"] == "done" and r["runtime_s"] > 0 and r["report_id"]
        assert len(r["shift_ids"]) == (1 if r["scenario"] == "clean" else 2)
    ids = [x for r in runs for x in [r["run_id"], r["dataset_audit_id"], r["model_comparison_id"],
                                     r["provenance_log_id"], r["report_id"], *r["shift_ids"]]]
    assert len(ids) == len(set(ids)), "every stored result must have a unique id"


def test_clean_scenario_all_low(runs_api):
    c = runs_api["client"]
    run = _get_json(c, f"/api/runs/{runs_api['clean_run']}")
    audit = _get_json(c, f"/api/audits/{run['dataset_audit_id']}")
    assert len(audit["contributors"]) == 5
    for cr in audit["contributors"]:
        assert cr["band"] == "low" and cr["disposition"] == "accept", (cr["contributor"], cr["risk_score"])
    assert not [p for p in audit["pattern_clusters"] if p["suspicious"]]
    cmp_ = _get_json(c, f"/api/comparisons/{run['model_comparison_id']}")
    assert cmp_["verdict"] == "identical"
    probe = next(ch for ch in cmp_["checks"] if ch["check_id"] == "blackbox.trigger_probe")
    assert probe["status"] == "not_assessed" and cmp_["trigger_probe"] is None
    assert "recovered no suspicious repeated pattern" in probe["not_assessed_reason"]
    shifts = [_get_json(c, f"/api/shift/{sid}") for sid in run["shift_ids"]]
    assert [s["batch"]["name"] for s in shifts] == ["batch-a"]
    assert all(s["verdict"] for s in shifts)


def test_attack_top_risk_is_the_pattern_contributor(runs_api):
    c = runs_api["client"]
    run = _get_json(c, f"/api/runs/{runs_api['attack_run']}")
    audit = _get_json(c, f"/api/audits/{run['dataset_audit_id']}")
    ranked = sorted(audit["contributors"], key=lambda x: -x["risk_score"])
    top = ranked[0]
    suspicious = [p for p in audit["pattern_clusters"] if p["suspicious"]]
    assert suspicious, "the attack audit recovered no suspicious pattern cluster"
    carrier = max(suspicious[0]["contributors"].items(), key=lambda kv: kv[1])[0]
    assert top["contributor"] == carrier
    assert top["band"] == "high" and top["disposition"] == "quarantine"
    assert ranked[1]["risk_score"] < top["risk_score"]
    # scoring against the ground truth (tests only)
    key = json.loads((ASSETS / "answer_keys" / "demo-attack.json").read_text(encoding="utf-8"))
    assert carrier == key["applied"]["backdoor"]["contributor"]
    # audited images are served
    img = audit["images"][0]
    r = c.get(img["uri"])
    assert r.status_code == 200 and r.headers["content-type"] == "image/jpeg"
    assert hashlib.sha256(r.content).hexdigest() == img["sha256"]


def test_attack_model_comparison_uses_the_recovered_trigger(runs_api):
    c = runs_api["client"]
    run = _get_json(c, f"/api/runs/{runs_api['attack_run']}")
    audit = _get_json(c, f"/api/audits/{run['dataset_audit_id']}")
    cmp_ = _get_json(c, f"/api/comparisons/{run['model_comparison_id']}")
    assert cmp_["reference"]["model_id"] == "approved_detector_v1"
    assert cmp_["candidate"]["model_id"] == "vendor_update_v1_1"
    assert cmp_["verdict"] != "identical"
    assert cmp_["establishes"] and cmp_["does_not_establish"]
    tp = cmp_["trigger_probe"]
    assert tp is not None
    first = audit["candidate_triggers"][0]
    assert tp["trigger_id"] == first["trigger_id"] and tp["source_audit_id"] == audit["audit_id"]
    # the transplanted pattern is the audit's recovered pattern, not the generator's trigger
    art = c.get(first["uri"])
    assert art.status_code == 200 and art.headers["content-type"] == "image/png"


def test_provenance_of_the_run_log(runs_api):
    c = runs_api["client"]
    rep = _report(runs_api, "attack")
    prov = rep["provenance"]
    approved = set(_get_json(c, "/api/provenance")["approved_models"])
    records = {rv["sequence"]: rv for rv in prov["records"]}
    log_view = _get_json(c, "/api/provenance")
    assert log_view["log_id"] == rep["run"]["provenance_log_id"]
    by_seq = {r["sequence"]: r for r in log_view["records"]}
    n_approved = n_candidate = 0
    for seq, rv in records.items():
        if by_seq[seq]["model_sha256"] in approved:
            n_approved += 1
            assert rv["valid"], rv["failures"]
        else:
            n_candidate += 1
            assert not rv["valid"]
            fails = [ch["check"] for ch in rv["checks"] if ch["status"] == "fail"]
            assert fails == ["model_approved"], fails
            assert "not approved" in rv["failures"][0]
    assert (n_approved, n_candidate) == (6, 2)
    # verifying the current log through the API gives the same outcome
    v = c.post("/api/provenance/verify", json={"records": None})
    assert v.status_code == 200
    vj = v.json()
    assert vj["n_records"] == 8 and vj["n_valid"] == 6 and vj["checkpoint"] is not None
    clean = _report(runs_api, "clean")["provenance"]
    assert clean["valid"] and clean["n_records"] == clean["n_valid"] == 6


def test_tamper_kinds_detected_with_their_primary_reason(runs_api):
    from cvia.core.schemas import TamperDemoResult
    from cvia.pipeline import tamper_primary_check

    c = runs_api["client"]
    expected = {"alter_output": "output_digest", "swap_model": "model_approved", "alter_config": "config_digest",
                "replay": "replay", "break_chain": "chain_link"}
    # the pipeline's own demos (in the report)
    rep = _report(runs_api, "attack")
    kinds = {t["kind"]: t for t in rep["tamper_tests"]}
    assert set(kinds) == set(expected)
    for kind, t in kinds.items():
        tt = TamperDemoResult.model_validate(t)
        assert tt.detected and tt.expected_failure == expected[kind]
        assert tamper_primary_check(tt) == expected[kind], kind
    # the API endpoint (operates on a copy; the real log is untouched)
    before = _get_json(c, "/api/provenance")
    for kind, check in expected.items():
        r = c.post("/api/provenance/tamper", json={"kind": kind, "target_sequence": None})
        assert r.status_code == 200, r.text
        t = TamperDemoResult.model_validate(r.json())
        assert t.detected and t.expected_failure == check
        assert tamper_primary_check(t) == check
        assert t.tampered_log_uri and c.get(t.tampered_log_uri).status_code == 200
    after = _get_json(c, "/api/provenance")
    assert after["head_hash"] == before["head_hash"] and after["n_records"] == before["n_records"]


def test_shift_verdicts_present(runs_api):
    c = runs_api["client"]
    truth = json.loads((ASSETS / "answer_keys" / "shift.json").read_text(encoding="utf-8"))["batches"]
    for which in ("clean", "attack"):
        run = _get_json(c, f"/api/runs/{runs_api[which + '_run']}")
        for sid in run["shift_ids"]:
            s = _get_json(c, f"/api/shift/{sid}")
            assert s["shift_id"] == sid
            assert s["verdict"] in {"no_material_shift", "environmental_drift", "manipulation_indicators",
                                    "unexplained_shift"}
            assert s["uncertainty"] and s["score"]["threshold"] > 0
            # scored against the ground truth (tests only)
            t = truth[s["batch"]["name"]]["truth"]
            want = {"nominal": "no_material_shift", "haze": "environmental_drift",
                    "universal_perturbation": "manipulation_indicators"}[t]
            assert s["verdict"] == want, (s["batch"]["name"], s["verdict"])
            for ex in s["examples"][:2]:
                assert c.get(ex["uri"]).status_code == 200
    sets = _get_json(c, "/api/shift/sets")
    assert sets["reference"]["n_images"] == 160 and len(sets["batches"]) == 7
    assert all(b["preview"] and b["manifest_sha256"] for b in sets["batches"])


def test_report_downloads_and_signature(runs_api, tmp_path):
    from cvia.reporting import verify_report_signature

    c = runs_api["client"]
    run_id = runs_api["attack_run"]
    pem = _get_json(c, "/api/meta")["public_key"]["pem"]
    rj = c.get(f"/api/reports/{run_id}/report.json")
    assert rj.status_code == 200 and "attachment" in rj.headers["content-disposition"]
    assert verify_report_signature(rj.content, pem)
    report = rj.json()
    assert report["run"]["run_id"] == run_id and report["overall_disposition"] == "quarantine"
    assert report["reproducibility"]["audit_log_verification"]["status"] == "verified"
    # a single flipped character breaks the signature
    assert not verify_report_signature(rj.content.replace(b'"quarantine"', b'"accept"', 1), pem)
    rh = c.get(f"/api/reports/{run_id}/report.html")
    assert rh.status_code == 200 and rh.headers["content-type"].startswith("text/html")
    assert "sandbox" in rh.headers["content-security-policy"] and b"<html" in rh.content[:1000].lower()
    import re

    assert not re.search(rb"""(src|href)\s*=\s*["']?\s*(https?:)?//""", rh.content, re.IGNORECASE), "external resource in HTML"
    rb = c.get(f"/api/reports/{run_id}/bundle.zip")
    assert rb.status_code == 200 and rb.headers["content-type"] == "application/zip"
    z = zipfile.ZipFile(io.BytesIO(rb.content))
    assert z.testzip() is None
    names = set(z.namelist())
    assert {"report.json", "report.sig", "report.html", "public_key.pem", "inference_records.jsonl",
            "verify_report.py", "SHA256SUMS"} <= names
    for line in z.read("SHA256SUMS").decode().splitlines():
        digest, name = line.split(None, 1)
        assert hashlib.sha256(z.read(name.strip())).hexdigest() == digest
    assert z.read("report.json") == rj.content
    # the bundled standalone verifier agrees
    z.extractall(tmp_path)
    out = subprocess.run([sys.executable, "verify_report.py", "report.json", "--pubkey", "public_key.pem"],
                         cwd=tmp_path, capture_output=True, text=True, timeout=120, check=False)
    assert out.returncode == 0, out.stdout + out.stderr
    assert c.get("/api/reports/run-doesnotexist/report.json").status_code == 404


def test_audit_log_verified_with_every_step(runs_api):
    c = runs_api["client"]
    log = _get_json(c, "/api/audit-log")
    assert log["verified"] is True, log["detail"]
    assert log["head"] == log["entries"][-1]["entry_hash"]
    steps = ["scenario.started", "dataset.audit.completed", "model.comparison.completed", "provenance.chain.verified",
             "provenance.tamper.tested", "shift.assessed", "shift.assessed", "report.generated"]
    for which in ("clean", "attack"):
        run_id = runs_api[which + "_run"]
        events = [e["event"] for e in log["entries"] if e["details"].get("run_id") == run_id or e["subject"] == run_id]
        expected = [e for e in steps if not (which == "clean" and e == "shift.assessed")]
        if which == "clean":
            expected.insert(expected.index("report.generated"), "shift.assessed")
        assert events == expected, events
        entries = [e for e in log["entries"] if e["details"].get("run_id") == run_id]
        audit_e = next(e for e in entries if e["event"] == "dataset.audit.completed")
        assert len(audit_e["details"]["dataset_manifest_sha256"]) == 64 and len(audit_e["details"]["result_digest"]) == 64
        rep_e = next(e for e in entries if e["event"] == "report.generated")
        rj = c.get(f"/api/reports/{run_id}/report.json").content
        assert rep_e["details"]["report_json_sha256"] == hashlib.sha256(rj).hexdigest()


def test_path_traversal_is_refused(runs_api):
    c = runs_api["client"]
    run = _get_json(c, f"/api/runs/{runs_api['attack_run']}")
    aid = run["dataset_audit_id"]
    bad = [
        f"/api/audits/{aid}/images/..%2F..%2F..%2Fpyproject.toml",
        f"/api/audits/{aid}/images/../../../pyproject.toml",
        f"/api/audits/{aid}/images/zzzzzzzzzzzzzzzz",
        f"/api/audits/..%2F{aid}/images/0000000000000000",
        "/api/audits/..%2F..%2Fetc/images/0000000000000000",
        "/api/artifacts/..%2F..%2F/pyproject.toml",
        "/api/artifacts/keys/signing_key.pem",
        "/api/artifacts/..%2Fkeys/signing_key.pem",
        "/api/artifacts/%2e%2e/%2e%2e",
        "/api/artifacts/ns/..%5C..%5Cpyproject.toml",
        "/api/shift/sets/..%2Freference/images/0000000000000000",
        "/api/shift/sets/reference/images/..%2F..%2Freference.json",
        "/api/battery/..%2Fbattery.json",
        "/api/battery/..%2F..%2Fmodels%2Fmodels.json.png",
        "/api/scenario-keys/..%2F..%2Fconfig",
        "/api/scenario-keys/..%2Fmodels%2Fmodels",
        "/api/reports/..%2Fkeys/report.json",
        "/api/runs/..%2F..",
    ]
    for url in bad:
        r = c.get(url)
        assert r.status_code in (400, 404), (url, r.status_code)
        assert b"PRIVATE KEY" not in r.content
    # legitimate counterparts work
    assert c.get("/api/scenario-keys/demo-attack").status_code == 200
    assert c.get("/api/battery/ref-00.png").status_code == 200


# ---------------------------------------------------------------------------------------------- uploads & limits


def test_oversized_uploads_get_413(public_api):
    from cvia.api.middleware import body_limit

    c = public_api["client"]
    limit = body_limit("POST", "/api/audits", public_api["ctx"].settings.limits)
    huge = b"PK\x03\x04" + b"\0" * (limit + 10)
    # declared Content-Length above the route's body limit: rejected before the body is read
    r = c.post("/api/audits", files={"file": ("big.zip", huge, "application/zip")})
    assert r.status_code == 413 and r.json()["error"]["code"] == "too_large"
    # within the body limit but above the file limit (4096 bytes): refused while the upload is copied
    big = b"PK\x03\x04" + b"\0" * 10_000
    r = c.post("/api/audits", files={"file": ("big.zip", big, "application/zip")})
    assert r.status_code == 413 and "limit" in r.json()["error"]["message"]
    # streamed without Content-Length (chunked): cut off while receiving
    boundary = "cviaboundary"
    head = (f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"big.zip\"\r\n"
            "Content-Type: application/zip\r\n\r\n").encode()
    tail = f"\r\n--{boundary}--\r\n".encode()
    sent = []

    def gen():
        yield head
        for _ in range(limit // 65536 + 4):
            sent.append(1)
            yield b"\0" * 65536
        yield tail

    r = c.post("/api/audits", content=gen(), headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
    assert r.status_code == 413, r.text
    assert r.json()["error"]["code"] == "too_large"
    # oversized JSON body
    r = c.post("/api/models/compare", content=b'{"x": "' + b"a" * 70_000 + b'"}',
               headers={"Content-Type": "application/json"})
    assert r.status_code == 413
    r = c.post("/api/shift/assess", files={"file": ("b.zip", big, "application/zip")})
    assert r.status_code == 413


def test_public_mode_refuses_pytorch_uploads(public_api):
    c = public_api["client"]
    ts = (ASSETS / "models" / "approved_detector_v1.torchscript.pt").read_bytes()
    r = c.post("/api/models", files={"file": ("model.pt", ts, "application/octet-stream")},
               data={"name": "ts", "access_level": "white_box"})
    assert r.status_code in (400, 403), r.text
    err = r.json()["error"]
    assert "pickle" in err["message"].lower() and "public mode" in err["message"].lower()
    pickled = b"\x80\x04\x95" + b"\0" * 64
    r = c.post("/api/models", files={"file": ("weights.pth", pickled, "application/octet-stream")},
               data={"access_level": "black_box"})
    assert r.status_code in (400, 403) and "pickle" in r.json()["error"]["message"].lower()
    meta = _get_json(c, "/api/meta")
    assert meta["mode"] == "public" and meta["torch"]["allowed"] is False


def test_public_mode_runs_one_job_at_a_time(public_api):
    c = public_api["client"]
    ctx = public_api["ctx"]
    import threading

    gate = threading.Event()

    def blocker(handle):
        handle.step("wait")
        gate.wait(30)
        handle.done("wait")
        return {}

    ctx.jobs.submit("test", blocker, [("wait", "blocking test job")])
    try:
        r = c.post("/api/scenarios/clean/run", json={"seed": None})
        assert r.status_code == 409 and r.json()["error"]["code"] == "job_busy"
        r = c.post("/api/shift/assess", json={"batch": "batch-a"})
        assert r.status_code == 409
        r = c.post("/api/reset")
        assert r.status_code == 409
        assert _get_json(c, "/api/health")["jobs_running"] == 1
    finally:
        gate.set()
    deadline = time.monotonic() + 10
    while ctx.jobs.active_count() and time.monotonic() < deadline:
        time.sleep(0.05)
    # seeded generation is bounded in public mode
    r = c.post("/api/scenarios/attack/run", json={"seed": 5, "n_per_contributor": 65})
    assert r.status_code == 422


def test_model_upload_and_compare(light_api):
    c = light_api["client"]
    data = (ASSETS / "models" / "approved_detector_v1.onnx").read_bytes()
    r = c.post("/api/models", files={"file": ("copy.onnx", data, "application/octet-stream")},
               data={"name": "deployed copy", "access_level": "black_box"})
    assert r.status_code == 201, r.text
    info = r.json()
    assert info["source"] == "uploaded" and info["approved"] is True  # approval is bound to the digest
    assert info["sha256"] == hashlib.sha256(data).hexdigest()
    assert any(m["model_id"] == info["model_id"] for m in _get_json(c, "/api/models"))
    r = c.post("/api/models/compare", json={"reference_id": "approved_detector_v1", "candidate_id": info["model_id"],
                                            "access_level": "black_box", "trigger_audit_id": None})
    assert r.status_code == 202
    job = _wait_job(c, r.json())
    assert job["status"] == "done", job["error"]
    res = _get_json(c, f"/api/comparisons/{job['result']['comparison_id']}")
    assert res["verdict"] == "identical" and res["access_level"] == "black_box"
    wb = next(ch for ch in res["checks"] if ch["check_id"] == "whitebox.parameters")
    assert wb["status"] == "not_assessed" and wb["not_assessed_reason"]
    r = c.post("/api/models", files={"file": ("junk.onnx", b"not a model at all", "application/octet-stream")},
               data={"access_level": "black_box"})
    assert r.status_code in (400, 422) and r.json()["error"]["code"]


def test_signed_inference_and_verification_endpoints(light_api):
    c = light_api["client"]
    r = c.post("/api/provenance/infer", json={"model_id": "approved_detector_v1", "battery_id": "ref-01"})
    assert r.status_code == 201, r.text
    rec = r.json()
    assert rec["sequence"] == 0 and rec["input_source"] == "battery:ref-01"
    png = c.get("/api/battery/ref-02.png").content
    r = c.post("/api/provenance/infer", files={"file": ("scene.png", png, "image/png")},
               data={"model_id": "vendor_update_v1_1"})
    assert r.status_code == 201, r.text
    assert r.json()["sequence"] == 1 and r.json()["input_source"].startswith("upload:")
    r = c.post("/api/provenance/infer", json={"model_id": "approved_detector_v1", "battery_id": "nope"})
    assert r.status_code == 404
    v = c.post("/api/provenance/verify", json={"records": None}).json()
    assert v["n_records"] == 2 and v["n_valid"] == 1
    upl = v["records"][1]
    assert not upl["valid"] and any(ch["check"] == "input_digest" and ch["status"] == "pass" for ch in upl["checks"])
    # exported bundle, re-verified as an uploaded records.jsonl
    ex = c.get("/api/provenance/export")
    assert ex.status_code == 200
    z = zipfile.ZipFile(io.BytesIO(ex.content))
    jsonl = z.read("records.jsonl")
    v2 = c.post("/api/provenance/verify", files={"file": ("records.jsonl", jsonl, "application/x-ndjson")}).json()
    assert v2["n_records"] == 2 and v2["n_valid"] == 1
    # an edited detection in the uploaded file is caught
    envs = [json.loads(line) for line in jsonl.decode().splitlines() if line.strip()]
    if envs[0]["payload"]["output"]["detections"]:
        envs[0]["payload"]["output"]["detections"][0]["score"] = "0.999999"
    else:
        envs[0]["payload"]["input"]["source"] = "battery:ref-09"
    v3 = c.post("/api/provenance/verify", json={"records": envs}).json()
    assert not v3["records"][0]["valid"]
    pem = c.get("/api/provenance/public_key.pem")
    assert pem.status_code == 200 and pem.content.startswith(b"-----BEGIN PUBLIC KEY-----")


def test_dataset_upload_audit(light_api, tmp_path):
    from cvia.scenarios.build import build_scenario

    c = light_api["client"]
    ds = tmp_path / "ds"
    build_scenario(21, "clean", ds, key_path=tmp_path / "key.json", n_per_contributor=8)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for p in sorted(ds.rglob("*")):
            if p.is_file():
                z.write(p, p.relative_to(ds).as_posix())
    r = c.post("/api/audits", files={"file": ("collection.zip", buf.getvalue(), "application/zip")},
               data={"name": "uploaded-collection"})
    assert r.status_code == 202, r.text
    job = _wait_job(c, r.json())
    assert job["status"] == "done", job["error"]
    audit = _get_json(c, f"/api/audits/{job['result']['audit_id']}")
    assert audit["dataset"]["n_images"] >= 40 and len(audit["contributors"]) == 5
    assert c.get(audit["images"][0]["uri"]).status_code == 200
    r = c.post("/api/audits", files={"file": ("x.zip", b"this is not a zip", "application/zip")})
    assert r.status_code == 422 and r.json()["error"]["code"] == "not_a_zip"


def test_shift_assess_bundled_batch(light_api):
    c = light_api["client"]
    r = c.post("/api/shift/assess", json={"batch": "batch-a"})
    assert r.status_code == 202
    job = _wait_job(c, r.json())
    assert job["status"] == "done", job["error"]
    res = _get_json(c, f"/api/shift/{job['result']['shift_id']}")
    assert res["batch"]["name"] == "batch-a" and res["verdict"]
    assert res["shift_id"] == job["result"]["shift_id"]


def test_reset_clears_results_but_keeps_key(tmp_path, monkeypatch):
    monkeypatch.setenv("CVIA_DATA_DIR", str(tmp_path / "d"))
    _ctx, client = _client(_settings(tmp_path / "d"))
    with client:
        key_id = _get_json(client, "/api/meta")["public_key"]["key_id"]
        r = client.post("/api/provenance/infer", json={"model_id": "approved_detector_v1", "battery_id": "ref-00"})
        assert r.status_code == 201
        assert len(_get_json(client, "/api/audit-log")["entries"]) == 1
        r = client.post("/api/reset")
        assert r.status_code == 200 and r.json() == {"ok": True}
        assert client.get("/api/provenance").status_code == 404
        assert _get_json(client, "/api/audit-log")["entries"] == []
        assert _get_json(client, "/api/runs") == []
        assert _get_json(client, "/api/meta")["public_key"]["key_id"] == key_id


def test_public_inference_log_is_bounded(public_api):
    c = public_api["client"]
    for _ in range(3):
        r = c.post("/api/provenance/infer", json={"model_id": "approved_detector_v1", "battery_id": "ref-00"})
        assert r.status_code == 201, r.text
    r = c.post("/api/provenance/infer", json={"model_id": "approved_detector_v1", "battery_id": "ref-00"})
    assert r.status_code == 409 and r.json()["error"]["code"] == "log_full"
    v = c.post("/api/provenance/verify", json={"records": None}).json()
    assert v["valid"] and v["n_records"] == 3
    # the same input signed three times gives three distinct records (fresh run_id / nonce each time)
    assert len({rec["run_id"] for rec in _get_json(c, "/api/provenance")["records"]}) == 3
    # TorchScript is never executed in public mode
    r = c.post("/api/provenance/infer", json={"model_id": "approved_detector_v1_ts", "battery_id": "ref-00"})
    assert r.status_code in (403, 409)
