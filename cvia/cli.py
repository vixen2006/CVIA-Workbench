"""Command-line interface: ``python -m cvia <command>`` (docs/dev/API_CONTRACT.md, "CLI").

    python -m cvia serve [--host 0.0.0.0] [--port 8000]
    python -m cvia scenario run {clean,attack} [--seed N] [--out DIR]
    python -m cvia audit DATASET_DIR [--reference DIR] [--out FILE.json]
    python -m cvia models list
    python -m cvia models compare REF_ID CAND_ID [--access white_box|black_box|artifact] [--out FILE.json]
    python -m cvia infer --model ID --image PATH [--log FILE.jsonl]
    python -m cvia verify RECORDS.jsonl --pubkey PEM [--approved JSON] [--checkpoint JSON]
    python -m cvia shift --batch DIR [--reference DIR] [--out FILE.json]
    python -m cvia generate --seed N --variant {clean,attack} --out DIR [--key FILE]
    python -m cvia selfcheck

Every analysis runs fully offline with the same code as the API. Exit codes: 0 success (``verify``: chain valid;
``selfcheck``: every check passed), 1 negative result (chain invalid / a selfcheck failed), 2 usage or input error.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import shutil
import socket
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
import zipfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

from cvia import TOOL_NAME, __version__

EXIT_OK, EXIT_NEGATIVE, EXIT_USAGE = 0, 1, 2


class CliError(Exception):
    """Input/usage error reported without a traceback (exit code 2)."""


def _out(msg: str = "") -> None:
    print(msg, flush=True)


def _err(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def _settings():
    from cvia.config import get_settings

    return get_settings()


def _cli_logging(verbose: bool = False) -> None:
    """CLI commands log to stderr (stdout carries results, e.g. ``models list --json``); WARNING unless -v."""
    import logging

    import cvia.logging_setup as ls

    if ls._CONFIGURED:
        return

    class _Stderr(logging.StreamHandler):
        """Always writes to the *current* sys.stderr (it may be replaced, e.g. by test capture)."""

        @property
        def stream(self):  # type: ignore[override]
            return sys.stderr

        @stream.setter
        def stream(self, _value) -> None:
            pass

    handler = _Stderr()
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)-5s %(name)s: %(message)s", "%Y-%m-%dT%H:%M:%S"))
    root = logging.getLogger("cvia")
    root.setLevel(logging.INFO if verbose else logging.WARNING)
    root.addHandler(handler)
    root.propagate = False
    ls._CONFIGURED = True  # later setup_logging() calls (e.g. create_app) keep this configuration


def _context():
    from cvia.context import AppContext

    return AppContext(_settings())


def _write_json(path: str | Path, obj: Any) -> Path:
    from cvia.store import dump_json_file

    p = Path(path)
    dump_json_file(p, obj)
    return p


def _job_listener() -> Callable:
    seen: dict[str, str] = {}

    def listen(st) -> None:
        for s in st.steps:
            if seen.get(s.key) != s.status:
                seen[s.key] = s.status
                if s.status == "running":
                    _err(f"  ... {s.label}")
                elif s.status in ("done", "skipped", "error"):
                    dur = f"{s.duration_s:6.2f} s" if s.duration_s is not None else "     -  "
                    _err(f"  {s.status.upper():7s} {s.label:36s} {dur}  {s.detail}")

    return listen


# ---------------------------------------------------------------------------------------------- serve


def cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    from cvia.api.app import create_app

    s = _settings()
    host = args.host or s.host
    port = args.port or s.port
    app = create_app()
    uvicorn.run(app, host=host, port=port, log_level=s.log_level.lower(), workers=1, timeout_keep_alive=5)
    return EXIT_OK


# ---------------------------------------------------------------------------------------------- scenario


def cmd_scenario_run(args: argparse.Namespace) -> int:
    from cvia.jobs import JobHandle
    from cvia.pipeline import SCENARIO_STEPS, ScenarioInputError, report_paths, run_scenario

    ctx = _context()
    ctx.check_assets()
    handle = JobHandle.standalone("scenario", SCENARIO_STEPS, listener=_job_listener())
    _err(f"{TOOL_NAME} {__version__}: running the {args.scenario} scenario "
         f"({'bundled demo data' if args.seed is None else f'seed {args.seed}'}, {ctx.settings.mode} mode)")
    try:
        run = run_scenario(ctx, args.scenario, args.seed, handle, n_per_contributor=args.n_per_contributor)
    except ScenarioInputError as e:
        raise CliError(str(e)) from None
    paths = report_paths(ctx, run.run_id) or {}
    out_dir = Path(args.out) if args.out else None
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        for name, src in paths.items():
            shutil.copyfile(src, out_dir / name)
        durations = handle.durations()
        _write_json(out_dir / "run.json", {"run": run.model_dump(mode="json"), "step_durations_s": durations,
                                           "mode": ctx.settings.mode, "tool": ctx.tool()})
    _out(f"run {run.run_id}: {run.headline}")
    _out(f"total {run.runtime_s:.2f} s; steps: " + ", ".join(
        f"{k} {v:.2f}s" for k, v in handle.durations().items() if v is not None))
    where = out_dir if out_dir is not None else (paths["report.json"].parent if paths else None)
    if where is not None:
        _out(f"report.json, report.html, bundle.zip written to {where}")
    _out(f"verify the signature: python verify_report.py report.json --pubkey public_key.pem (inside bundle.zip); "
         f"signing key {ctx.signing_key.key_id}")
    return EXIT_OK


# ---------------------------------------------------------------------------------------------- audit


def cmd_audit(args: argparse.Namespace) -> int:
    from cvia.core.findings import new_id
    from cvia.datasets.loader import load_collection, load_image_folder
    from cvia.detectors.audit import ReferenceSet, run_dataset_audit

    ctx = _context()
    root = Path(args.dataset_dir)
    if not root.is_dir():
        raise CliError(f"dataset directory not found: {root}")
    ds = load_collection(root, limits=ctx.settings.limits)
    ref = None
    if not args.no_reference:
        if args.reference:
            items, meta = load_image_folder(args.reference, limits=ctx.settings.limits)
            ref = ReferenceSet(name=str(meta.get("name", "reference")), items=items, meta=meta)
        else:
            ref = ctx.reference_set()
    audit_id = new_id("audit")
    last = [0.0]

    def progress(stage: str, frac: float) -> None:
        if frac - last[0] >= 0.1 or frac >= 1.0:
            last[0] = frac
            _err(f"  {frac * 100:5.1f}%  {stage}")

    out = run_dataset_audit(ds, ref, audit_id, store=ctx.artifacts, progress=progress)
    res = out.result
    ctx.store.put("audits", audit_id, res, extra={"image_paths": out.image_paths})
    _out(f"audit {audit_id}: {res.dataset.n_images} images, {len(res.dataset.contributors)} contributors, "
         f"{len(res.findings)} findings ({res.runtime_s:.1f} s); reference: "
         f"{res.reference.name if res.reference else 'none (pooled other contributors)'}")
    _out(f"{'contributor':14s} {'risk':>6s}  {'band':9s} disposition")
    for c in sorted(res.contributors, key=lambda c: (-c.risk_score, c.contributor)):
        _out(f"{c.contributor:14s} {c.risk_score:6.1f}  {c.band:9s} {c.disposition}")
    for t in res.candidate_triggers:
        _out(f"candidate trigger {t.trigger_id}: {t.size[0]}x{t.size[1]} px, {t.placement}, "
             f"target label {t.target_label}")
    if args.out:
        _out(f"result written to {_write_json(args.out, res)}")
    return EXIT_OK


# ---------------------------------------------------------------------------------------------- models


def cmd_models_list(args: argparse.Namespace) -> int:
    ctx = _context()
    models = ctx.registry.list()
    if args.json:
        _out(json.dumps([m.model_dump(mode="json") for m in models], indent=2))
        return EXIT_OK
    _out(f"{'model_id':26s} {'format':12s} {'approved':8s} {'exec':5s} {'sha256':18s} name")
    for m in models:
        _out(f"{m.model_id:26s} {m.format:12s} {m.approved!s:8s} {'yes' if m.trusted_for_execution else 'no':5s} "
             f"{m.sha256[:16]}.. {m.name} {m.version or ''}")
    for issue in ctx.registry.issues:
        _out(f"registry issue: {issue}")
    return EXIT_OK


def cmd_models_compare(args: argparse.Namespace) -> int:
    from cvia.core.findings import new_id
    from cvia.core.schemas import DatasetAuditResult
    from cvia.pipeline import compare_for_api

    ctx = _context()
    for mid in (args.reference_id, args.candidate_id):
        if not ctx.registry.has(mid):
            raise CliError(f"unknown model id {mid!r}; see 'python -m cvia models list'")
    audit = None
    if args.trigger_audit:
        audit = DatasetAuditResult.model_validate_json(Path(args.trigger_audit).read_text(encoding="utf-8"))
    res = compare_for_api(ctx, args.reference_id, args.candidate_id, args.access, new_id("cmp"), audit)
    ctx.store.put("comparisons", res.comparison_id, res)
    _out(f"{res.reference.model_id} -> {res.candidate.model_id} ({res.access_level}): {res.verdict}")
    _out(res.verdict_summary)
    for c in res.checks:
        why = f" - {c.not_assessed_reason}" if c.not_assessed_reason else ""
        _out(f"  {c.check_id:26s} {c.status:13s} {c.outcome or '':9s} {c.summary}{why}")
    _out("establishes: " + "; ".join(res.establishes))
    _out("does not establish: " + "; ".join(res.does_not_establish))
    if args.out:
        _out(f"result written to {_write_json(args.out, res)}")
    return EXIT_OK


# ---------------------------------------------------------------------------------------------- provenance


def cmd_infer(args: argparse.Namespace) -> int:
    from cvia.core.imageio import ImageLoadError, load_rgb
    from cvia.models.adapters import config_for
    from cvia.provenance.records import InferenceLog, ProvenanceService

    ctx = _context()
    if not ctx.registry.has(args.model):
        raise CliError(f"unknown model id {args.model!r}")
    img_path = Path(args.image)
    try:
        data = img_path.read_bytes()
        lim = ctx.settings.limits
        image = load_rgb(data, max_pixels=lim.max_image_pixels, max_side=lim.max_image_side)
    except (OSError, ImageLoadError) as e:
        raise CliError(f"cannot read image {img_path}: {e}") from None
    if args.log:
        lp = Path(args.log)
        if lp.suffix != ".jsonl":
            raise CliError("--log must be a .jsonl file (its stem is the log id)")
        try:
            log = InferenceLog(log_id=lp.stem, directory=lp.parent if str(lp.parent) else ".")
        except ValueError as e:
            raise CliError(f"cannot append to {lp}: {e}") from None
    else:
        log = InferenceLog()
    svc = ProvenanceService(key=ctx.signing_key, log=log)
    info = ctx.registry.get(args.model)
    adapter = ctx.registry.adapter(args.model)
    env, dets = svc.record_inference(adapter, info, image, f"file:{img_path.name}"[:500], config_for(adapter, None),
                                     input_bytes=data)
    p = env["payload"]
    _out(f"record #{p['sequence']} of log {p['log_id']} signed by key {p['key_id']} ({ctx.signing_key.source}); "
         f"record_hash {env['record_hash'][:16]}..")
    for d in dets:
        _out(f"  {d['label']:14s} {d['score']:.3f}  bbox {[round(v, 1) for v in d['bbox']]}")
    if args.log:
        _out(f"appended to {Path(args.log)}")
    else:
        _out(json.dumps(env, indent=2))
    if args.pubkey_out:
        Path(args.pubkey_out).write_text(ctx.public_key_pem, encoding="ascii")
        _out(f"public key written to {args.pubkey_out}")
    if not ctx.signing_key.persistent:
        _err("note: the signing key is ephemeral (public mode without CVIA_SIGNING_KEY); keep --pubkey-out to verify")
    return EXIT_OK


def cmd_verify(args: argparse.Namespace) -> int:
    from cvia.provenance.records import parse_jsonl
    from cvia.provenance.verify import verify_records

    lim = _settings().limits
    try:
        records = parse_jsonl(Path(args.records).read_bytes(), lim.max_records_per_verify)
        pem = Path(args.pubkey).read_text(encoding="ascii")
        approved = json.loads(Path(args.approved).read_text(encoding="utf-8")) if args.approved else None
        checkpoint = json.loads(Path(args.checkpoint).read_text(encoding="utf-8")) if args.checkpoint else None
    except (OSError, ValueError) as e:
        raise CliError(f"cannot read the verification inputs: {e}") from None
    res = verify_records(records, pem, approved, checkpoint)
    _out(res.summary)
    for rv in res.records:
        state = "valid  " if rv.valid else "INVALID"
        seq = f"#{rv.sequence}" if rv.sequence is not None else f"line {rv.index + 1}"
        _out(f"  {state} {seq:>8s}  {rv.failures[0] if rv.failures else ''}")
    for e in res.errors:
        _out(f"  log: {e}")
    if args.out:
        _write_json(args.out, res)
    _out("CHAIN VALID" if res.valid else "CHAIN INVALID")
    return EXIT_OK if res.valid else EXIT_NEGATIVE


# ---------------------------------------------------------------------------------------------- shift


def cmd_shift(args: argparse.Namespace) -> int:
    from cvia.context import ImageSet
    from cvia.core.findings import new_id
    from cvia.datasets.loader import load_image_folder
    from cvia.shift import assess_shift

    ctx = _context()
    lim = ctx.settings.limits
    try:
        items, meta = load_image_folder(args.batch, limits=lim)
    except FileNotFoundError as e:
        raise CliError(str(e)) from None
    name = str(meta.get("name") or Path(args.batch).name)
    batch = ImageSet.build(name, items, meta, title=str(meta.get("title") or name), summary_name=name,
                           source="uploaded")
    if args.reference:
        ritems, rmeta = load_image_folder(args.reference, limits=lim, max_images=max(lim.max_shift_images, 1000))
        rname = str(rmeta.get("name") or "reference")
        ref = ImageSet.build("reference", ritems, rmeta, title=rname, summary_name=rname, source="uploaded")
    else:
        ref = ctx.reference()
    res = assess_shift(ref.items, batch.items, ref.summary, batch.summary, new_id("shift"), store=ctx.artifacts,
                       batch_description=batch.title)
    _out(f"{batch.summary.name} ({batch.summary.n_images} images) vs {ref.summary.name}: {res.verdict}")
    _out(res.verdict_summary)
    _out(f"MMD^2 {res.score.value:.4f} (threshold {res.score.threshold:.4f}, p={res.score.p_value:.3f}); "
         + "; ".join(f"{i.label}: {'TRIGGERED' if i.triggered else 'no'}" for i in res.indicators))
    if args.out:
        _out(f"result written to {_write_json(args.out, res)}")
    return EXIT_OK


# ---------------------------------------------------------------------------------------------- generate


def cmd_generate(args: argparse.Namespace) -> int:
    from cvia.scenarios.build import build_scenario

    out = Path(args.out).resolve()
    key = Path(args.key).resolve() if args.key else None
    if key is not None and (key == out or out in key.parents):
        raise CliError("the answer key must be written outside the dataset directory (it is ground truth that "
                       "analysis code must never see)")
    if not 0 <= args.seed <= 2**31 - 1:
        raise CliError("seed must be in [0, 2^31-1]")
    t0 = time.perf_counter()
    info = build_scenario(args.seed, args.variant, out, key_path=key, n_per_contributor=args.n_per_contributor)
    n = info.get("n_images") if isinstance(info, dict) else None
    _out(f"{args.variant} scenario (seed {args.seed}) written to {out} in {time.perf_counter() - t0:.1f} s"
         + (f" ({n} images)" if n else ""))
    if key is not None:
        _out(f"answer key (ground truth, keep apart from the data) written to {key}")
    return EXIT_OK


# ---------------------------------------------------------------------------------------------- selfcheck


@dataclasses.dataclass
class _Check:
    name: str
    status: str = "FAIL"
    seconds: float = 0.0
    detail: str = ""


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _http_get(url: str, timeout: float = 10.0) -> tuple[int, dict, bytes]:
    req = urllib.request.Request(url, headers={"Accept": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, dict(r.headers), r.read()
    except urllib.error.HTTPError as e:
        return e.code, dict(e.headers or {}), e.read()


def cmd_selfcheck(args: argparse.Namespace) -> int:
    """Air-gap install check: asset manifest + a fast smoke of every capability on tiny inputs."""
    s = _settings()
    base = Path(s.data_dir)
    base.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="cvia-selfcheck-", dir=base))
    checks: list[_Check] = []
    state: dict[str, Any] = {}
    _out(f"{TOOL_NAME} {__version__} selfcheck - mode={s.mode}, assets={s.assets_dir}")

    def run(name: str, fn: Callable[[], str]) -> None:
        c = _Check(name)
        t0 = time.perf_counter()
        try:
            c.detail = fn() or ""
            c.status = "PASS"
        except AssertionError as e:
            c.detail = str(e) or "assertion failed"
        except Exception as e:  # noqa: BLE001 - every failure is reported in the table
            c.detail = f"{type(e).__name__}: {e}"[:300]
        c.seconds = time.perf_counter() - t0
        checks.append(c)
        _out(f"  {c.status:4s}  {c.name:44s} {c.seconds:6.1f}s  {c.detail}")

    try:
        from cvia.context import AppContext

        settings = dataclasses.replace(s, data_dir=work / "data")
        ctx_box: dict[str, Any] = {}

        def c_assets() -> str:
            from cvia.scenarios.manifest import verify_manifest

            r = verify_manifest(s.assets_dir)
            assert r.get("ok"), (f"manifest check failed: {r.get('error', '')} mismatched={r.get('mismatched', [])[:5]}"
                                 f" missing={r.get('missing', [])[:5]}")
            return f"{r['checked']} files verified, digest {r['digest'][:16]}"

        def c_context() -> str:
            ctx = AppContext(settings)
            ctx_box["ctx"] = ctx
            b = ctx.battery()
            ref = ctx.reference()
            assert not ctx.registry.issues, f"model registry issues: {ctx.registry.issues}"
            approved = ctx.registry.approved_digests()
            assert approved, "no approved model in the registry"
            return (f"{len(ctx.registry.list())} models ({len(approved)} approved), battery {len(b)} inputs verified, "
                    f"reference {ref.summary.n_images} images")

        def c_audit() -> str:
            from cvia.datasets.loader import load_collection
            from cvia.detectors.audit import run_dataset_audit
            from cvia.scenarios.build import build_scenario

            ctx = ctx_box["ctx"]
            ds_dir = work / "tiny-attack"
            build_scenario(11, "attack", ds_dir, key_path=work / "keys" / "tiny-attack.json", n_per_contributor=12)
            ds = load_collection(ds_dir, limits=ctx.settings.limits)
            out = run_dataset_audit(ds, ctx.reference_set(), "audit-selfcheck", store=ctx.artifacts)
            res = out.result
            errs = [d.detector for d in res.detectors if d.status == "error"]
            assert not errs, f"detectors failed: {errs}"
            assert len(res.contributors) == len(ds.contributors) >= 2, "contributor risk was not assessed"
            state["audit"] = res
            top = max(res.contributors, key=lambda c: c.risk_score)
            return (f"{res.dataset.n_images} images, {len(res.detectors)} detector runs, {len(res.findings)} findings; "
                    f"top risk {top.risk_score:.1f}")

        def c_model() -> str:
            from cvia.models.compare import compare_models

            ctx = ctx_box["ctx"]
            res = compare_models(ctx.registry, "approved_detector_v1", "field_copy_v1", "white_box", "cmp-selfcheck",
                                 store=ctx.artifacts, battery=ctx.battery())
            pd = res.param_diff
            assert res.verdict == "modified", f"expected verdict 'modified' for the edited field copy, got {res.verdict}"
            assert pd is not None and pd.n_changed >= 1, "the parameter edit was not localised"
            state["comparison"] = res
            return f"approved vs field copy: {res.verdict}, {pd.n_changed}/{pd.n_tensors} tensors changed"

        def c_provenance() -> str:
            from cvia.models.adapters import config_for
            from cvia.provenance.keys import SigningKey
            from cvia.provenance.records import InferenceLog, ProvenanceService
            from cvia.provenance.tamper import TAMPER_KINDS, run_tamper_demo
            from cvia.provenance.verify import verify_records

            ctx = ctx_box["ctx"]
            key = SigningKey.generate("ephemeral")
            svc = ProvenanceService(key=key, log=InferenceLog())
            ad = ctx.registry.adapter("approved_detector_v1")
            info = ctx.registry.get("approved_detector_v1")
            cfg = config_for(ad, None)
            for item in ctx.battery().reference_scenes()[:4]:
                svc.record_inference(ad, info, item.image, f"battery:{item.id}", cfg)
            envs, cp = svc.envelopes(), svc.checkpoint()
            approved = ctx.registry.approved_digests()
            v = verify_records(envs, key.public_key_pem, approved, cp)
            assert v.valid and v.n_valid == len(envs), f"untampered log rejected: {v.summary}"
            missed = [k for k in TAMPER_KINDS
                      if not run_tamper_demo(envs, k, key.public_key_pem, approved, target_sequence=1,
                                             checkpoint=cp).detected]
            assert not missed, f"tampering not detected: {missed}"
            state.update(verification=v, key=key, envelopes=envs, checkpoint=cp, approved=approved)
            return f"{len(envs)} records signed and verified; {len(TAMPER_KINDS)}/{len(TAMPER_KINDS)} tamper kinds detected"

        def c_shift() -> str:
            from cvia.shift import ShiftParams, assess_shift

            ctx = ctx_box["ctx"]
            ref = ctx.reference()
            bs = ctx.bundled_batch("batch-b")
            assert bs is not None, "bundled shift batch 'batch-b' missing"
            small = bs.items[:16]
            summary = bs.summary.model_copy(update={"n_images": len(small)})
            res = assess_shift(ref.items, small, ref.summary, summary, "shift-selfcheck", store=ctx.artifacts,
                               params=ShiftParams(n_null=200, n_permutations=200, n_bootstrap=50))
            state["shift"] = res
            return (f"16 images of batch-b: {res.verdict} (MMD^2 {res.score.value:.3f}, threshold "
                    f"{res.score.threshold:.3f})")

        def c_report() -> str:
            from cvia.core.findings import utc_now_iso
            from cvia.core.schemas import RunSummary
            from cvia.provenance.audit_log import AuditLog
            from cvia.reporting import (
                build_report,
                export_report_bundle,
                render_html,
                verify_report_signature,
            )

            key = state["key"]
            alog = AuditLog(key)
            alog.append("selfcheck.started", "selfcheck", {"version": __version__})
            run = RunSummary(run_id="run-selfcheck", scenario="custom", created_at=utc_now_iso(), status="done")
            rep = build_report(run, state.get("audit"), state.get("comparison"), state.get("verification"), [],
                               [state["shift"]] if "shift" in state else [], alog.entries(), alog.head(),
                               signer=key, mode=s.mode)
            assert verify_report_signature(rep, key.public_key_pem), "report signature does not verify"
            html = render_html(rep)
            bundle = export_report_bundle(rep, html, state["envelopes"], key.public_key_pem, state["approved"],
                                          state["checkpoint"])
            import io

            with zipfile.ZipFile(io.BytesIO(bundle)) as z:
                assert z.testzip() is None, "bundle CRC error"
                assert "report.json" in z.namelist() and "report.sig" in z.namelist(), "bundle incomplete"
            return f"signed report {rep.overall_disposition}; HTML {len(html) // 1024} KB; bundle {len(bundle) // 1024} KB"

        def c_api() -> str:
            import uvicorn

            from cvia.api.app import create_app

            ctx = ctx_box["ctx"]
            app = create_app(ctx, startup_checks=False)
            port = _free_port()
            server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning",
                                                   lifespan="on", access_log=False))
            th = threading.Thread(target=server.run, daemon=True, name="cvia-selfcheck-server")
            th.start()
            try:
                deadline = time.monotonic() + 30
                while not server.started:
                    assert time.monotonic() < deadline, "the HTTP server did not start within 30 s"
                    assert th.is_alive(), "the HTTP server exited during start-up"
                    time.sleep(0.05)
                base_url = f"http://127.0.0.1:{port}"
                st, _h, body = _http_get(base_url + "/api/health")
                assert st == 200 and json.loads(body)["status"] == "ok", f"/api/health -> {st}"
                st, _h, body = _http_get(base_url + "/api/meta")
                meta = json.loads(body)
                assert st == 200 and meta["models"], f"/api/meta -> {st}"
                st, hdr, body = _http_get(base_url + "/")
                assert st == 200 and b"<html" in body[:500].lower(), f"UI index -> {st}"
                csp = {k.lower(): v for k, v in hdr.items()}.get("content-security-policy", "")
                assert "default-src 'self'" in csp, "security headers missing"
                st, _h, _b = _http_get(base_url + "/api/../../etc/passwd")
                assert st in (400, 404), f"path escape answered {st}"
            finally:
                server.should_exit = True
                th.join(timeout=15)
            return f"health, meta, UI and security headers OK on 127.0.0.1:{port}"

        run("asset manifest (SHA-256 of every bundled file)", c_assets)
        run("model registry, battery, reference set", c_context)
        if "ctx" in ctx_box:
            run("dataset audit (tiny generated collection)", c_audit)
            run("model integrity (approved vs edited copy)", c_model)
            run("signed inference, verification, tamper demos", c_provenance)
            run("distribution shift (16-image batch)", c_shift)
            if "key" in state:
                run("assurance report (sign, verify, HTML, bundle)", c_report)
            run("HTTP API + UI (local server)", c_api)
            ctx_box["ctx"].close()
    finally:
        shutil.rmtree(work, ignore_errors=True)

    n_fail = sum(1 for c in checks if c.status != "PASS")
    expected = 8
    if len(checks) < expected:
        n_fail += expected - len(checks)
    _out("")
    _out(f"{'check':46s} result   time")
    for c in checks:
        _out(f"{c.name:46s} {c.status:6s} {c.seconds:6.1f}s")
    _out(f"SELFCHECK {'PASS' if n_fail == 0 else 'FAIL'}: {len(checks) - sum(1 for c in checks if c.status != 'PASS')}"
         f"/{expected} checks passed")
    if args.json:
        Path(args.json).write_text(json.dumps({"ok": n_fail == 0, "checks": [dataclasses.asdict(c) for c in checks]},
                                              indent=2), encoding="utf-8")
    return EXIT_OK if n_fail == 0 else EXIT_NEGATIVE


# ---------------------------------------------------------------------------------------------- parser


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m cvia", description=f"{TOOL_NAME} {__version__} - offline CLI")
    ap.add_argument("--version", action="version", version=f"{TOOL_NAME} {__version__}")
    ap.add_argument("-v", "--verbose", action="store_true", help="log progress (INFO) to stderr")
    sub = ap.add_subparsers(dest="command", metavar="COMMAND")

    p = sub.add_parser("serve", help="run the web workbench (API + UI)")
    p.add_argument("--host", default=None, help="bind address (default: HOST env or 0.0.0.0)")
    p.add_argument("--port", type=int, default=None, help="port (default: PORT env or 8000)")
    p.set_defaults(func=cmd_serve)

    p = sub.add_parser("scenario", help="run a demonstration scenario end to end")
    ssub = p.add_subparsers(dest="scenario_command", metavar="ACTION")
    r = ssub.add_parser("run", help="full offline pipeline -> report.json / report.html / bundle.zip")
    r.add_argument("scenario", choices=["clean", "attack"])
    r.add_argument("--seed", type=int, default=None, help="generate a fresh scenario with this seed "
                                                          "(default: the bundled demo data)")
    r.add_argument("--out", default=None, help="directory for report.json, report.html, bundle.zip, run.json")
    r.add_argument("--n-per-contributor", type=int, default=None, help=argparse.SUPPRESS)
    r.set_defaults(func=cmd_scenario_run)

    p = sub.add_parser("audit", help="audit a multi-contributor COCO/YOLO collection")
    p.add_argument("dataset_dir")
    p.add_argument("--reference", default=None, help="declared clean reference image folder (default: bundled)")
    p.add_argument("--no-reference", action="store_true", help="screen OOD against pooled other contributors")
    p.add_argument("--out", default=None, help="write the DatasetAuditResult JSON here")
    p.set_defaults(func=cmd_audit)

    p = sub.add_parser("models", help="model registry and integrity comparison")
    msub = p.add_subparsers(dest="models_command", metavar="ACTION")
    m = msub.add_parser("list", help="list registered models")
    m.add_argument("--json", action="store_true")
    m.set_defaults(func=cmd_models_list)
    m = msub.add_parser("compare", help="compare a candidate model with a reference")
    m.add_argument("reference_id")
    m.add_argument("candidate_id")
    m.add_argument("--access", choices=["white_box", "black_box", "artifact"], default="white_box")
    m.add_argument("--trigger-audit", default=None, help="audit result JSON whose recovered trigger is probed")
    m.add_argument("--out", default=None)
    m.set_defaults(func=cmd_models_compare)

    p = sub.add_parser("infer", help="run a model on an image and append a signed inference record")
    p.add_argument("--model", required=True)
    p.add_argument("--image", required=True)
    p.add_argument("--log", default=None, help="append to this JSONL log (its file stem is the log id)")
    p.add_argument("--pubkey-out", default=None, help="also write the signer's public key PEM here")
    p.set_defaults(func=cmd_infer)

    p = sub.add_parser("verify", help="verify a signed inference-record chain")
    p.add_argument("records")
    p.add_argument("--pubkey", required=True, help="the signer's public key (PEM), from a trusted source")
    p.add_argument("--approved", default=None, help="approved-model registry JSON")
    p.add_argument("--checkpoint", default=None, help="signed checkpoint JSON (detects tail truncation)")
    p.add_argument("--out", default=None, help="write the ChainVerificationResult JSON here")
    p.set_defaults(func=cmd_verify)

    p = sub.add_parser("shift", help="assess an incoming image batch against the reference")
    p.add_argument("--batch", required=True)
    p.add_argument("--reference", default=None, help="reference image folder (default: bundled)")
    p.add_argument("--out", default=None)
    p.set_defaults(func=cmd_shift)

    p = sub.add_parser("generate", help="generate a synthetic multi-contributor scenario")
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--variant", choices=["clean", "attack"], required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--key", default=None, help="answer-key file (kept outside --out)")
    p.add_argument("--n-per-contributor", type=int, default=64)
    p.set_defaults(func=cmd_generate)

    p = sub.add_parser("selfcheck", help="verify the installation: asset manifest + smoke test of every capability")
    p.add_argument("--json", default=None, help="also write the results as JSON")
    p.set_defaults(func=cmd_selfcheck)
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    func = getattr(args, "func", None)
    if func is None:
        ap.print_help()
        return EXIT_USAGE
    if func is not cmd_serve:
        _cli_logging(args.verbose)
    try:
        return int(func(args) or 0)
    except CliError as e:
        _err(f"error: {e}")
        return EXIT_USAGE
    except KeyboardInterrupt:
        _err("interrupted")
        return 130


if __name__ == "__main__":
    sys.exit(main())
