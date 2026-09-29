#!/usr/bin/env python3
"""Docker-less stand-in for "build the image and launch it": a clean-venv install + end-to-end smoke test.

What it does (standard library only):

1. creates a fresh virtual environment (default ``var/smoke-venv``; ``--fresh`` deletes and recreates it). The venv
   does not see the system/user site-packages, so a package missing from ``requirements.lock`` fails the run;
2. ``pip install -r requirements.lock`` into it. Network is used only here; with ``--wheelhouse DIR`` the install
   is fully offline (``--no-index --find-links DIR``), which is the air-gapped path;
3. ``pip check`` and a check that torch is *not* importable (the public runtime set is torch-free);
4. starts ``<venv python> -m uvicorn cvia.api.app:app`` in **public** mode on a free loopback port with
   ``CVIA_DATA_DIR`` in a temporary directory and the same environment as the Docker image (single thread,
   ``MALLOC_ARENA_MAX=2``), then waits for ``GET /api/health``;
5. checks the UI is served at ``/`` and that ``index.html`` references no external http(s) resource;
6. ``POST /api/scenarios/attack/run`` and polls ``GET /api/jobs/{job_id}`` until the job finishes;
7. downloads ``GET /api/reports/{run_id}/bundle.zip``. The zip must pass CRC checks and contain a
   ``report.json`` for this run whose ``SHA256SUMS`` match; the report signature is then checked with the
   bundle's own ``verify_report.py`` under the venv interpreter;
8. stops the server. It then runs ``<venv python> -m cvia selfcheck`` in public mode with its own temporary data
   dir, after the server has stopped so that the two never compete for memory on a small machine;
9. prints a PASS/FAIL table. The exit code is 0 only if every check passed.

Usage::

    python scripts/smoke_venv.py                       # reuse var/smoke-venv if present
    python scripts/smoke_venv.py --fresh               # recreate the venv from scratch
    python scripts/smoke_venv.py --wheelhouse wheelhouse --fresh   # offline install (air-gap rehearsal)

Nothing here is simulated. A check whose prerequisite failed is reported as SKIP and counts as not passed.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import shutil
import socket
import stat
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
PASS, FAIL, SKIP = "PASS", "FAIL", "SKIP"

# Same runtime environment as the Docker image (see Dockerfile ENV).
IMAGE_ENV = {
    "CVIA_MODE": "public",
    "PYTHONUNBUFFERED": "1",
    "PYTHONDONTWRITEBYTECODE": "1",
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MALLOC_ARENA_MAX": "2",
    "PYTHONNOUSERSITE": "1",
}


# ------------------------------------------------------------------------------------------------ results


@dataclass
class Check:
    name: str
    status: str = SKIP
    seconds: float = 0.0
    detail: str = ""
    waived: bool = False  # skipped on explicit request (e.g. --skip-install); shown as SKIP, not counted


@dataclass
class Report:
    checks: list[Check] = field(default_factory=list)

    def add(self, name: str) -> Check:
        c = Check(name)
        self.checks.append(c)
        return c

    def ok(self) -> bool:
        counted = [c for c in self.checks if not c.waived]
        return bool(counted) and all(c.status == PASS for c in counted)

    def print_table(self) -> None:
        w = max(len(c.name) for c in self.checks)
        print()
        print(f"{'check':<{w}}  result  seconds  detail")
        print(f"{'-' * w}  ------  -------  {'-' * 50}")
        for c in self.checks:
            detail = " | ".join(line.strip() for line in c.detail.splitlines() if line.strip())
            if len(detail) > 240:
                detail = detail[:237] + "..."
            print(f"{c.name:<{w}}  {c.status:<6}  {c.seconds:7.1f}  {detail}")
        counted = [c for c in self.checks if not c.waived]
        n_pass = sum(c.status == PASS for c in counted)
        waived = len(self.checks) - len(counted)
        print(f"\n{n_pass}/{len(counted)} checks passed" + (f" ({waived} waived by option)" if waived else "")
              + f" -> {'PASS' if self.ok() else 'FAIL'}")


class Timer:
    def __init__(self, check: Check):
        self.check = check

    def __enter__(self) -> Check:
        self.t0 = time.perf_counter()
        return self.check

    def __exit__(self, exc_type, exc, tb) -> bool:
        self.check.seconds = time.perf_counter() - self.t0
        if exc is not None:
            self.check.status = FAIL
            self.check.detail = (self.check.detail + " " if self.check.detail else "") + f"{type(exc).__name__}: {exc}"
            return not isinstance(exc, KeyboardInterrupt)  # record and continue; never swallow Ctrl+C
        return False


# ------------------------------------------------------------------------------------------------ helpers


def venv_python(venv_dir: Path) -> Path:
    return venv_dir / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def _rm_readonly(func, path, _exc):  # Windows: pip leaves read-only files
    os.chmod(path, stat.S_IWRITE)
    func(path)


def rmtree(path: Path) -> None:
    if path.exists():
        if sys.version_info >= (3, 12):
            shutil.rmtree(path, onexc=_rm_readonly)
        else:
            shutil.rmtree(path, onerror=_rm_readonly)


def tail(text: str, n: int = 25) -> str:
    lines = text.strip().splitlines()
    return "\n".join(lines[-n:])


def run(cmd: list[str], timeout: float, cwd: Path | None = None, env: dict | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(
        [str(c) for c in cmd], cwd=str(cwd) if cwd else None, env=env, capture_output=True, text=True,
        encoding="utf-8", errors="replace", timeout=timeout,
    )


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


# Loopback traffic must never go through a proxy configured in the environment.
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def http(method: str, url: str, body: dict | None = None, timeout: float = 60.0) -> tuple[int, dict, bytes]:
    """Return (status, headers, body). HTTP errors are returned, not raised; connection errors raise."""
    data = None
    headers = {"Accept": "*/*"}
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, method=method, headers=headers)
    try:
        with _OPENER.open(req, timeout=timeout) as r:
            return r.status, {k.lower(): v for k, v in r.headers.items()}, r.read()
    except urllib.error.HTTPError as e:
        return e.code, {k.lower(): v for k, v in (e.headers or {}).items()}, e.read() or b""


def api_error(status: int, raw: bytes) -> str:
    try:
        err = json.loads(raw.decode("utf-8")).get("error", {})
        return f"HTTP {status} {err.get('code', '')}: {err.get('message', '')}".strip()
    except Exception:
        return f"HTTP {status}: {raw[:200]!r}"


_EXTERNAL_PATTERNS = (
    # resource-loading elements (plain <a href> hyperlinks are not resource loads and are not flagged)
    re.compile(r"""<(?:script|link|img|iframe|source|video|audio|embed|object|track|input)\b[^>]*?"""
               r"""\b(?:src|href|data|srcset|poster)\s*=\s*["']\s*((?:https?:)?//[^"'\s]+)""", re.I),
    re.compile(r"""url\(\s*["']?\s*((?:https?:)?//[^"')\s]+)""", re.I),  # inline CSS
    re.compile(r"""@import\s+["']\s*((?:https?:)?//[^"'\s]+)""", re.I),
)


def external_resources(html: str) -> list[str]:
    """External (http/https/protocol-relative) resources an HTML document would load."""
    return [m for p in _EXTERNAL_PATTERNS for m in p.findall(html)]


def server_env(data_dir: Path) -> dict:
    env = {k: v for k, v in os.environ.items() if not k.startswith("CVIA_") and k not in ("PYTHONHOME", "VIRTUAL_ENV")}
    env.update(IMAGE_ENV)
    env["CVIA_DATA_DIR"] = str(data_dir)
    extra = os.environ.get("PYTHONPATH", "")
    env["PYTHONPATH"] = str(REPO_ROOT) + (os.pathsep + extra if extra else "")
    return env


def popen_kwargs() -> dict:
    # POSIX: own process group, so the whole tree can be signalled. Windows: taskkill /T handles the tree.
    return {} if os.name == "nt" else {"start_new_session": True}


def stop_process(proc: subprocess.Popen, grace_s: float = 10.0) -> str:
    """Stop the server *and its children*.

    On Windows a venv's Scripts\\python.exe (and the Store python alias) is a launcher whose child is the real
    interpreter, so terminating only the launcher would orphan uvicorn and keep the port bound.
    """
    if proc.poll() is not None:
        return f"already exited (code {proc.returncode})"
    if os.name == "nt":
        subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True, timeout=60)
        try:
            proc.wait(timeout=grace_s)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=grace_s)
        return f"process tree terminated (taskkill /T, code {proc.returncode})"
    import signal
    try:
        os.killpg(proc.pid, signal.SIGTERM)  # uvicorn shuts down gracefully on SIGTERM
    except ProcessLookupError:
        pass
    try:
        proc.wait(timeout=grace_s)
        return f"stopped by SIGTERM (code {proc.returncode})"
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait(timeout=grace_s)
        return f"killed after {grace_s:.0f}s grace (code {proc.returncode})"


def port_closed(base: str, wait_s: float = 10.0) -> bool:
    """True once nothing answers on the server's address any more (no orphaned child keeps it)."""
    deadline = time.monotonic() + wait_s
    while time.monotonic() < deadline:
        try:
            http("GET", base + "/api/health", timeout=2)
        except (urllib.error.URLError, OSError):
            return True
        time.sleep(0.5)
    return False


# ------------------------------------------------------------------------------------------------ main


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Fresh-venv install of requirements.lock + public-mode end-to-end smoke test (Docker-less "
                    "stand-in for building and launching the image).")
    ap.add_argument("--venv", type=Path, default=REPO_ROOT / "var" / "smoke-venv", help="venv directory")
    ap.add_argument("--fresh", action="store_true", help="delete and recreate the venv")
    ap.add_argument("--python", default=sys.executable, help="base interpreter for the venv (default: this one)")
    ap.add_argument("--lock", type=Path, default=REPO_ROOT / "requirements.lock", help="pinned requirements file")
    ap.add_argument("--wheelhouse", type=Path, default=None,
                    help="install offline from this directory of wheels (--no-index --find-links)")
    ap.add_argument("--skip-install", action="store_true", help="reuse the venv as is (no pip install)")
    ap.add_argument("--app", default="cvia.api.app:app", help="ASGI app import path (default: %(default)s)")
    ap.add_argument("--scenario", default="attack", choices=["attack", "clean"], help="scenario to run")
    ap.add_argument("--install-timeout", type=float, default=1800.0)
    ap.add_argument("--health-timeout", type=float, default=180.0, help="seconds to wait for /api/health")
    ap.add_argument("--job-timeout", type=float, default=900.0, help="seconds to wait for the scenario job")
    ap.add_argument("--selfcheck-timeout", type=float, default=900.0)
    ap.add_argument("--keep-temp", action="store_true", help="keep the temporary data/log directory")
    ap.add_argument("--json", type=Path, default=None, help="also write the check table as JSON to this path")
    args = ap.parse_args(argv)
    # absolute paths: Windows CreateProcess does not reliably resolve relative interpreter paths
    args.venv = args.venv.resolve()
    args.lock = args.lock.resolve()
    if args.wheelhouse:
        args.wheelhouse = args.wheelhouse.resolve()

    rep = Report()
    vpy = venv_python(args.venv)
    tmp = Path(tempfile.mkdtemp(prefix="cvia-smoke-"))
    server: subprocess.Popen | None = None
    server_log_fh = None
    base = ""
    run_id: str | None = None
    bundle: bytes | None = None
    install_ok = False

    print(f"repo      : {REPO_ROOT}")
    print(f"venv      : {args.venv}")
    print(f"lock      : {args.lock}")
    print(f"temp dir  : {tmp}")
    if os.environ.get("PYTHONPATH"):
        print(f"note      : inherited PYTHONPATH={os.environ['PYTHONPATH']!r} is appended; isolation is reduced")

    try:
        # 1. venv ---------------------------------------------------------------------------------------
        c = rep.add("venv created")
        with Timer(c):
            if args.fresh:
                rmtree(args.venv)
            if not vpy.exists():
                args.venv.parent.mkdir(parents=True, exist_ok=True)
                r = run([args.python, "-m", "venv", args.venv], timeout=600)
                if r.returncode != 0:
                    raise RuntimeError(f"python -m venv failed:\n{tail(r.stdout + r.stderr)}")
                c.detail = "created"
            else:
                c.detail = "reused (use --fresh to recreate)"
            r = run([vpy, "-c", "import sys; print(sys.version.split()[0], sys.prefix != sys.base_prefix)"], timeout=120)
            if r.returncode != 0:
                raise RuntimeError(f"venv interpreter does not run:\n{tail(r.stderr)}")
            ver, isolated = r.stdout.split()
            if isolated != "True":
                raise RuntimeError("interpreter is not running inside a venv")
            major_minor = tuple(int(x) for x in ver.split(".")[:2])
            c.detail += f"; Python {ver}"
            if major_minor < (3, 11):
                raise RuntimeError(f"requirements.lock needs Python >= 3.11 (numpy 2.4, onnxruntime 1.29), got {ver}")
            c.status = PASS

        venv_ok = c.status == PASS

        # 2. install ------------------------------------------------------------------------------------
        c = rep.add("pip install -r requirements.lock")
        if not venv_ok:
            c.detail = "venv unavailable"
        elif args.skip_install:
            c.status, c.waived, c.detail = SKIP, True, "waived by --skip-install (venv reused as is; pip check still runs)"
            install_ok = True
        else:
            with Timer(c):
                cmd = [vpy, "-m", "pip", "install", "--disable-pip-version-check", "--no-input",
                       "--only-binary=:all:", "-r", args.lock]
                if args.wheelhouse:
                    cmd += ["--no-index", "--find-links", args.wheelhouse]
                r = run(cmd, timeout=args.install_timeout, cwd=REPO_ROOT)
                if r.returncode != 0:
                    raise RuntimeError(f"pip install failed (exit {r.returncode}):\n{tail(r.stdout + r.stderr)}")
                n = sum(1 for line in args.lock.read_text(encoding="utf-8").splitlines()
                        if re.match(r"^[A-Za-z0-9]", line.strip()))
                c.status = PASS
                c.detail = f"{n} pins" + (" from wheelhouse (offline)" if args.wheelhouse else "")
                install_ok = True

        c = rep.add("pip check (dependency closure consistent)")
        if install_ok:
            with Timer(c):
                r = run([vpy, "-m", "pip", "check", "--disable-pip-version-check"], timeout=300)
                c.status = PASS if r.returncode == 0 else FAIL
                c.detail = tail(r.stdout + r.stderr, 3).replace("\n", " | ")
        else:
            c.detail = "install failed"

        c = rep.add("torch absent from runtime venv")
        if install_ok:
            with Timer(c):
                r = run([vpy, "-c", "import importlib.util as u; print(u.find_spec('torch') is None)"], timeout=120)
                c.status = PASS if r.stdout.strip() == "True" else FAIL
                c.detail = "not importable" if c.status == PASS else f"torch importable: {tail(r.stdout + r.stderr, 2)}"
        else:
            c.detail = "install failed"

        # 3. server -------------------------------------------------------------------------------------
        c = rep.add("server healthy (public mode)")
        if install_ok:
            with Timer(c):
                port = free_port()
                base = f"http://127.0.0.1:{port}"
                data_dir = tmp / "data"
                data_dir.mkdir()
                log_path = tmp / "server.log"
                server_log_fh = open(log_path, "w", encoding="utf-8", errors="replace")
                cmd = [str(vpy), "-m", "uvicorn", args.app, "--host", "127.0.0.1", "--port", str(port),
                       "--workers", "1", "--no-access-log", "--timeout-keep-alive", "5"]
                server = subprocess.Popen(cmd, cwd=str(REPO_ROOT), env=server_env(data_dir),
                                          stdout=server_log_fh, stderr=subprocess.STDOUT, **popen_kwargs())
                deadline = time.monotonic() + args.health_timeout
                last = "no response"
                health = None
                while time.monotonic() < deadline:
                    if server.poll() is not None:
                        server_log_fh.flush()
                        raise RuntimeError(f"server exited with code {server.returncode}:\n"
                                           f"{tail(log_path.read_text(encoding='utf-8', errors='replace'))}")
                    try:
                        st, _, raw = http("GET", base + "/api/health", timeout=5)
                        if st == 200:
                            health = json.loads(raw.decode("utf-8"))
                            break
                        last = api_error(st, raw)
                    except (urllib.error.URLError, OSError, ValueError) as e:
                        last = f"{type(e).__name__}: {e}"
                    time.sleep(0.5)
                if health is None:
                    server_log_fh.flush()
                    raise RuntimeError(f"/api/health not ready after {args.health_timeout:.0f}s ({last}):\n"
                                       f"{tail(log_path.read_text(encoding='utf-8', errors='replace'))}")
                problems = []
                if health.get("status") != "ok":
                    problems.append(f"status={health.get('status')!r}")
                if health.get("mode") != "public":
                    problems.append(f"mode={health.get('mode')!r} (expected 'public')")
                c.status = FAIL if problems else PASS
                c.detail = (f"{base} version={health.get('version')} mode={health.get('mode')} "
                            f"rss={health.get('memory_rss_mb')}MB" + (f"; {', '.join(problems)}" if problems else ""))
        else:
            c.detail = "install failed"
        server_ok = c.status == PASS

        c = rep.add("UI served at / without external resources")
        if server_ok:
            with Timer(c):
                st, hdr, raw = http("GET", base + "/", timeout=30)
                html = raw.decode("utf-8", errors="replace")
                external = sorted(set(external_resources(html)))
                if st != 200 or "html" not in hdr.get("content-type", ""):
                    c.status, c.detail = FAIL, f"HTTP {st} content-type={hdr.get('content-type')}"
                elif external:
                    c.status, c.detail = FAIL, f"external references in index.html: {external[:3]}"
                else:
                    c.status, c.detail = PASS, f"{len(raw)} bytes, no external resource loads in index.html"
        else:
            c.detail = "server not healthy"

        # 4. scenario job -------------------------------------------------------------------------------
        c = rep.add(f"{args.scenario} scenario job completed")
        if server_ok:
            with Timer(c):
                st, _, raw = http("POST", f"{base}/api/scenarios/{args.scenario}/run", {"seed": None}, timeout=60)
                if st not in (200, 201, 202):
                    raise RuntimeError(api_error(st, raw))
                job = json.loads(raw.decode("utf-8"))
                job_id = job["job_id"]
                deadline = time.monotonic() + args.job_timeout
                seen = ""
                while job.get("status") not in ("done", "error"):
                    if time.monotonic() > deadline:
                        raise RuntimeError(f"job {job_id} not finished after {args.job_timeout:.0f}s "
                                           f"(status {job.get('status')}, progress {job.get('progress')})")
                    if server is not None and server.poll() is not None:
                        raise RuntimeError(f"server died during the job (exit {server.returncode})")
                    time.sleep(0.6)
                    st, _, raw = http("GET", f"{base}/api/jobs/{job_id}", timeout=30)
                    if st != 200:
                        raise RuntimeError(f"polling job: {api_error(st, raw)}")
                    job = json.loads(raw.decode("utf-8"))
                    running = [s.get("label", s.get("key")) for s in job.get("steps", []) if s.get("status") == "running"]
                    now = ", ".join(running)
                    if now and now != seen:
                        print(f"  job {job_id}: {now} ({float(job.get('progress') or 0):.0%})")
                        seen = now
                if job["status"] == "error":
                    raise RuntimeError(f"job failed: {job.get('error')}")
                run_id = (job.get("result") or {}).get("run_id")
                if not run_id:
                    raise RuntimeError(f"job finished without result.run_id: {job.get('result')}")
                steps = job.get("steps", [])
                c.status = PASS
                c.detail = (f"run_id={run_id}; steps done "
                            f"{sum(s.get('status') == 'done' for s in steps)}/{len(steps)}")
        else:
            c.detail = "server not healthy"

        # 5. report bundle ------------------------------------------------------------------------------
        c = rep.add("bundle.zip valid with report.json")
        report = None
        if run_id:
            with Timer(c):
                st, hdr, raw = http("GET", f"{base}/api/reports/{run_id}/bundle.zip", timeout=300)
                if st != 200:
                    raise RuntimeError(api_error(st, raw))
                zf = zipfile.ZipFile(io.BytesIO(raw))
                bad = zf.testzip()
                if bad is not None:
                    raise RuntimeError(f"CRC error in member {bad}")
                names = zf.namelist()
                if "report.json" not in names:
                    raise RuntimeError(f"report.json missing; members: {names[:10]}")
                report = json.loads(zf.read("report.json").decode("utf-8"))
                problems = []
                if not str(report.get("schema_version", "")).startswith("cvia.assurance-report/"):
                    problems.append(f"schema_version={report.get('schema_version')!r}")
                if (report.get("run") or {}).get("run_id") != run_id:
                    problems.append(f"report.run.run_id={(report.get('run') or {}).get('run_id')!r} != {run_id}")
                bundle = raw
                c.status = FAIL if problems else PASS
                c.detail = (f"{len(raw)} bytes, {len(names)} members, {report.get('schema_version')}, "
                            f"overall={report.get('overall_disposition')}" + (f"; {problems}" if problems else ""))
        else:
            c.detail = "no run"

        c = rep.add("bundle SHA256SUMS match")
        if bundle is not None:
            with Timer(c):
                zf = zipfile.ZipFile(io.BytesIO(bundle))
                if "SHA256SUMS" not in zf.namelist():
                    raise RuntimeError("SHA256SUMS missing from bundle")
                mismatches, n = [], 0
                for line in zf.read("SHA256SUMS").decode("utf-8").splitlines():
                    if not line.strip():
                        continue
                    digest, name = line.split(None, 1)
                    name = name.strip().lstrip("*")
                    n += 1
                    if name not in zf.namelist() or hashlib.sha256(zf.read(name)).hexdigest() != digest.lower():
                        mismatches.append(name)
                c.status = PASS if n and not mismatches else FAIL
                c.detail = f"{n} files listed" + (f"; mismatched: {mismatches[:5]}" if mismatches else "")
        else:
            c.detail = "no bundle"

        c = rep.add("report signature verifies (bundled verifier)")
        if bundle is not None:
            with Timer(c):
                out = tmp / "bundle"
                zipfile.ZipFile(io.BytesIO(bundle)).extractall(out)
                if not (out / "verify_report.py").exists():
                    raise RuntimeError("verify_report.py missing from bundle")
                if not (out / "report.sig").exists():
                    raise RuntimeError("report is unsigned (report.sig missing)")
                r = run([vpy, "verify_report.py", "report.json", "--pubkey", "public_key.pem"], timeout=300, cwd=out)
                c.status = PASS if r.returncode == 0 else FAIL
                c.detail = f"exit {r.returncode}: " + tail(r.stdout + r.stderr, 2).replace("\n", " | ")
        else:
            c.detail = "no bundle"

    finally:
        # 6. stop server --------------------------------------------------------------------------------
        c = rep.add("server stopped")
        if server is not None:
            with Timer(c):
                c.detail = stop_process(server)
                closed = port_closed(base) if base else True
                c.status = PASS if server.poll() is not None and closed else FAIL
                if not closed:
                    c.detail += f"; something still answers on {base} (orphaned child process?)"
        else:
            c.detail = "server was not started"
        if server_log_fh is not None:
            server_log_fh.close()

    # 7. selfcheck (after the server has stopped) -------------------------------------------------------
    c = rep.add("python -m cvia selfcheck")
    if install_ok:
        with Timer(c):
            sc_dir = tmp / "selfcheck-data"
            sc_dir.mkdir(exist_ok=True)
            r = run([vpy, "-m", "cvia", "selfcheck"], timeout=args.selfcheck_timeout, cwd=REPO_ROOT,
                    env=server_env(sc_dir))
            c.status = PASS if r.returncode == 0 else FAIL
            c.detail = f"exit {r.returncode}: " + tail(r.stdout + r.stderr, 3).replace("\n", " | ")
    else:
        c.detail = "install failed"

    rep.print_table()
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps({
            "ok": rep.ok(), "python": sys.version.split()[0], "venv": str(args.venv),
            "checks": [c.__dict__ for c in rep.checks]}, indent=2), encoding="utf-8")
    if args.keep_temp or not rep.ok():
        print(f"temp dir kept for inspection: {tmp} (server.log, bundle/)")
    else:
        rmtree(tmp)
    return 0 if rep.ok() else 1


if __name__ == "__main__":
    sys.exit(main())
