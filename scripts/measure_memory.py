#!/usr/bin/env python3
"""Measure the public-mode resource envelope of the CVIA Workbench over the full demo, driven over HTTP.

The script launches ``python -m uvicorn cvia.api.app:app`` with the *current* interpreter in **public** mode
(``CVIA_MODE=public``, ``CVIA_DATA_DIR`` in a temporary directory, the same thread and allocator settings as the
Docker image). It then drives every demo operation of docs/dev/API_CONTRACT.md in sequence:

  health, meta -> clean scenario -> attack scenario (+ run and audit fetch) -> model comparisons
  (approved_detector_v1 vs vendor_update_v1_1 at white_box and black_box, approved vs tampered_head_v1) ->
  provenance infer + verify + the 5 tamper kinds + export -> shift assessment of batch-a..batch-g ->
  report.json / report.html / bundle.zip downloads -> audit log -> reset

A background thread samples the RSS of the server *process tree* every 100 ms (the tree matters: the Windows
Store ``python.exe`` alias is a launcher whose child is the real interpreter). Recorded:

* peak RSS: the maximum of the sampled tree RSS and the OS high-water mark (Linux ``VmHWM``, Windows
  ``peak_wset``), which also catches spikes between samples; plus idle RSS after start-up, RSS after warm-up
  (the first full scenario) and RSS after ``POST /api/reset``;
* per operation: client wall time, server CPU seconds (psutil ``cpu_times`` delta, user + system, whole tree),
  RSS before/after and the peak inside the operation window; HTTP errors are recorded, never hidden;
* a Render-free wall-time **projection** = server CPU seconds / 0.1. This is a projection, not a measurement:
  it assumes CPU-bound work, a core as fast as this machine's and a strict 0.1-CPU quota.

Output: ``eval/memory_public_mode.json`` (``--out``) plus a table on stdout.
Exit codes: 0 = complete and peak RSS <= limit (default 480 MB); 1 = peak RSS above the limit; 2 = the server
did not start, is not in public mode, or the run was interrupted (no JSON written); 3 = the measurement is
incomplete because one or more operations failed (JSON written with ``"complete": false``).
1 MB here = 1,048,576 bytes (MiB), which is how Render states the 512 MB limit.

Requires ``psutil`` (a runtime dependency) and the standard library; it does not import ``cvia``.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import platform
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

try:
    import psutil
except ImportError:  # pragma: no cover
    sys.exit("measure_memory.py needs psutil (pip install -r requirements.lock)")

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT = REPO_ROOT / "eval" / "memory_public_mode.json"
MB = 1024 * 1024
ACCESS_LEVELS = ("white_box", "black_box", "artifact")
DEFAULT_COMPARISONS = (
    "approved_detector_v1:vendor_update_v1_1:white_box",
    "approved_detector_v1:vendor_update_v1_1:black_box",
    "approved_detector_v1:tampered_head_v1:white_box",
)
DEFAULT_BATCHES = "batch-a,batch-b,batch-c,batch-d,batch-e,batch-f,batch-g"
TAMPER_KINDS = ("alter_output", "swap_model", "alter_config", "replay", "break_chain")

# Same runtime environment as the Docker image (see Dockerfile ENV).
IMAGE_ENV = {
    "CVIA_MODE": "public",
    "PYTHONUNBUFFERED": "1",
    "PYTHONDONTWRITEBYTECODE": "1",
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MALLOC_ARENA_MAX": "2",
}


def mb(x: float | int | None) -> float | None:
    return None if x is None else round(x / MB, 1)


# ------------------------------------------------------------------------------------------------ monitor


class TreeMonitor:
    """Samples RSS (and on Windows private bytes) of a process and all its descendants."""

    def __init__(self, root_pid: int, interval_s: float):
        self.root = psutil.Process(root_pid)
        self.interval_s = interval_s
        self.samples: list[tuple[float, int, int | None]] = []  # (monotonic t, tree rss, tree private|None)
        self.host_cpu: list[float] = []
        self._procs: list[psutil.Process] = [self.root]
        self._procs_t = 0.0
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, name="rss-sampler", daemon=True)
        self.t0 = time.monotonic()

    # the tree is refreshed at most once a second: enumerating children scans the process table
    def tree(self, force: bool = False) -> list[psutil.Process]:
        now = time.monotonic()
        with self._lock:
            if force or now - self._procs_t > 1.0:
                try:
                    self._procs = [self.root] + self.root.children(recursive=True)
                except psutil.Error:
                    pass
                self._procs_t = now
            return list(self._procs)

    def read(self) -> tuple[int, int | None] | None:
        rss, priv, alive = 0, 0, False
        has_priv = True
        for p in self.tree():
            try:
                mi = p.memory_info()
            except psutil.Error:
                continue
            alive = True
            rss += mi.rss
            if hasattr(mi, "private"):
                priv += mi.private
            else:
                has_priv = False
        if not alive:
            return None
        return rss, (priv if has_priv else None)

    def rss(self) -> int | None:
        r = self.read()
        return None if r is None else r[0]

    def cpu_seconds(self) -> float:
        total = 0.0
        for p in self.tree(force=True):
            try:
                ct = p.cpu_times()
                total += ct.user + ct.system
            except psutil.Error:
                continue
        return total

    def os_high_water_mark(self) -> tuple[int | None, str]:
        """Sum over the tree of the per-process peak resident size kept by the OS."""
        total, found, source = 0, False, ""
        for p in self.tree(force=True):
            try:
                if sys.platform.startswith("linux"):
                    with open(f"/proc/{p.pid}/status", encoding="ascii", errors="replace") as fh:
                        for line in fh:
                            if line.startswith("VmHWM:"):
                                total += int(line.split()[1]) * 1024
                                found, source = True, "Linux /proc/<pid>/status VmHWM"
                                break
                elif os.name == "nt":
                    total += p.memory_info().peak_wset
                    found, source = True, "Windows peak working set (peak_wset)"
            except (psutil.Error, OSError, ValueError):
                continue
        return (total if found else None), (source or "unavailable on this platform")

    def _loop(self) -> None:
        next_cpu = 0.0
        psutil.cpu_percent(interval=None)
        while not self._stop.is_set():
            r = self.read()
            now = time.monotonic()
            if r is not None:
                with self._lock:
                    self.samples.append((now, r[0], r[1]))
            if now >= next_cpu:
                self.host_cpu.append(psutil.cpu_percent(interval=None))
                next_cpu = now + 1.0
            self._stop.wait(self.interval_s)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=5)

    def peak_between(self, t0: float, t1: float) -> int | None:
        with self._lock:
            vals = [s[1] for s in self.samples if t0 <= s[0] <= t1]
        return max(vals) if vals else None

    def peak(self) -> tuple[int | None, float | None, int | None]:
        with self._lock:
            if not self.samples:
                return None, None, None
            t, rss, _ = max(self.samples, key=lambda s: s[1])
            privs = [s[2] for s in self.samples if s[2] is not None]
        return rss, t, (max(privs) if privs else None)

    def timeline(self, bucket_s: float = 1.0) -> list[list[float]]:
        """[[seconds since launch, max tree RSS MB in the bucket], ...]"""
        out: dict[int, int] = {}
        with self._lock:
            for t, rss, _ in self.samples:
                k = int((t - self.t0) / bucket_s)
                out[k] = max(out.get(k, 0), rss)
        return [[round(k * bucket_s, 1), mb(v)] for k, v in sorted(out.items())]


# ------------------------------------------------------------------------------------------------ http

_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))  # never proxy loopback traffic


class OpError(Exception):
    def __init__(self, message: str, http_status: int | None = None):
        super().__init__(message)
        self.http_status = http_status


def http(method: str, url: str, body: dict | None, timeout: float) -> tuple[int, dict, bytes]:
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


def describe_error(status: int, raw: bytes) -> str:
    try:
        err = json.loads(raw.decode("utf-8")).get("error", {})
        if err:
            return f"HTTP {status} {err.get('code', '')}: {err.get('message', '')}"
    except Exception:
        pass
    return f"HTTP {status}: {raw[:300].decode('utf-8', errors='replace')}"


class Client:
    def __init__(self, base: str, timeout: float, poll_s: float, job_timeout: float, busy_wait: float):
        self.base, self.timeout, self.poll_s = base, timeout, poll_s
        self.job_timeout, self.busy_wait = job_timeout, busy_wait
        self.requests: list[dict] = []  # requests of the current operation (reset by the runner)
        self.n_polls = 0

    def raw(self, method: str, path: str, body: dict | None = None, record: bool = True) -> tuple[int, dict, bytes]:
        t0 = time.perf_counter()
        try:
            st, hdr, data = http(method, self.base + path, body, self.timeout)
        except (urllib.error.URLError, OSError) as e:
            if record:
                self.requests.append({"method": method, "path": path, "status": None,
                                      "seconds": round(time.perf_counter() - t0, 3), "error": str(e)})
            raise OpError(f"{method} {path}: {type(e).__name__}: {e}") from e
        if record:
            self.requests.append({"method": method, "path": path, "status": st, "bytes": len(data),
                                  "seconds": round(time.perf_counter() - t0, 3)})
        return st, hdr, data

    def json(self, method: str, path: str, body: dict | None = None, record: bool = True) -> Any:
        st, _, data = self.raw(method, path, body, record)
        if not 200 <= st < 300:
            raise OpError(f"{method} {path}: {describe_error(st, data)}", st)
        try:
            return json.loads(data.decode("utf-8"))
        except ValueError as e:
            raise OpError(f"{method} {path}: response is not JSON ({e})", st) from e

    def download(self, path: str) -> tuple[bytes, dict]:
        st, hdr, data = self.raw("GET", path)
        if st != 200:
            raise OpError(f"GET {path}: {describe_error(st, data)}", st)
        return data, hdr

    def run_job(self, path: str, body: dict) -> dict:
        """Submit a job (retrying 409 job_busy for up to busy_wait s) and poll it to completion."""
        deadline_busy = time.monotonic() + self.busy_wait
        while True:
            st, _, data = self.raw("POST", path, body)
            if st == 409 and time.monotonic() < deadline_busy:
                time.sleep(2.0)
                continue
            if not 200 <= st < 300:
                raise OpError(f"POST {path}: {describe_error(st, data)}", st)
            job = json.loads(data.decode("utf-8"))
            break
        job_id = job["job_id"]
        deadline = time.monotonic() + self.job_timeout
        while job.get("status") not in ("done", "error"):
            if time.monotonic() > deadline:
                raise OpError(f"job {job_id} ({path}) not finished after {self.job_timeout:.0f}s: "
                              f"status={job.get('status')} progress={job.get('progress')}")
            time.sleep(self.poll_s)
            self.n_polls += 1
            job = self.json("GET", f"/api/jobs/{job_id}", record=False)
        if job["status"] == "error":
            raise OpError(f"job {job_id} ({path}) failed: {job.get('error')}")
        return job


def job_steps(job: dict) -> dict:
    return {s.get("key"): s.get("duration_s") for s in job.get("steps", []) if s.get("duration_s") is not None}


def check_zip(data: bytes, required: tuple[str, ...]) -> dict:
    zf = zipfile.ZipFile(io.BytesIO(data))
    bad = zf.testzip()
    if bad is not None:
        raise OpError(f"zip CRC error in member {bad}")
    names = zf.namelist()
    missing = [n for n in required if n not in names]
    if missing:
        raise OpError(f"zip lacks {missing}; members: {names[:12]}")
    return {"zip_members": len(names)}


# ------------------------------------------------------------------------------------------------ runner


class Runner:
    def __init__(self, client: Client, mon: TreeMonitor, render_cpu: float):
        self.c, self.mon, self.render_cpu = client, mon, render_cpu
        self.ops: list[dict] = []

    def op(self, name: str, fn: Callable[[], dict | None]) -> dict:
        self.c.requests, self.c.n_polls = [], 0
        rss0 = self.mon.rss()
        cpu0 = self.mon.cpu_seconds()
        t0 = time.monotonic()
        rec: dict[str, Any] = {"name": name, "ok": False}
        try:
            rec.update(fn() or {})
            rec["ok"] = True
        except OpError as e:
            rec["error"] = str(e)
            if e.http_status is not None:
                rec["http_status"] = e.http_status
        except Exception as e:  # malformed response etc.; recorded, the run continues
            rec["error"] = f"{type(e).__name__}: {e}"
        t1 = time.monotonic()
        cpu = self.mon.cpu_seconds() - cpu0
        rss1 = self.mon.rss()
        window = [v for v in (self.mon.peak_between(t0, t1), rss0, rss1) if v is not None]
        rec.update({
            "wall_s": round(t1 - t0, 3),
            "server_cpu_s": round(cpu, 3),
            "projected_render_free_s": round(cpu / self.render_cpu, 1),
            "rss_before_mb": mb(rss0),
            "rss_after_mb": mb(rss1),
            "peak_rss_mb": mb(max(window)) if window else None,
            "t_start_s": round(t0 - self.mon.t0, 2),
            "t_end_s": round(t1 - self.mon.t0, 2),
            "requests": self.c.requests,
        })
        if self.c.n_polls:
            rec["job_polls"] = self.c.n_polls
        self.ops.append(rec)
        flag = "ok " if rec["ok"] else "ERR"
        print(f"  [{flag}] {name:<64} {rec['wall_s']:8.2f}s wall {rec['server_cpu_s']:7.2f}s cpu "
              f"peak {rec['peak_rss_mb']} MB" + (f"  <- {rec['error']}" if not rec["ok"] else ""), flush=True)
        return rec


# ------------------------------------------------------------------------------------------------ helpers


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def tail_file(path: Path, n: int = 30) -> str:
    try:
        return "\n".join(path.read_text(encoding="utf-8", errors="replace").strip().splitlines()[-n:])
    except OSError:
        return ""


def model_aliases(assets_dir: Path) -> dict[str, str]:
    """file stem -> model_id from the bundled manifest (e.g. tampered_head_v1 -> its neutral registry id)."""
    try:
        doc = json.loads((assets_dir / "models" / "models.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    models = [m for m in doc.get("models", []) if m.get("file") and m.get("model_id")]
    out = {m["model_id"]: m["model_id"] for m in models}  # registry ids always win over file stems
    for m in models:
        out.setdefault(Path(m["file"]).stem, m["model_id"])  # "x.torchscript.pt" -> "x.torchscript"
    return out


def parse_comparison(spec: str) -> tuple[str, str, str]:
    parts = spec.split(":")
    if len(parts) != 3 or not all(parts) or parts[2] not in ACCESS_LEVELS:
        raise argparse.ArgumentTypeError(f"--compare expects REF:CAND:ACCESS with ACCESS in {ACCESS_LEVELS}, got {spec!r}")
    return parts[0], parts[1], parts[2]


def stop_process(proc: subprocess.Popen, grace_s: float = 10.0) -> None:
    """Terminate the server and all its descendants (on Windows the launched python.exe may be a launcher whose
    child is the real interpreter; killing only the launcher would orphan uvicorn)."""
    try:
        root = psutil.Process(proc.pid)
        procs = root.children(recursive=True) + [root]
    except psutil.Error:
        procs = []
    for p in procs:
        try:
            p.terminate()  # SIGTERM on POSIX (uvicorn shuts down gracefully); TerminateProcess on Windows
        except psutil.Error:
            pass
    _, alive = psutil.wait_procs(procs, timeout=grace_s)
    for p in alive:
        try:
            p.kill()
        except psutil.Error:
            pass
    try:
        proc.wait(timeout=grace_s)
    except subprocess.TimeoutExpired:
        proc.kill()


def print_table(ops: list[dict]) -> None:
    w = max([len(o["name"]) for o in ops] + [9])
    print()
    print(f"{'operation':<{w}}  ok   wall s   cpu s  Render proj s  peak MB  after MB")
    print(f"{'-' * w}  ---  -------  ------  -------------  -------  --------")
    for o in ops:
        print(f"{o['name']:<{w}}  {'yes' if o['ok'] else 'NO ':<3}  {o['wall_s']:7.2f}  {o['server_cpu_s']:6.2f}  "
              f"{o['projected_render_free_s']:13.1f}  {str(o['peak_rss_mb']):>7}  {str(o['rss_after_mb']):>8}")


# ------------------------------------------------------------------------------------------------ main


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Launch the CVIA Workbench in public mode, drive the full demo over HTTP and measure peak "
                    "RSS, per-operation wall time and server CPU seconds.")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT, help="JSON output (default: %(default)s)")
    ap.add_argument("--limit-mb", type=float, default=480.0,
                    help="exit 1 if peak RSS exceeds this many MB (default: %(default)s; Render free = 512)")
    ap.add_argument("--sample-interval", type=float, default=0.1, help="RSS sampling period in s (default 0.1)")
    ap.add_argument("--render-cpu", type=float, default=0.1,
                    help="CPU share used for the Render wall-time projection (default: %(default)s)")
    ap.add_argument("--app", default="cvia.api.app:app", help="ASGI app import path (default: %(default)s)")
    ap.add_argument("--python", default=sys.executable, help="interpreter that runs the server (default: this one)")
    ap.add_argument("--assets-dir", type=Path, default=REPO_ROOT / "assets",
                    help="for resolving model file stems (e.g. tampered_head_v1) to registry ids")
    ap.add_argument("--compare", action="append", type=parse_comparison, metavar="REF:CAND:ACCESS",
                    help="model comparison to run (repeatable). Default: " + ", ".join(DEFAULT_COMPARISONS))
    ap.add_argument("--no-trigger", action="store_true",
                    help="do not pass the attack audit's recovered trigger to the model comparisons")
    ap.add_argument("--batches", default=DEFAULT_BATCHES, help="comma-separated shift batches (default: a..g)")
    ap.add_argument("--health-timeout", type=float, default=180.0)
    ap.add_argument("--assets-timeout", type=float, default=180.0,
                    help="max wait for the start-up asset verification to be reported by /api/health")
    ap.add_argument("--job-timeout", type=float, default=900.0)
    ap.add_argument("--request-timeout", type=float, default=300.0)
    ap.add_argument("--poll-interval", type=float, default=0.6, help="job polling period (the UI uses ~0.6 s)")
    ap.add_argument("--busy-wait", type=float, default=120.0, help="how long to retry 409 job_busy")
    ap.add_argument("--settle", type=float, default=3.0, help="idle seconds before the idle/warm-up RSS readings")
    ap.add_argument("--keep-data", action="store_true", help="keep the temporary data dir and server log")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    comparisons = args.compare or [parse_comparison(s) for s in DEFAULT_COMPARISONS]
    batches = [b.strip() for b in args.batches.split(",") if b.strip()]
    if args.sample_interval <= 0 or args.render_cpu <= 0:
        print("--sample-interval and --render-cpu must be > 0", file=sys.stderr)
        return 2

    tmp = Path(tempfile.mkdtemp(prefix="cvia-mem-"))
    data_dir = tmp / "data"
    data_dir.mkdir()
    log_path = tmp / "server.log"
    port = free_port()
    base = f"http://127.0.0.1:{port}"
    env = {k: v for k, v in os.environ.items() if not k.startswith("CVIA_")}
    env.update(IMAGE_ENV)
    env["CVIA_DATA_DIR"] = str(data_dir)
    extra = os.environ.get("PYTHONPATH", "")
    env["PYTHONPATH"] = str(REPO_ROOT) + (os.pathsep + extra if extra else "")
    cmd = [args.python, "-m", "uvicorn", args.app, "--host", "127.0.0.1", "--port", str(port), "--workers", "1",
           "--no-access-log", "--timeout-keep-alive", "5"]

    print(f"server : {' '.join(cmd)}")
    print(f"data   : {data_dir}  (CVIA_MODE=public)")
    log_fh = open(log_path, "w", encoding="utf-8", errors="replace")
    t_launch = time.monotonic()
    proc = subprocess.Popen(cmd, cwd=str(REPO_ROOT), env=env, stdout=log_fh, stderr=subprocess.STDOUT,
                            **({} if os.name == "nt" else {"start_new_session": True}))
    mon = TreeMonitor(proc.pid, args.sample_interval)
    mon.t0 = t_launch
    mon.start()
    client = Client(base, args.request_timeout, args.poll_interval, args.job_timeout, args.busy_wait)
    runner = Runner(client, mon, args.render_cpu)
    readings: dict[str, Any] = {}
    context: dict[str, Any] = {}
    exit_code = 2
    try:
        # ---- start-up --------------------------------------------------------------------------------
        health = None
        last = "no response"
        while time.monotonic() - t_launch < args.health_timeout:
            if proc.poll() is not None:
                log_fh.flush()
                print(f"server exited with code {proc.returncode} before becoming healthy:\n{tail_file(log_path)}",
                      file=sys.stderr)
                return 2
            try:
                st, _, raw = http("GET", base + "/api/health", None, 5)
                if st == 200:
                    health = json.loads(raw.decode("utf-8"))
                    break
                last = describe_error(st, raw)
            except (urllib.error.URLError, OSError, ValueError) as e:
                last = f"{type(e).__name__}: {e}"
            time.sleep(0.2)
        if health is None:
            log_fh.flush()
            print(f"/api/health not ready after {args.health_timeout:.0f}s ({last}):\n{tail_file(log_path)}",
                  file=sys.stderr)
            return 2
        t_healthy = time.monotonic()
        startup_cpu = mon.cpu_seconds()
        if health.get("mode") != "public":
            print(f"server reports mode={health.get('mode')!r}, expected 'public'; aborting", file=sys.stderr)
            return 2
        runner.ops.append({
            "name": "startup (launch -> /api/health 200)", "ok": True,
            "wall_s": round(t_healthy - t_launch, 3), "server_cpu_s": round(startup_cpu, 3),
            "projected_render_free_s": round(startup_cpu / args.render_cpu, 1),
            "rss_before_mb": None, "rss_after_mb": mb(mon.rss()),
            "peak_rss_mb": mb(mon.peak_between(t_launch, t_healthy)),
            "t_start_s": 0.0, "t_end_s": round(t_healthy - t_launch, 2), "requests": [],
        })
        print(f"  [ok ] startup: healthy after {t_healthy - t_launch:.1f}s, {startup_cpu:.2f}s CPU")

        def wait_assets() -> dict:
            deadline = time.monotonic() + args.assets_timeout
            while time.monotonic() < deadline:
                h = client.json("GET", "/api/health", record=False)
                if h.get("assets") is not None:
                    a = h["assets"]
                    if not a.get("ok"):
                        raise OpError(f"asset verification reported ok=false: {a}")
                    return {"assets": a}
                time.sleep(0.5)
            raise OpError(f"/api/health did not report asset verification within {args.assets_timeout:.0f}s")

        runner.op("start-up asset verification (background)", wait_assets)
        time.sleep(args.settle)
        readings["idle_after_startup_mb"] = mb(mon.rss())

        def get_health() -> dict:
            h = client.json("GET", "/api/health")
            context["health"] = h
            return {"version": h.get("version"), "server_reported_rss_mb": h.get("memory_rss_mb")}

        def get_meta() -> dict:
            m = client.json("GET", "/api/meta")
            context["model_ids"] = [x.get("model_id") for x in m.get("models", [])]
            context["limits"] = m.get("limits")
            return {"mode": m.get("mode"), "n_models": len(m.get("models", []))}

        runner.op("GET /api/health", get_health)
        runner.op("GET /api/meta", get_meta)

        # ---- scenarios -------------------------------------------------------------------------------
        def scenario(name: str) -> Callable[[], dict]:
            def fn() -> dict:
                job = client.run_job(f"/api/scenarios/{name}/run", {"seed": None})
                run_id = (job.get("result") or {}).get("run_id")
                if not run_id:
                    raise OpError(f"job result lacks run_id: {job.get('result')}")
                context[f"run_{name}"] = run_id
                return {"run_id": run_id, "server_step_s": job_steps(job)}
            return fn

        def get_run(name: str) -> Callable[[], dict]:
            def fn() -> dict:
                run = client.json("GET", f"/api/runs/{context[f'run_{name}']}")
                context[f"runsummary_{name}"] = run
                return {"overall_disposition": run.get("overall_disposition"),
                        "server_runtime_s": run.get("runtime_s")}
            return fn

        runner.op("scenario clean (job)", scenario("clean"))
        if context.get("run_clean"):
            runner.op("GET /api/runs/{clean}", get_run("clean"))
        time.sleep(args.settle)
        readings["after_warmup_mb"] = mb(mon.rss())  # after the first full pipeline (models, reference loaded)

        runner.op("scenario attack (job)", scenario("attack"))
        if context.get("run_attack"):
            runner.op("GET /api/runs/{attack}", get_run("attack"))
        audit_id = (context.get("runsummary_attack") or {}).get("dataset_audit_id")
        if audit_id:
            def get_audit() -> dict:
                a = client.json("GET", f"/api/audits/{audit_id}")
                return {"n_findings": len(a.get("findings", [])), "n_images": len(a.get("images", []))}
            runner.op("GET /api/audits/{attack audit}", get_audit)

        # ---- model comparisons -----------------------------------------------------------------------
        aliases = model_aliases(args.assets_dir)
        if "model_ids" not in context:
            try:
                context["model_ids"] = [m.get("model_id") for m in client.json("GET", "/api/models", record=False)]
            except OpError:
                context["model_ids"] = []
        known = set(context["model_ids"])

        def resolve(mid: str) -> tuple[str, str | None]:
            if mid in known:
                return mid, None
            if mid in aliases and aliases[mid] in known:
                return aliases[mid], f"{mid} -> {aliases[mid]} (via assets/models/models.json)"
            raise OpError(f"model {mid!r} is not registered on the server (known: {sorted(known)})")

        for ref, cand, access in comparisons:
            def compare(ref=ref, cand=cand, access=access) -> dict:
                ref_id, n1 = resolve(ref)
                cand_id, n2 = resolve(cand)
                trig = None if args.no_trigger else audit_id
                job = client.run_job("/api/models/compare", {"reference_id": ref_id, "candidate_id": cand_id,
                                                             "access_level": access, "trigger_audit_id": trig})
                cid = (job.get("result") or {}).get("comparison_id")
                if not cid:
                    raise OpError(f"job result lacks comparison_id: {job.get('result')}")
                res = client.json("GET", f"/api/comparisons/{cid}")
                out = {"comparison_id": cid, "reference_id": ref_id, "candidate_id": cand_id,
                       "trigger_audit_id": trig, "verdict": res.get("verdict"), "server_step_s": job_steps(job)}
                notes = [n for n in (n1, n2) if n]
                if notes:
                    out["resolved"] = notes
                return out
            runner.op(f"compare {ref} vs {cand} [{access}]", compare)

        # ---- provenance ------------------------------------------------------------------------------
        def infer() -> dict:
            battery = client.json("GET", "/api/battery")
            items = battery.get("items", [])
            if not items:
                raise OpError("battery has no items")
            pick = next((i for i in items if str(i.get("id", "")).startswith("ref-")), items[0])
            model_id, _ = resolve("approved_detector_v1")
            rec = client.json("POST", "/api/provenance/infer", {"model_id": model_id, "battery_id": pick["id"]})
            return {"battery_id": pick["id"], "sequence": rec.get("sequence"),
                    "n_detections": len(rec.get("detections", []))}

        def verify() -> dict:
            res = client.json("POST", "/api/provenance/verify", {"records": None})
            return {"valid": res.get("valid"), "n_records": res.get("n_records"), "n_valid": res.get("n_valid")}

        runner.op("provenance infer (battery input)", infer)
        runner.op("provenance verify (current log)", verify)
        for kind in TAMPER_KINDS:
            def tamper(kind=kind) -> dict:
                res = client.json("POST", "/api/provenance/tamper", {"kind": kind, "target_sequence": None})
                return {"detected": res.get("detected"), "target_sequence": res.get("target_sequence")}
            runner.op(f"provenance tamper {kind}", tamper)

        def export() -> dict:
            data, _ = client.download("/api/provenance/export")
            return {"bytes": len(data), **check_zip(data, ("records.jsonl", "public_key.pem"))}

        runner.op("provenance export (zip)", export)

        # ---- shift -----------------------------------------------------------------------------------
        try:
            sets = client.json("GET", "/api/shift/sets", record=False)
            available = {b.get("name") for b in sets.get("batches", [])}
        except OpError:
            available = set()
        for b in batches:
            def assess(b=b) -> dict:
                if available and b not in available:
                    raise OpError(f"batch {b!r} not offered by /api/shift/sets ({sorted(available)})")
                job = client.run_job("/api/shift/assess", {"batch": b})
                sid = (job.get("result") or {}).get("shift_id")
                if not sid:
                    raise OpError(f"job result lacks shift_id: {job.get('result')}")
                res = client.json("GET", f"/api/shift/{sid}")
                return {"shift_id": sid, "verdict": res.get("verdict"), "server_step_s": job_steps(job)}
            runner.op(f"shift assess {b} (job)", assess)

        # ---- reports ---------------------------------------------------------------------------------
        for name in ("attack", "clean"):
            run_id = context.get(f"run_{name}")
            if not run_id:
                continue

            def rjson(run_id=run_id) -> dict:
                data, _ = client.download(f"/api/reports/{run_id}/report.json")
                doc = json.loads(data.decode("utf-8"))
                return {"bytes": len(data), "schema_version": doc.get("schema_version")}

            def rhtml(run_id=run_id) -> dict:
                data, hdr = client.download(f"/api/reports/{run_id}/report.html")
                head = data[:2048].decode("utf-8", errors="replace").lower()
                if "<html" not in head and "<!doctype" not in head:
                    raise OpError("report.html does not look like HTML")
                return {"bytes": len(data), "content_type": hdr.get("content-type")}

            def rzip(run_id=run_id) -> dict:
                data, _ = client.download(f"/api/reports/{run_id}/bundle.zip")
                return {"bytes": len(data), **check_zip(data, ("report.json",))}

            runner.op(f"report.json download ({name})", rjson)
            runner.op(f"report.html download ({name})", rhtml)
            runner.op(f"bundle.zip download ({name})", rzip)

        def audit_log() -> dict:
            res = client.json("GET", "/api/audit-log")
            return {"n_entries": len(res.get("entries", [])), "verified": res.get("verified")}

        runner.op("GET /api/audit-log", audit_log)
        time.sleep(args.settle)
        readings["final_before_reset_mb"] = mb(mon.rss())

        def reset() -> dict:
            return {"response": client.json("POST", "/api/reset")}

        runner.op("POST /api/reset", reset)
        time.sleep(args.settle)
        readings["after_reset_mb"] = mb(mon.rss())
        t_end = time.monotonic()

        # ---- summary ---------------------------------------------------------------------------------
        sampled_peak, t_peak, peak_private = mon.peak()
        hwm, hwm_source = mon.os_high_water_mark()
        candidates = [v for v in (sampled_peak, hwm) if v is not None]
        peak = max(candidates) if candidates else None
        peak_op = next((o["name"] for o in runner.ops
                        if t_peak is not None and o["t_start_s"] <= t_peak - t_launch <= o["t_end_s"]), None)
        total_cpu = mon.cpu_seconds()
        failed = [o for o in runner.ops if not o["ok"]]
        within = peak is not None and peak / MB <= args.limit_mb
        result = {
            "schema": "cvia.resource-measurement/v1",
            "measured_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "complete": not failed,
            "n_operations": len(runner.ops),
            "n_failed_operations": len(failed),
            "failed_operations": [{"name": o["name"], "error": o.get("error")} for o in failed],
            "budget": {"limit_mb": args.limit_mb, "render_free_ram_mb": 512,
                       "peak_rss_mb": mb(peak), "within_limit": within},
            "memory_mb": {
                "peak_rss": mb(peak),
                "peak_rss_sampled_tree": mb(sampled_peak),
                "peak_rss_os_high_water_mark": mb(hwm),
                "peak_private_bytes_sampled_tree": mb(peak_private),
                "peak_during_operation": peak_op,
                **readings,
            },
            "cpu_s": {"startup": round(startup_cpu, 3), "total_server": round(total_cpu, 3)},
            "wall_s": {"startup": round(t_healthy - t_launch, 3), "total": round(t_end - t_launch, 3)},
            "render_free_projection": {
                "cpu_share": args.render_cpu,
                "cold_start_s": round(startup_cpu / args.render_cpu, 1),
                "total_s": round(total_cpu / args.render_cpu, 1),
                "note": "PROJECTION, not a measurement: server CPU seconds / CPU share. Assumes CPU-bound work, a "
                        "core as fast as the measuring machine's and a strict quota; ignores I/O, memory pressure "
                        "and Render's spin-up time.",
            },
            "operations": runner.ops,
            "server": {"command": cmd[1:], "interpreter": args.python, "app": args.app,
                       "env": {k: env[k] for k in IMAGE_ENV}, "version": (context.get("health") or {}).get("version"),
                       "limits": context.get("limits")},
            "method": {
                "rss": "resident set size summed over the server process tree (Linux: RSS; Windows: working set)",
                "sampling_interval_s": args.sample_interval,
                "n_samples": len(mon.samples),
                "high_water_mark_source": hwm_source,
                "peak_rss_definition": "max(sampled tree RSS, OS per-process high-water mark summed over the tree)",
                "cpu": "psutil cpu_times user+system delta of the server process tree per operation",
                "wall": "client-side wall time including job polling (poll interval "
                        f"{args.poll_interval}s), so job wall times are rounded up to the next poll",
                "mb": "1 MB = 1,048,576 bytes",
            },
            "environment": {
                "platform": platform.platform(), "machine": platform.machine(),
                "python": platform.python_version(), "cpu_count_logical": psutil.cpu_count(),
                "total_ram_mb": mb(psutil.virtual_memory().total), "psutil": psutil.__version__,
                "host_cpu_busy_percent_mean": (round(sum(mon.host_cpu) / len(mon.host_cpu), 1)
                                               if mon.host_cpu else None),
                "note": "Wall times depend on host load (see host_cpu_busy_percent_mean); CPU seconds are the more "
                        "stable figure. Linux (the Docker image's platform) is authoritative for memory.",
            },
            "timeline_rss_mb_1s": mon.timeline(1.0),
        }
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")

        print_table(runner.ops)
        print()
        print(f"peak RSS            : {mb(peak)} MB  (sampled tree {mb(sampled_peak)}, OS HWM {mb(hwm)} "
              f"[{hwm_source}]) during: {peak_op}")
        print(f"idle after start-up : {readings.get('idle_after_startup_mb')} MB")
        print(f"after warm-up       : {readings.get('after_warmup_mb')} MB   (after the clean scenario)")
        print(f"after reset         : {readings.get('after_reset_mb')} MB")
        print(f"server CPU total    : {total_cpu:.1f} s   -> Render free projection {total_cpu / args.render_cpu:.0f} s "
              f"(PROJECTION at {args.render_cpu} CPU)")
        print(f"cold start          : {t_healthy - t_launch:.1f} s wall, {startup_cpu:.2f} s CPU -> projected "
              f"{startup_cpu / args.render_cpu:.0f} s on Render free")
        print(f"limit               : {args.limit_mb:.0f} MB -> {'WITHIN' if within else 'EXCEEDED'}")
        if failed:
            print(f"INCOMPLETE          : {len(failed)} operation(s) failed: " + "; ".join(o["name"] for o in failed))
        print(f"written             : {args.out}")
        if not within:
            exit_code = 1
        elif failed:
            exit_code = 3
        else:
            exit_code = 0
        return exit_code
    except KeyboardInterrupt:
        print("interrupted; no JSON written", file=sys.stderr)
        return 2
    finally:
        mon.stop()
        stop_process(proc)
        log_fh.close()
        if args.keep_data or exit_code != 0:
            print(f"server log / data kept: {tmp}")
        else:
            import shutil
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
