"""Background job execution with step-level progress (polled by the UI every ~600 ms).

``JobManager.submit(kind, fn, steps)`` queues ``fn(handle) -> dict`` on a small thread pool (one worker in public
mode, two locally) and returns the initial :class:`~cvia.core.schemas.JobStatus`. The job function reports
progress through its :class:`JobHandle`:

* ``handle.step(key)``  - the step starts (status ``running``; its wall-clock timer starts);
* ``handle.done(key, detail)`` - the step finished; ``JobStep.duration_s`` is the measured wall time;
* ``handle.skip(key, detail)`` - the step could not run (status ``skipped``, the reason in ``detail``);
* ``handle.progress(frac)`` - overall progress in [0, 1];
* ``handle.fail(msg)`` - abort the job with an error message (raises :class:`JobFailed`).

An exception escaping ``fn`` marks the running step ``error`` and the job ``error`` with the message. The value
returned by ``fn`` becomes ``JobStatus.result`` (e.g. ``{"run_id": ...}``).

Public mode is *exclusive*: while one job is queued or running, ``submit`` raises :class:`JobBusyError` (the API
answers 409 ``job_busy``) so a 0.1-CPU instance never interleaves two heavy analyses.

Timeouts are cooperative (Python threads cannot be killed): every ``step``/``progress`` call checks the job's
deadline (``limits.job_timeout_s``) and raises :class:`JobTimeout` once it has passed, so a job stops at its next
progress report. The last ``keep`` (50) jobs are retained for polling; older finished jobs are dropped.

:meth:`JobHandle.standalone` gives the same step accounting without a manager (used by the CLI).
"""

from __future__ import annotations

import logging
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from cvia.core.findings import new_id, utc_now_iso
from cvia.core.schemas import JobStatus, JobStep

log = logging.getLogger("cvia.jobs")

StepSpec = Sequence[tuple[str, str]]
JobFn = Callable[["JobHandle"], dict[str, Any] | None]


class JobBusyError(RuntimeError):
    """A heavy job is already queued or running (public mode runs one at a time)."""


class JobFailed(RuntimeError):
    """Raised by :meth:`JobHandle.fail` to abort the job with a message."""


class JobTimeout(RuntimeError):
    """The job exceeded its time budget (checked cooperatively at step / progress reports)."""


class _Job:
    def __init__(self, kind: str, steps: StepSpec, timeout_s: float | None):
        self.job_id = new_id("job")
        self.kind = kind
        self.status = "queued"
        self.progress = 0.0
        self.steps = [JobStep(key=k, label=lbl) for k, lbl in steps]
        self.result: dict[str, Any] | None = None
        self.error: str | None = None
        self.created_at = utc_now_iso()
        self.finished_at: str | None = None
        self.timeout_s = timeout_s
        self.started_monotonic: float | None = None
        self.step_started: dict[str, float] = {}
        self.lock = threading.Lock()

    def snapshot(self) -> JobStatus:
        with self.lock:
            return JobStatus(
                job_id=self.job_id, kind=self.kind, status=self.status, progress=round(self.progress, 4),
                steps=[s.model_copy() for s in self.steps], result=dict(self.result) if self.result else None,
                error=self.error, created_at=self.created_at, finished_at=self.finished_at,
            )

    def _find(self, key: str) -> JobStep:
        for s in self.steps:
            if s.key == key:
                return s
        s = JobStep(key=key, label=key)  # tolerate steps that were not declared up front
        self.steps.append(s)
        return s


class JobHandle:
    """Progress reporting interface handed to a job function."""

    def __init__(self, job: _Job, listener: Callable[[JobStatus], None] | None = None):
        self._job = job
        self._listener = listener

    @classmethod
    def standalone(cls, kind: str, steps: StepSpec, listener: Callable[[JobStatus], None] | None = None,
                   timeout_s: float | None = None) -> JobHandle:
        job = _Job(kind, steps, timeout_s)
        job.status = "running"
        job.started_monotonic = time.monotonic()
        return cls(job, listener)

    @property
    def job_id(self) -> str:
        return self._job.job_id

    def _notify(self) -> None:
        if self._listener is not None:
            try:
                self._listener(self._job.snapshot())
            except Exception:
                log.debug("job listener failed", exc_info=True)

    def _check_deadline(self) -> None:
        j = self._job
        if j.timeout_s and j.started_monotonic is not None and time.monotonic() - j.started_monotonic > j.timeout_s:
            raise JobTimeout(f"job exceeded its time budget of {j.timeout_s:.0f} s")

    def step(self, key: str) -> None:
        self._check_deadline()
        with self._job.lock:
            s = self._job._find(key)
            s.status = "running"
            s.detail = ""
            self._job.step_started[key] = time.perf_counter()
        self._notify()

    def done(self, key: str, detail: str = "") -> float:
        """Mark ``key`` done; returns its measured duration in seconds."""
        with self._job.lock:
            s = self._job._find(key)
            t0 = self._job.step_started.pop(key, None)
            dur = time.perf_counter() - t0 if t0 is not None else 0.0
            s.status = "done"
            s.duration_s = round(dur, 3)
            s.detail = detail[:2000]
        self._notify()
        return dur

    def skip(self, key: str, detail: str = "") -> None:
        with self._job.lock:
            s = self._job._find(key)
            t0 = self._job.step_started.pop(key, None)
            s.status = "skipped"
            s.duration_s = round(time.perf_counter() - t0, 3) if t0 is not None else None
            s.detail = detail[:2000]
        self._notify()

    def progress(self, frac: float) -> None:
        self._check_deadline()
        with self._job.lock:
            f = min(max(float(frac), 0.0), 1.0)
            self._job.progress = max(self._job.progress, f)  # monotone for the UI
        self._notify()

    def fail(self, msg: str) -> None:
        raise JobFailed(msg)

    # --- used by the manager / CLI
    def _error_running_steps(self, msg: str) -> None:
        with self._job.lock:
            for s in self._job.steps:
                if s.status == "running":
                    t0 = self._job.step_started.pop(s.key, None)
                    s.status = "error"
                    s.duration_s = round(time.perf_counter() - t0, 3) if t0 is not None else None
                    s.detail = msg[:2000]

    def durations(self) -> dict[str, float | None]:
        with self._job.lock:
            return {s.key: s.duration_s for s in self._job.steps}

    def snapshot(self) -> JobStatus:
        return self._job.snapshot()


def _error_message(e: BaseException) -> str:
    if isinstance(e, (JobFailed, JobTimeout)):
        return str(e)
    msg = str(e).strip()
    return f"{type(e).__name__}: {msg}"[:1000] if msg else type(e).__name__


class JobManager:
    def __init__(self, workers: int = 2, *, keep: int = 50, exclusive: bool = False,
                 timeout_s: float | None = None):
        self.workers = max(1, int(workers))
        self.keep = max(1, int(keep))
        self.exclusive = exclusive
        self.timeout_s = timeout_s
        self._executor = ThreadPoolExecutor(max_workers=self.workers, thread_name_prefix="cvia-job")
        self._jobs: OrderedDict[str, _Job] = OrderedDict()
        self._lock = threading.Lock()

    def _active(self) -> list[_Job]:
        return [j for j in self._jobs.values() if j.status in ("queued", "running")]

    def busy(self) -> bool:
        """True when a new job would be refused (exclusive mode with an active job)."""
        with self._lock:
            return self.exclusive and bool(self._active())

    def active_count(self) -> int:
        with self._lock:
            return len(self._active())

    def submit(self, kind: str, fn: JobFn, steps: StepSpec) -> JobStatus:
        with self._lock:
            active = self._active()
            if self.exclusive and active:
                raise JobBusyError(
                    f"a {active[0].kind} job ({active[0].job_id}) is already running; this deployment runs one "
                    "analysis at a time - retry when it has finished")
            job = _Job(kind, steps, self.timeout_s)
            self._jobs[job.job_id] = job
            self._prune()
        self._executor.submit(self._run, job, fn)
        log.info("job %s (%s) queued", job.job_id, kind)
        return job.snapshot()

    def _prune(self) -> None:
        # keep the newest `keep` jobs; never drop an active job
        while len(self._jobs) > self.keep:
            for jid, j in self._jobs.items():
                if j.status not in ("queued", "running"):
                    del self._jobs[jid]
                    break
            else:
                break

    def _run(self, job: _Job, fn: JobFn) -> None:
        handle = JobHandle(job)
        with job.lock:
            job.status = "running"
            job.started_monotonic = time.monotonic()
        t0 = time.perf_counter()
        try:
            result = fn(handle)
        except BaseException as e:
            msg = _error_message(e)
            if isinstance(e, (JobFailed, JobTimeout)):
                log.warning("job %s (%s) failed: %s", job.job_id, job.kind, msg)
            else:
                log.exception("job %s (%s) failed", job.job_id, job.kind)
            handle._error_running_steps(msg)
            with job.lock:
                job.status = "error"
                job.error = msg
                job.finished_at = utc_now_iso()
            return
        with job.lock:
            job.status = "done"
            job.progress = 1.0
            job.result = dict(result) if result else {}
            job.finished_at = utc_now_iso()
        log.info("job %s (%s) done in %.2f s", job.job_id, job.kind, time.perf_counter() - t0)

    def get(self, job_id: str) -> JobStatus | None:
        with self._lock:
            job = self._jobs.get(job_id)
        return job.snapshot() if job is not None else None

    def list(self) -> list[JobStatus]:
        with self._lock:
            jobs = list(self._jobs.values())
        return [j.snapshot() for j in reversed(jobs)]

    def wait(self, job_id: str, timeout: float | None = None, poll: float = 0.05) -> JobStatus | None:
        """Block until the job finishes (tests / CLI). Returns the final status (or the last one on timeout)."""
        deadline = None if timeout is None else time.monotonic() + timeout
        while True:
            st = self.get(job_id)
            if st is None or st.status in ("done", "error"):
                return st
            if deadline is not None and time.monotonic() > deadline:
                return st
            time.sleep(poll)

    def clear_finished(self) -> None:
        with self._lock:
            for jid in [j for j, job in self._jobs.items() if job.status not in ("queued", "running")]:
                del self._jobs[jid]

    def shutdown(self, wait: bool = False) -> None:
        self._executor.shutdown(wait=wait, cancel_futures=True)
