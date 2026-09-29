"""FastAPI application factory for the CVIA Workbench (docs/dev/API_CONTRACT.md).

``create_app(ctx=None)`` wires the routers (``/api/...``), the static UI (``/``), the JSON error envelope, the
request-size middleware and the security headers. ``app = create_app()`` is the module-level ASGI app for
``uvicorn cvia.api.app:app`` (it uses the process-wide :func:`cvia.context.get_context`).

Start-up (lifespan): the bundled-asset manifest (``assets/MANIFEST.json``) is verified in a background thread and
reported by ``/api/health`` when ready; the model battery, reference set and shift batches are then pre-loaded so
the first run does not pay for them. CORS is off unless ``CVIA_CORS_ORIGINS`` lists allowed origins. The OpenAPI
schema is at ``/api/openapi.json``; the interactive docs pages are disabled because they load scripts from a CDN
(no external resources at runtime).
"""

from __future__ import annotations

import logging
import os
import threading
from contextlib import asynccontextmanager

from fastapi import FastAPI

from cvia import __version__
from cvia.api.errors import install_error_handlers
from cvia.api.middleware import BodyLimitMiddleware, SecurityHeadersMiddleware
from cvia.api.routes import audits, models, provenance, reports, runs, shift, static, system
from cvia.context import AppContext, get_context
from cvia.logging_setup import setup_logging

log = logging.getLogger("cvia.api")


def _startup_checks(ctx: AppContext) -> None:
    ctx.check_assets()
    for what, fn in (("battery", ctx.battery), ("reference set", ctx.reference)):
        try:
            fn()
        except Exception as e:  # noqa: BLE001 - reported; the affected endpoints report their own errors
            log.error("pre-loading the %s failed: %s", what, e)
    for name in ctx.bundled_batch_names():
        try:
            ctx.bundled_batch(name)
        except Exception as e:  # noqa: BLE001
            log.error("pre-loading shift batch %s failed: %s", name, e)
    if _warmup_enabled(ctx):
        _warm_shift_calibration(ctx)
    log.info("start-up checks finished")


def _warmup_enabled(ctx: AppContext) -> bool:
    """``CVIA_WARMUP=1/0``; default on in public mode (a 0.1-CPU instance otherwise pays ~9 CPU-seconds of shift
    calibration inside the first user's scenario run), off locally."""
    v = os.environ.get("CVIA_WARMUP")
    if v is None:
        return ctx.is_public
    return v.strip().lower() in {"1", "true", "yes", "on"}


def _warm_shift_calibration(ctx: AppContext) -> None:
    """Build the cached reference model and the null calibration for the bundled batch size by assessing one
    bundled batch; the result is discarded (no artifacts, no stored result, nothing reported)."""
    import time

    from cvia.shift import assess_shift

    names = ctx.bundled_batch_names()
    if not names:
        return
    t0 = time.perf_counter()
    try:
        ref, bs = ctx.reference(), ctx.bundled_batch(names[0])
        assess_shift(ref.items, bs.items, ref.summary, bs.summary, "shift-warmup", store=None)
        log.info("shift calibration warmed on %s in %.1f s", names[0], time.perf_counter() - t0)
    except Exception as e:  # noqa: BLE001 - an optimisation only
        log.warning("shift calibration warm-up failed: %s", e)


def create_app(ctx: AppContext | None = None, *, startup_checks: bool = True) -> FastAPI:
    owns_ctx = ctx is not None
    ctx = ctx or get_context()
    setup_logging(ctx.settings.log_level)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if startup_checks:
            threading.Thread(target=_startup_checks, args=(ctx,), name="cvia-startup", daemon=True).start()
        log.info("CVIA Workbench %s (%s mode) serving; signing key %s", __version__, ctx.settings.mode,
                 ctx.signing_key.key_id)
        yield
        if owns_ctx:
            ctx.close()

    app = FastAPI(title="CVIA Workbench API", version=__version__, lifespan=lifespan, docs_url=None,
                  redoc_url=None, openapi_url="/api/openapi.json")
    app.state.ctx = ctx
    install_error_handlers(app)
    for r in (system.router, runs.router, audits.router, models.router, provenance.router, shift.router,
              reports.router, static.router):
        app.include_router(r)
    app.add_middleware(BodyLimitMiddleware, limits=ctx.settings.limits)
    origins = [o.strip() for o in os.environ.get("CVIA_CORS_ORIGINS", "").split(",") if o.strip()]
    if origins:
        from fastapi.middleware.cors import CORSMiddleware

        app.add_middleware(CORSMiddleware, allow_origins=origins, allow_methods=["GET", "POST"],
                           allow_headers=["Content-Type"])
    app.add_middleware(SecurityHeadersMiddleware)
    return app


_app: FastAPI | None = None
_app_lock = threading.Lock()


def __getattr__(name: str):
    """``cvia.api.app.app`` - the module-level app (``app = create_app()``), created on first access so that merely
    importing this module (tests, the CLI) does not create the process context, keys or data directories."""
    global _app
    if name == "app":
        with _app_lock:
            if _app is None:
                _app = create_app()
            return _app
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
