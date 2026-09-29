"""Model registry, uploads, comparisons and the reference battery."""

from __future__ import annotations

import logging
from typing import Literal

from fastapi import APIRouter, Request, Response
from pydantic import BaseModel, ConfigDict
from starlette.concurrency import run_in_threadpool

from cvia.api.common import (
    busy_guard,
    check_id,
    ctx_of,
    form_file,
    form_text,
    json_response,
    model_response,
    models_response,
    read_form,
    read_upload_bytes,
    submit_job,
)
from cvia.api.errors import ApiError, not_found
from cvia.core.findings import new_id

router = APIRouter(prefix="/api", tags=["models"])
log = logging.getLogger("cvia.api.models")

COMPARE_STEPS = [("load", "Load models & battery"), ("compare", "Integrity checks")]


class CompareBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    reference_id: str
    candidate_id: str
    access_level: Literal["white_box", "black_box", "artifact"] = "white_box"
    trigger_audit_id: str | None = None


@router.get("/models")
def list_models(request: Request) -> Response:
    return models_response(ctx_of(request).registry.list())


@router.post("/models")
async def upload_model(request: Request) -> Response:
    from cvia.models.registry import ModelUploadError

    ctx = ctx_of(request)
    if not ctx.settings.allow_model_upload:
        raise ApiError(403, "upload_disabled", "model upload is disabled in this deployment")
    form = await read_form(request)
    try:
        upload = form_file(form)
        filename = upload.filename or "model"
        name = form_text(form, "name", None, max_len=120)
        access = form_text(form, "access_level", "black_box", max_len=20)
        data = await read_upload_bytes(upload, ctx.settings.limits.max_model_bytes, "model file")
    finally:
        await form.close()
    try:
        info = await run_in_threadpool(ctx.registry.register_upload, filename, data, name, access)
    except ModelUploadError as e:
        status = e.http_status
        if e.code == "format_not_allowed" and ctx.is_public:
            status = 403  # disabled in public mode (pickle-based formats can execute code when loaded)
        raise ApiError(status, e.code, e.message) from None
    log.info("model upload registered: %s (%s, %d bytes, sha256 %s)", info.model_id, info.format, info.size_bytes,
             info.sha256[:16])
    ctx.audit("model.registered", info.model_id, {
        "sha256": info.sha256, "format": info.format, "size_bytes": info.size_bytes, "access_level": info.access_level,
        "approved": info.approved})
    return model_response(info, 201)


def _compare_job(ctx, body: CompareBody, trigger_audit, comparison_id: str):
    def fn(handle):
        from cvia.pipeline import compare_for_api

        handle.step("load")
        ctx.registry.adapter(body.reference_id)
        ctx.registry.adapter(body.candidate_id)
        handle.done("load", f"{body.reference_id} vs {body.candidate_id} at {body.access_level}")
        handle.step("compare")
        res = compare_for_api(ctx, body.reference_id, body.candidate_id, body.access_level, comparison_id,
                              trigger_audit, progress=lambda _n, f: handle.progress(0.05 + 0.95 * f))
        ctx.store.put("comparisons", comparison_id, res)
        tp = res.trigger_probe
        ctx.audit("model.comparison.completed", comparison_id, {
            "reference_model": res.reference.model_id, "reference_sha256": res.reference.sha256,
            "candidate_model": res.candidate.model_id, "candidate_sha256": res.candidate.sha256,
            "access_level": res.access_level, "trigger_source_audit": tp.source_audit_id if tp else None,
            "trigger_id": tp.trigger_id if tp else None, "verdict": res.verdict,
            "result_digest": res.result_digest})
        handle.done("compare", f"verdict: {res.verdict}")
        return {"comparison_id": comparison_id}

    return fn


@router.post("/models/compare", status_code=202)
def compare(body: CompareBody, request: Request) -> Response:
    ctx = ctx_of(request)
    for mid in (body.reference_id, body.candidate_id):
        if not ctx.registry.has(mid):
            raise not_found(f"unknown model id {mid[:64]!r}")
    trigger_audit = None
    if body.trigger_audit_id:
        trigger_audit = ctx.store.get("audits", check_id(body.trigger_audit_id, "audit"))
        if trigger_audit is None:
            raise not_found("unknown trigger_audit_id (the audit must still be held by the workbench)")
    busy_guard(ctx)
    cid = new_id("cmp")
    return submit_job(ctx, "compare", _compare_job(ctx, body, trigger_audit, cid), COMPARE_STEPS)


@router.get("/comparisons/{comparison_id}")
def get_comparison(comparison_id: str, request: Request) -> Response:
    res = ctx_of(request).store.get("comparisons", check_id(comparison_id, "comparison"))
    if res is None:
        raise not_found("unknown comparison id")
    return model_response(res)


def _battery(ctx):
    try:
        return ctx.battery()
    except ValueError as e:
        raise ApiError(500, "battery_integrity", f"the model battery failed verification: {e}") from None


@router.get("/battery")
def battery(request: Request) -> Response:
    return json_response(_battery(ctx_of(request)).manifest_view())


@router.get("/battery/{filename}")
def battery_image(filename: str, request: Request) -> Response:
    ctx = ctx_of(request)
    if not filename.endswith(".png"):
        raise not_found("unknown battery input")
    input_id = check_id(filename[:-4], "battery input")
    _battery(ctx)
    data = ctx.battery_png(input_id)
    if data is None:
        raise not_found("unknown battery input")
    return Response(content=data, media_type="image/png", headers={"Cache-Control": "public, max-age=3600"})
