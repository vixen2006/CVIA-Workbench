"""Inference provenance: the current signed log, signed inference, verification, tamper demos, export."""

from __future__ import annotations

import hashlib
import logging
from typing import Any, Literal

from fastapi import APIRouter, Request, Response
from pydantic import BaseModel, ConfigDict
from starlette.concurrency import run_in_threadpool

from cvia.api.common import (
    ctx_of,
    download_headers,
    form_file,
    form_text,
    is_json,
    is_multipart,
    json_response,
    model_response,
    read_form,
    read_json_body,
    read_upload_bytes,
)
from cvia.api.errors import ApiError, not_found
from cvia.core.findings import new_id

router = APIRouter(prefix="/api/provenance", tags=["provenance"])
log = logging.getLogger("cvia.api.provenance")


class InferBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    model_id: str
    battery_id: str


class VerifyBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    records: list[Any] | None = None


class TamperBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: Literal["alter_output", "swap_model", "alter_config", "replay", "break_chain"]
    target_sequence: int | None = None


def _current(ctx):
    st = ctx.current_provenance()
    if st is None:
        raise not_found("no inference log yet - run a scenario or sign an inference first")
    return st


@router.get("")
def get_log(request: Request) -> Response:
    from cvia.provenance.records import to_record_view

    ctx = ctx_of(request)
    st = _current(ctx)
    envs = st.service.envelopes()
    views = []
    for env in envs:
        try:
            views.append(to_record_view(env).model_dump(mode="json"))
        except (KeyError, TypeError, ValueError):  # own log: never expected; shown as raw envelope instead
            views.append({"envelope": env})
    return json_response({
        "log_id": st.log_id,
        "run_id": st.run_id,
        "n_records": len(envs),
        "head_hash": st.service.log.head_hash(),
        "key_id": ctx.signing_key.key_id,
        "public_key_pem": ctx.public_key_pem,
        "records": views,
        "approved_models": ctx.registry.approved_digests(),
    })


def _adapter_and_cfg(ctx, model_id: str):
    from cvia.models.adapters import NotAssessed, config_for
    from cvia.models.registry import UnknownModelError

    try:
        info = ctx.registry.get(model_id)
    except UnknownModelError:
        raise not_found(f"unknown model id {model_id[:64]!r}") from None
    if info.format != "onnx" and not info.trusted_for_execution:
        from cvia.models.torch_adapter import torch_refusal_reason

        reason = torch_refusal_reason(ctx.settings, info.sha256, ctx.registry.trusted_digests()) or \
            "this model is not trusted for execution"
        raise ApiError(403 if ctx.is_public else 422, "execution_refused", reason)
    try:
        adapter = ctx.registry.adapter(model_id)
        cfg = config_for(adapter, None)
    except NotAssessed as e:
        raise ApiError(422, "not_executable", e.reason if hasattr(e, "reason") else str(e)) from None
    return info, adapter, cfg


def _sign(ctx, model_id: str, image, source: str, input_bytes: bytes | None) -> dict:
    from cvia.models.adapters import ModelExecutionError, NotAssessed
    from cvia.provenance.records import to_record_view

    info, adapter, cfg = _adapter_and_cfg(ctx, model_id)
    st = ctx.ensure_provenance()
    cap = ctx.settings.limits.max_records_per_verify
    with st.lock:
        if len(st.service.log) >= cap:
            raise ApiError(409, "log_full", f"the current inference log holds {cap} records, the most one "
                                            "verification accepts in this deployment; run a scenario to start a new "
                                            "log, or reset")
        try:
            env, _dets = st.service.record_inference(adapter, info, image, source, cfg, input_bytes=input_bytes)
        except NotAssessed as e:
            raise ApiError(422, "not_executable", getattr(e, "reason", str(e))) from None
        except (ModelExecutionError, ValueError) as e:
            raise ApiError(422, "inference_failed", str(e)[:500]) from None
    p = env["payload"]
    ctx.audit("provenance.inference.signed", p["log_id"], {
        "sequence": p["sequence"], "record_hash": env["record_hash"], "model_id": info.model_id,
        "model_sha256": info.sha256, "input_sha256": p["input"]["sha256"], "input_source": source})
    return to_record_view(env).model_dump(mode="json")


@router.post("/infer")
async def infer(request: Request) -> Response:
    from cvia.core.imageio import ImageLoadError, load_rgb

    ctx = ctx_of(request)
    if is_multipart(request):
        form = await read_form(request, max_fields=4)
        try:
            upload = form_file(form)
            model_id = form_text(form, "model_id", None, max_len=64)
            data = await read_upload_bytes(upload, ctx.settings.limits.max_upload_bytes, "image")
        finally:
            await form.close()
        if not model_id:
            raise ApiError(422, "validation_error", "field 'model_id' is required")
        lim = ctx.settings.limits
        try:
            image = await run_in_threadpool(load_rgb, data, max_pixels=lim.max_image_pixels, max_side=lim.max_image_side)
        except ImageLoadError as e:
            raise ApiError(422, "invalid_image", f"the uploaded file is not a supported image: {e}") from None
        sha = hashlib.sha256(data).hexdigest()
        ctx.store_input(sha, data)  # lets the verifier re-hash the input later
        view = await run_in_threadpool(_sign, ctx, model_id, image, f"upload:{sha}", data)
        return json_response(view, 201)
    body = await read_json_body(request, InferBody)
    try:
        item = ctx.battery().by_id().get(body.battery_id)
    except ValueError as e:
        raise ApiError(500, "battery_integrity", f"the model battery failed verification: {e}") from None
    if item is None:
        raise not_found(f"unknown battery input {body.battery_id[:64]!r}")
    view = await run_in_threadpool(_sign, ctx, body.model_id, item.image, f"battery:{item.id}", None)
    return json_response(view, 201)


def _verify(ctx, envelopes: list, checkpoint: dict | None, subject: str):
    from cvia.pipeline import verification_digest
    from cvia.provenance.verify import make_reexecutor, verify_records

    approved = ctx.registry.approved_digests()
    res = verify_records(envelopes, ctx.public_key_pem, approved, checkpoint, input_resolver=ctx.input_resolver,
                         reexecutor=make_reexecutor(ctx.adapter_for_model, ctx.input_resolver))
    vid = new_id("ver")
    ctx.store.put("verifications", vid, res)
    ctx.audit("provenance.chain.verified", subject, {
        "verification_id": vid, "n_records": res.n_records, "n_valid": res.n_valid, "valid": res.valid,
        "head_hash": res.head_hash, "key_id": res.key_id, "with_checkpoint": checkpoint is not None,
        "result_digest": verification_digest(res)})
    return res


@router.post("/verify")
async def verify(request: Request) -> Response:
    from cvia.provenance.records import parse_jsonl

    ctx = ctx_of(request)
    lim = ctx.settings.limits
    if is_multipart(request):
        form = await read_form(request)
        try:
            data = await read_upload_bytes(form_file(form), lim.max_upload_bytes, "records file")
        finally:
            await form.close()
        try:
            envelopes = await run_in_threadpool(parse_jsonl, data, lim.max_records_per_verify)
        except ValueError as e:  # not UTF-8, or more than the per-verification record limit
            too_many = str(e).startswith("too many records")
            raise ApiError(413 if too_many else 422, "too_many_records" if too_many else "invalid_records",
                           str(e)[:500]) from None
        subject = f"upload:{hashlib.sha256(data).hexdigest()}"
        res = await run_in_threadpool(_verify, ctx, envelopes, None, subject)
        return model_response(res)
    if not is_json(request) and (await request.body()):
        raise ApiError(415, "unsupported_media_type", "send JSON {\"records\": [...] | null} or a multipart file")
    body = await read_json_body(request, VerifyBody)
    if body.records is None:
        st = _current(ctx)
        with st.lock:
            envelopes = st.service.envelopes()
            checkpoint = st.service.checkpoint() if envelopes else None
        res = await run_in_threadpool(_verify, ctx, envelopes, checkpoint, st.log_id)
        return model_response(res)
    if len(body.records) > lim.max_records_per_verify:
        raise ApiError(413, "too_many_records",
                       f"{len(body.records)} records exceed the limit of {lim.max_records_per_verify}")
    res = await run_in_threadpool(_verify, ctx, body.records, None, "request-body")
    return model_response(res)


def _tamper(ctx, st, kind: str, target: int | None):
    from cvia.pipeline import choose_tamper_target
    from cvia.provenance.tamper import run_tamper_demo
    from cvia.provenance.verify import verify_records

    with st.lock:
        envelopes = st.service.envelopes()
        checkpoint = st.service.checkpoint() if envelopes else None
    if not envelopes:
        raise ApiError(422, "empty_log", "the current log has no records to tamper with")
    approved = ctx.registry.approved_digests()
    if target is None:
        base = verify_records(envelopes, ctx.public_key_pem, approved, checkpoint)
        target = choose_tamper_target(envelopes, base, approved)
    subst = None
    for m in ctx.registry.list():  # a real unapproved artifact's digest, when one is registered
        if not m.approved and m.sha256 not in approved:
            subst = m.sha256
            break
    try:
        res = run_tamper_demo(envelopes, kind, ctx.public_key_pem, approved, target_sequence=target,
                              substitute_model_sha256=subst, checkpoint=checkpoint, store=ctx.artifacts,
                              namespace=f"tamper-{st.log_id}"[:120])
    except ValueError as e:
        raise ApiError(422, "tamper_not_applicable", str(e)[:500]) from None
    ctx.audit("provenance.tamper.tested", st.log_id, {
        "kind": kind, "target_sequence": res.target_sequence, "expected": res.expected_failure,
        "detected": res.detected, "operates_on": "a copy of the log"})
    return res


@router.post("/tamper")
async def tamper(body: TamperBody, request: Request) -> Response:
    ctx = ctx_of(request)
    st = _current(ctx)
    res = await run_in_threadpool(_tamper, ctx, st, body.kind, body.target_sequence)
    return model_response(res)


@router.get("/export")
def export(request: Request) -> Response:
    from cvia.provenance.export import export_bundle

    ctx = ctx_of(request)
    st = _current(ctx)
    with st.lock:
        envelopes = st.service.envelopes()
        checkpoint = st.service.checkpoint() if envelopes else None
    data = export_bundle(envelopes, ctx.public_key_pem, ctx.registry.approved_digests(), checkpoint)
    return Response(content=data, media_type="application/zip",
                    headers=download_headers(f"cvia-provenance-{st.log_id}.zip"))


@router.get("/public_key.pem")
def public_key(request: Request) -> Response:
    ctx = ctx_of(request)
    return Response(content=ctx.public_key_pem.encode("ascii"), media_type="application/x-pem-file",
                    headers=download_headers(f"cvia-public-key-{ctx.signing_key.key_id}.pem"))
