"""Distribution-shift assessment: image sets, assessments of bundled or uploaded batches, set images."""

from __future__ import annotations

import logging
import shutil

from fastapi import APIRouter, Request, Response
from pydantic import BaseModel, ConfigDict
from starlette.concurrency import run_in_threadpool

from cvia.api.common import (
    busy_guard,
    check_id,
    ctx_of,
    form_file,
    is_multipart,
    is_zip_file,
    json_response,
    model_response,
    read_form,
    read_json_body,
    save_upload,
    submit_job,
)
from cvia.api.errors import ApiError, not_found
from cvia.context import ImageSet
from cvia.core.findings import new_id

router = APIRouter(prefix="/api/shift", tags=["shift"])
log = logging.getLogger("cvia.api.shift")

SHIFT_STEPS = [("load", "Load batch & reference"), ("assess", "Distribution-shift assessment")]


class AssessBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    batch: str


@router.get("/sets")
def sets(request: Request) -> Response:
    ctx = ctx_of(request)
    ref = ctx.reference()
    batches = []
    for name in ctx.bundled_batch_names():
        bs = ctx.bundled_batch(name)
        if bs is not None:
            batches.append({"name": bs.set_id, "title": bs.title, "n_images": bs.summary.n_images,
                            "manifest_sha256": bs.summary.manifest_sha256, "preview": bs.preview(), "source": "bundled"})
    for _k, entry in ctx.store.items("shift_sets"):
        bs = entry.value
        batches.append({"name": bs.set_id, "title": bs.title, "n_images": bs.summary.n_images,
                        "manifest_sha256": bs.summary.manifest_sha256, "preview": bs.preview(), "source": "uploaded"})
    return json_response({"reference": ref.summary.model_dump(mode="json"), "batches": batches})


def _shift_job(ctx, batch: ImageSet, cleanup_zip=None, upload=None):
    def fn(handle):
        from cvia.shift import assess_shift

        nonlocal batch
        handle.step("load")
        if upload is not None:  # (zip_path, set_id, archive_sha)
            from cvia.datasets.upload import DatasetUploadError, ingest_image_zip

            zip_path, set_id, archive_sha = upload
            dest = ctx.data_dir / "uploads" / "shift" / set_id
            try:
                items, meta = ingest_image_zip(zip_path, dest, ctx.settings.limits)
            except DatasetUploadError as e:
                handle.fail(f"upload rejected ({e.code}): {e}")
            finally:
                zip_path.unlink(missing_ok=True)
            title = str(meta.get("title") or meta.get("name") or "uploaded batch")[:120]
            batch = ImageSet.build(set_id, items, meta, title=title, summary_name=set_id, source="uploaded",
                                   description=f"uploaded batch '{title}' (archive sha256 {archive_sha[:16]}...)")
            ctx.store.put("shift_sets", set_id, batch, extra={"cleanup_dir": dest})
        ref = ctx.reference()
        handle.done("load", f"batch {batch.set_id}: {batch.summary.n_images} images; reference "
                            f"{ref.summary.n_images} images")
        handle.progress(0.1)
        handle.step("assess")
        sid = new_id("shift")
        res = assess_shift(ref.items, batch.items, ref.summary, batch.summary, sid, store=ctx.artifacts,
                           batch_description=batch.description or batch.title)
        ctx.store.put("shifts", sid, res)
        ctx.audit("shift.assessed", sid, {
            "batch": batch.set_id, "batch_source": batch.source, "batch_manifest_sha256": batch.summary.manifest_sha256,
            "reference_manifest_sha256": ref.summary.manifest_sha256, "verdict": res.verdict,
            "score": res.score.value, "threshold": res.score.threshold, "p_value": res.score.p_value,
            "result_digest": res.result_digest})
        handle.done("assess", f"{res.verdict} (MMD² {res.score.value:.4f} vs threshold {res.score.threshold:.4f})")
        return {"shift_id": sid}

    return fn


@router.post("/assess", status_code=202)
async def assess(request: Request) -> Response:
    ctx = ctx_of(request)
    busy_guard(ctx)
    if is_multipart(request):
        form = await read_form(request)
        try:
            tmp = ctx.temp_path(".zip")
            path, size, sha = await save_upload(form_file(form), tmp, ctx.settings.limits.max_upload_bytes, "archive")
        finally:
            await form.close()
        if not await run_in_threadpool(is_zip_file, path):
            path.unlink(missing_ok=True)
            raise ApiError(422, "not_a_zip", "the upload is not a ZIP archive of images")
        set_id = new_id("upload")
        log.info("shift batch upload accepted: %d bytes, sha256 %s, set %s", size, sha[:16], set_id)
        try:
            return submit_job(ctx, "shift", _shift_job(ctx, None, upload=(path, set_id, sha)), SHIFT_STEPS)
        except ApiError:
            path.unlink(missing_ok=True)
            shutil.rmtree(ctx.data_dir / "uploads" / "shift" / set_id, ignore_errors=True)
            raise
    body = await read_json_body(request, AssessBody)
    batch = ctx.image_set(body.batch) if body.batch != "reference" else None
    if batch is None:
        raise not_found(f"unknown batch {body.batch[:64]!r}; see /api/shift/sets")
    return submit_job(ctx, "shift", _shift_job(ctx, batch), SHIFT_STEPS)


@router.get("/sets/{set_name}/images/{image_key}")
def set_image(set_name: str, image_key: str, request: Request) -> Response:
    got = ctx_of(request).set_image(check_id(set_name, "image set"), image_key)
    if got is None:
        raise not_found("unknown image set or image")
    data, ctype = got
    return Response(content=data, media_type=ctype, headers={"Cache-Control": "private, max-age=3600"})


@router.get("/{shift_id}")
def get_shift(shift_id: str, request: Request) -> Response:
    res = ctx_of(request).store.get("shifts", check_id(shift_id, "shift"))
    if res is None:
        raise not_found("unknown shift assessment id")
    return model_response(res)
