"""Dataset audits: results, audited images, uploaded collections."""

from __future__ import annotations

import logging
import shutil

from fastapi import APIRouter, Request, Response
from starlette.concurrency import run_in_threadpool

from cvia.api.common import (
    busy_guard,
    check_id,
    ctx_of,
    form_file,
    form_text,
    is_zip_file,
    model_response,
    read_form,
    save_upload,
    submit_job,
)
from cvia.api.errors import ApiError, not_found
from cvia.core.canonical import digest_json
from cvia.core.findings import new_id

router = APIRouter(prefix="/api", tags=["dataset"])
log = logging.getLogger("cvia.api.audits")

AUDIT_STEPS = [("ingest", "Extract & load collection"), ("audit", "Dataset integrity audit")]


@router.get("/audits/{audit_id}")
def get_audit(audit_id: str, request: Request) -> Response:
    res = ctx_of(request).store.get("audits", check_id(audit_id, "audit"))
    if res is None:
        raise not_found("unknown audit id (the workbench keeps the 6 most recent audits in memory)")
    return model_response(res)


@router.get("/audits/{audit_id}/images/{image_key}")
def get_audit_image(audit_id: str, image_key: str, request: Request) -> Response:
    got = ctx_of(request).audit_image(check_id(audit_id, "audit"), image_key)
    if got is None:
        raise not_found("unknown audit or image")
    data, ctype = got
    return Response(content=data, media_type=ctype, headers={"Cache-Control": "private, max-age=3600"})


def _audit_job(ctx, audit_id: str, zip_path, name: str | None, archive_sha: str):
    def fn(handle):
        from cvia.datasets.upload import DatasetUploadError, ingest_zip
        from cvia.detectors.audit import run_dataset_audit

        dest = ctx.data_dir / "uploads" / "audits" / audit_id
        handle.step("ingest")
        try:
            ds = ingest_zip(zip_path, dest, ctx.settings.limits, name=name)
        except DatasetUploadError as e:
            handle.fail(f"upload rejected ({e.code}): {e}")
        finally:
            zip_path.unlink(missing_ok=True)
        handle.done("ingest", f"{len(ds.images)} images from {len(ds.contributors)} contributor(s); "
                              f"{len(ds.issues)} validation issue(s)")
        handle.progress(0.1)
        handle.step("audit")
        try:
            out = run_dataset_audit(ds, ctx.reference_set(), audit_id, store=ctx.artifacts,
                                    progress=lambda _s, f: handle.progress(0.1 + 0.9 * f))
        except BaseException:
            shutil.rmtree(dest, ignore_errors=True)
            raise
        res = out.result
        ctx.store.put("audits", audit_id, res, extra={"image_paths": out.image_paths, "cleanup_dir": dest})
        ctx.audit("dataset.audit.completed", audit_id, {
            "source": "upload", "archive_sha256": archive_sha, "dataset_manifest_sha256": res.dataset.manifest_sha256,
            "reference_manifest_sha256": res.reference.manifest_sha256 if res.reference else None,
            "parameters_digest": digest_json(res.parameters), "result_digest": res.result_digest,
            "n_images": res.dataset.n_images, "n_findings": len(res.findings),
            "contributor_risk": {c.contributor: round(c.risk_score, 1) for c in res.contributors}})
        handle.done("audit", f"{res.dataset.n_images} images, {len(res.findings)} findings")
        return {"audit_id": audit_id}

    return fn


@router.post("/audits", status_code=202)
async def upload_audit(request: Request) -> Response:
    ctx = ctx_of(request)
    busy_guard(ctx)
    form = await read_form(request)
    try:
        upload = form_file(form)
        name = form_text(form, "name", None, max_len=64)
        tmp = ctx.temp_path(".zip")
        path, size, sha = await save_upload(upload, tmp, ctx.settings.limits.max_upload_bytes, "archive")
    finally:
        await form.close()
    if not await run_in_threadpool(is_zip_file, path):
        path.unlink(missing_ok=True)
        raise ApiError(422, "not_a_zip", "the upload is not a ZIP archive; upload a .zip of a COCO or YOLO collection")
    audit_id = new_id("audit")
    log.info("audit upload accepted: %d bytes, sha256 %s, audit %s", size, sha[:16], audit_id)
    try:
        return submit_job(ctx, "audit", _audit_job(ctx, audit_id, path, name, sha), AUDIT_STEPS)
    except ApiError:
        path.unlink(missing_ok=True)
        raise
