"""Helpers shared by the API routers: context access, JSON responses, id validation, upload handling."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

from fastapi import Request, Response
from pydantic import BaseModel, ValidationError
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import FormData, UploadFile
from starlette.formparsers import MultiPartException

from cvia.api.errors import ApiError, BodyTooLarge
from cvia.context import AppContext
from cvia.jobs import JobBusyError
from cvia.store import safe_id

_FILENAME_SAFE = re.compile(r"[^A-Za-z0-9._ -]+")
CHUNK = 1024 * 1024


def ctx_of(request: Request) -> AppContext:
    return request.app.state.ctx


def check_id(value: str, what: str = "resource") -> str:
    """Ids in URL paths must be plain tokens; anything else (``..``, separators, control characters) is a 404."""
    if not safe_id(value):
        raise ApiError(404, "not_found", f"unknown {what} id")
    return value


def json_bytes_response(data: bytes, status: int = 200, headers: dict[str, str] | None = None) -> Response:
    return Response(content=data, status_code=status, media_type="application/json", headers=headers)


def model_response(obj: BaseModel, status: int = 200) -> Response:
    """Serialise a (possibly large) result model once, without FastAPI re-validating it."""
    return json_bytes_response(obj.model_dump_json().encode("utf-8"), status)


def models_response(objs: list[BaseModel]) -> Response:
    return json_bytes_response(b"[" + b",".join(o.model_dump_json().encode("utf-8") for o in objs) + b"]")


def json_response(obj: Any, status: int = 200) -> Response:
    return json_bytes_response(json.dumps(obj, ensure_ascii=False, allow_nan=False).encode("utf-8"), status)


def download_headers(filename: str, *, inline: bool = False) -> dict[str, str]:
    safe = _FILENAME_SAFE.sub("_", filename)[:120] or "download"
    return {"Content-Disposition": f'{"inline" if inline else "attachment"}; filename="{safe}"',
            "Cache-Control": "no-store"}


def busy_guard(ctx: AppContext) -> None:
    """Public mode runs one heavy job at a time: refuse early (before an upload body is read)."""
    if ctx.jobs.busy():
        raise ApiError(409, "job_busy", "another analysis job is running; this deployment runs one job at a time - "
                                        "retry when it has finished")


def submit_job(ctx: AppContext, kind: str, fn, steps) -> Response:
    try:
        st = ctx.jobs.submit(kind, fn, steps)
    except JobBusyError as e:
        raise ApiError(409, "job_busy", str(e)) from None
    return model_response(st, 202)


def is_multipart(request: Request) -> bool:
    return request.headers.get("content-type", "").lower().startswith("multipart/form-data")


def is_json(request: Request) -> bool:
    ctype = request.headers.get("content-type", "").lower()
    return ctype.startswith("application/json") or ctype.endswith("+json")


async def read_json_body(request: Request, model: type[BaseModel]) -> BaseModel:
    raw = await request.body()
    try:
        data = json.loads(raw.decode("utf-8") or "{}")
    except (UnicodeDecodeError, ValueError) as e:
        raise ApiError(400, "invalid_json", f"request body is not valid JSON: {e}") from None
    try:
        return model.model_validate(data)
    except ValidationError as e:
        msg = "; ".join(f"{'.'.join(str(x) for x in err['loc'])}: {err['msg']}" for err in e.errors()[:8])
        raise ApiError(422, "validation_error", msg or "invalid request body") from None


async def read_form(request: Request, *, max_files: int = 1, max_fields: int = 8) -> FormData:
    if not is_multipart(request):
        raise ApiError(415, "unsupported_media_type", "expected a multipart/form-data upload")
    try:
        return await request.form(max_files=max_files, max_fields=max_fields, max_part_size=64 * 1024)
    except BodyTooLarge:
        raise
    except MultiPartException as e:
        raise ApiError(400, "bad_multipart", f"malformed multipart upload: {e.message}") from None


def form_text(form: FormData, name: str, default: str | None = None, max_len: int = 200) -> str | None:
    v = form.get(name)
    if v is None or isinstance(v, UploadFile):
        return default
    v = str(v).strip()
    if len(v) > max_len:
        raise ApiError(422, "validation_error", f"field '{name}' is longer than {max_len} characters")
    return v or default


def form_file(form: FormData, name: str = "file") -> UploadFile:
    v = form.get(name)
    if not isinstance(v, UploadFile):
        raise ApiError(422, "validation_error", f"multipart field '{name}' (a file) is required")
    return v


async def save_upload(upload: UploadFile, dest: Path, limit: int, what: str = "file") -> tuple[Path, int, str]:
    """Copy an uploaded file to ``dest`` in chunks, refusing more than ``limit`` bytes. Returns (path, size, sha256)."""
    h = hashlib.sha256()
    size = 0
    dest.parent.mkdir(parents=True, exist_ok=True)
    out = await run_in_threadpool(dest.open, "wb")  # file I/O off the event loop
    try:
        while True:
            chunk = await upload.read(CHUNK)
            if not chunk:
                break
            size += len(chunk)
            if size > limit:
                raise ApiError(413, "too_large", f"the uploaded {what} exceeds the limit of {limit} bytes")
            h.update(chunk)
            await run_in_threadpool(out.write, chunk)
    except BaseException:
        out.close()
        dest.unlink(missing_ok=True)
        raise
    out.close()
    if size == 0:
        dest.unlink(missing_ok=True)
        raise ApiError(422, "empty_file", f"the uploaded {what} is empty")
    return dest, size, h.hexdigest()


async def read_upload_bytes(upload: UploadFile, limit: int, what: str = "file") -> bytes:
    parts: list[bytes] = []
    size = 0
    while True:
        chunk = await upload.read(CHUNK)
        if not chunk:
            break
        size += len(chunk)
        if size > limit:
            raise ApiError(413, "too_large", f"the uploaded {what} exceeds the limit of {limit} bytes")
        parts.append(chunk)
    if size == 0:
        raise ApiError(422, "empty_file", f"the uploaded {what} is empty")
    return b"".join(parts)


def is_zip_file(path: Path) -> bool:
    with open(path, "rb") as f:
        head = f.read(4)
    return head in (b"PK\x03\x04", b"PK\x05\x06")
