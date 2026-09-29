"""Assurance reports and downloads, the workbench audit log, evidence artifacts, scenario ground truth."""

from __future__ import annotations

import json
import re

from fastapi import APIRouter, Request, Response

from cvia.api.common import check_id, ctx_of, download_headers, json_bytes_response, json_response
from cvia.api.errors import not_found
from cvia.api.middleware import REPORT_CSP

router = APIRouter(prefix="/api", tags=["reports"])

BUNDLED_KEYS = ("demo-clean", "demo-attack", "shift", "models")
_SEED_KEY = re.compile(r"^seed-[0-9]{1,10}-(clean|attack)(-n[0-9]{1,4})?$")


def _files(request: Request, run_id: str):
    files = ctx_of(request).store.report_files(check_id(run_id, "run"))
    if files is None:
        raise not_found("no report for this run id (reports are kept for the 10 most recent runs)")
    return files


@router.get("/reports/{run_id}")
def get_report(run_id: str, request: Request) -> Response:
    # the stored report.json *is* the signed report, served byte-for-byte
    return json_bytes_response(_files(request, run_id).report_json.read_bytes())


@router.get("/reports/{run_id}/report.json")
def report_json(run_id: str, request: Request) -> Response:
    data = _files(request, run_id).report_json.read_bytes()
    return json_bytes_response(data, headers=download_headers(f"cvia-report-{run_id}.json"))


@router.get("/reports/{run_id}/report.html")
def report_html(run_id: str, request: Request) -> Response:
    data = _files(request, run_id).report_html.read_bytes()
    headers = download_headers(f"cvia-report-{run_id}.html")
    headers["Content-Security-Policy"] = REPORT_CSP
    return Response(content=data, media_type="text/html; charset=utf-8", headers=headers)


@router.get("/reports/{run_id}/bundle.zip")
def report_bundle(run_id: str, request: Request) -> Response:
    data = _files(request, run_id).bundle_zip.read_bytes()
    return Response(content=data, media_type="application/zip",
                    headers=download_headers(f"cvia-report-bundle-{run_id}.zip"))


@router.get("/audit-log")
def audit_log(request: Request) -> Response:
    ctx = ctx_of(request)
    entries = ctx.audit_log.entries()
    from cvia.provenance.audit_log import verify_audit_entries

    head = entries[-1].entry_hash if entries else "0" * 64
    ok, detail = verify_audit_entries(entries, ctx.public_key_pem, expected_head=head)
    return json_response({"entries": [e.model_dump(mode="json") for e in entries], "head": head,
                          "verified": bool(ok), "detail": detail, "key_id": ctx.signing_key.key_id})


@router.get("/artifacts/{namespace}/{name}")
def artifact(namespace: str, name: str, request: Request) -> Response:
    got = ctx_of(request).artifact(namespace, name)
    if got is None:
        raise not_found("unknown artifact")
    data, ctype = got
    headers = {"Cache-Control": "private, max-age=3600"}
    if not ctype.startswith("image/"):
        headers.update(download_headers(name))
    return Response(content=data, media_type=ctype, headers=headers)


@router.get("/scenario-keys/{name}")
def scenario_key(name: str, request: Request) -> Response:
    """Ground truth for the UI's clearly labelled "reveal scenario ground truth" toggle. Never used by analysis."""
    ctx = ctx_of(request)
    if name in BUNDLED_KEYS:
        path = ctx.settings.assets_dir / "answer_keys" / f"{name}.json"
    elif _SEED_KEY.match(name):
        path = ctx.data_dir / "answer_keys" / f"{name}.json"
    else:
        raise not_found("unknown scenario key")
    if not path.is_file():
        raise not_found("scenario key not available")
    data = path.read_bytes()
    json.loads(data)  # served only if it is well-formed JSON
    return json_bytes_response(data, headers={"X-CVIA-Ground-Truth": "demonstration only - never used by analysis",
                                              "Cache-Control": "no-store"})
