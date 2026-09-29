"""The web UI (``web/``) served at ``/``: explicit content types, no directory listing, no path escapes.

``.html``/``.js``/``.css`` are sent with ``Cache-Control: no-cache`` (browsers revalidate, so a redeployed UI is
never mixed with stale ES modules). Only files with a known static extension inside ``web/`` are served; hidden
path segments, directories and anything resolving outside ``web/`` are 404.
"""

from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, Request, Response

from cvia.api.common import ctx_of
from cvia.api.errors import not_found

router = APIRouter(tags=["ui"])

STATIC_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".mjs": "text/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".gif": "image/gif",
    ".webp": "image/webp",
    ".ico": "image/x-icon",
    ".json": "application/json",
    ".webmanifest": "application/manifest+json",
    ".woff2": "font/woff2",
    ".woff": "font/woff",
    ".txt": "text/plain; charset=utf-8",
}
NO_CACHE = {".html", ".js", ".mjs", ".css"}


def _serve(web_dir: Path, rel: str) -> Response:
    parts = [p for p in rel.replace("\\", "/").split("/") if p]
    if any(p.startswith(".") or ":" in p for p in parts):
        raise not_found("no such file")
    root = web_dir.resolve()
    path = root.joinpath(*parts).resolve() if parts else root / "index.html"
    if not path.is_relative_to(root) or not path.is_file():
        raise not_found("no such file")
    ctype = STATIC_TYPES.get(path.suffix.lower())
    if ctype is None:
        raise not_found("no such file")
    cache = "no-cache" if path.suffix.lower() in NO_CACHE else "public, max-age=3600"
    return Response(content=path.read_bytes(), media_type=ctype, headers={"Cache-Control": cache})


@router.api_route("/", methods=["GET", "HEAD"], include_in_schema=False)
def index(request: Request) -> Response:
    return _serve(ctx_of(request).settings.web_dir, "index.html")


@router.api_route("/{path:path}", methods=["GET", "HEAD"], include_in_schema=False)
def static_file(path: str, request: Request) -> Response:
    if path == "api" or path.startswith("api/"):
        raise not_found("no such API endpoint")
    return _serve(ctx_of(request).settings.web_dir, path)
