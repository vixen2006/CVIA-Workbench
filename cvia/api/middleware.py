"""Pure-ASGI middleware: request body limits (enforced while receiving) and security headers.

Body limits
-----------
Every request with a body gets a per-route byte limit (:func:`body_limit`). A declared ``Content-Length`` above
the limit is rejected with 413 **before any byte of the body is read**. Otherwise:

* ``multipart/form-data`` (uploads): ``receive`` is wrapped with a byte counter that raises
  :class:`~cvia.api.errors.BodyTooLarge` as soon as the limit is crossed. Upload endpoints parse the form
  themselves (streamed by Starlette into a spooled temporary file), so the exception reaches the JSON 413 handler
  and at most ``limit`` bytes are ever buffered, also for chunked requests without a length.
* any other body (JSON): buffered up to the limit and replayed to the app; crossing the limit answers 413 directly
  (FastAPI would otherwise turn a failure inside its own body parsing into a 400).

Security headers
----------------
Added to every response unless the endpoint set them itself (the HTML report download sets its own CSP):
``X-Content-Type-Options: nosniff``, ``Referrer-Policy: no-referrer``, ``X-Frame-Options: DENY``,
``Cross-Origin-Opener-Policy``/``-Resource-Policy: same-origin``, a ``Permissions-Policy`` and a strict
``Content-Security-Policy``: only same-origin scripts, styles, images (+ ``data:``/``blob:`` images), fetches and
fonts; no plugins, no framing, no ``<base>`` changes. Inline ``style="..."`` *attributes* are allowed through
``style-src-attr 'unsafe-inline'`` because the UI positions bars/meters with them; inline ``<style>`` elements and
inline scripts are not allowed.
"""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable, MutableMapping
from typing import Any

from cvia.api.errors import BodyTooLarge, error_body

Scope = MutableMapping[str, Any]
Message = MutableMapping[str, Any]
Receive = Callable[[], Awaitable[Message]]
Send = Callable[[Message], Awaitable[None]]
ASGIApp = Callable[[Scope, Receive, Send], Awaitable[None]]

CSP = ("default-src 'self'; script-src 'self'; style-src 'self'; style-src-elem 'self'; "
       "style-src-attr 'unsafe-inline'; img-src 'self' data: blob:; connect-src 'self'; font-src 'self'; "
       "object-src 'none'; base-uri 'none'; form-action 'self'; frame-ancestors 'none'")
# The downloaded HTML report is self-contained (inline <style>, data: images) and has no scripts.
REPORT_CSP = ("default-src 'none'; img-src data:; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'; "
              "frame-ancestors 'none'; sandbox")

SECURITY_HEADERS: list[tuple[bytes, bytes]] = [
    (b"x-content-type-options", b"nosniff"),
    (b"referrer-policy", b"no-referrer"),
    (b"x-frame-options", b"DENY"),
    (b"cross-origin-opener-policy", b"same-origin"),
    (b"cross-origin-resource-policy", b"same-origin"),
    (b"permissions-policy", b"camera=(), microphone=(), geolocation=(), payment=(), usb=()"),
    (b"content-security-policy", CSP.encode("ascii")),
]

MULTIPART_OVERHEAD = 256 * 1024  # form boundaries + small text fields
SMALL_JSON_LIMIT = 64 * 1024


def body_limit(method: str, path: str, limits: Any) -> int:
    """Maximum request body size in bytes for ``method path``."""
    if path == "/api/audits":
        return limits.max_upload_bytes + MULTIPART_OVERHEAD
    if path == "/api/models":
        return limits.max_model_bytes + MULTIPART_OVERHEAD
    if path in ("/api/shift/assess", "/api/provenance/verify"):
        return limits.max_upload_bytes + MULTIPART_OVERHEAD
    if path == "/api/provenance/infer":
        return min(limits.max_upload_bytes, 32 * 1024 * 1024) + MULTIPART_OVERHEAD
    return SMALL_JSON_LIMIT


async def _send_error(send: Send, status: int, code: str, message: str) -> None:
    body = json.dumps(error_body(code, message)).encode("utf-8")
    await send({"type": "http.response.start", "status": status,
                "headers": [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode()),
                            (b"connection", b"close"), *SECURITY_HEADERS]})
    await send({"type": "http.response.body", "body": body})


class BodyLimitMiddleware:
    def __init__(self, app: ASGIApp, limits: Any):
        self.app = app
        self.limits = limits

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope.get("method") in ("GET", "HEAD", "OPTIONS"):
            await self.app(scope, receive, send)
            return
        limit = body_limit(scope["method"], scope.get("path", ""), self.limits)
        headers = {k.lower(): v for k, v in scope.get("headers", [])}
        cl = headers.get(b"content-length")
        if cl is not None:
            try:
                declared = int(cl)
                if declared < 0:
                    raise ValueError
            except ValueError:
                await _send_error(send, 400, "bad_request", "invalid Content-Length header")
                return
            if declared > limit:
                await _send_error(send, 413, "too_large",
                                  f"request body of {declared} bytes exceeds the limit of {limit} bytes")
                return
        ctype = headers.get(b"content-type", b"").lower()
        if ctype.startswith(b"multipart/form-data"):
            received = 0

            async def counted() -> Message:
                nonlocal received
                msg = await receive()
                if msg["type"] == "http.request":
                    received += len(msg.get("body", b""))
                    if received > limit:
                        raise BodyTooLarge(limit)
                return msg

            await self.app(scope, counted, send)
            return
        # small bodies: buffer (bounded) and replay
        chunks: list[bytes] = []
        size = 0
        while True:
            msg = await receive()
            if msg["type"] == "http.disconnect":
                return
            if msg["type"] != "http.request":
                continue
            part = msg.get("body", b"")
            size += len(part)
            if size > limit:
                await _send_error(send, 413, "too_large", f"request body exceeds the limit of {limit} bytes")
                return
            chunks.append(part)
            if not msg.get("more_body", False):
                break
        body = b"".join(chunks)
        replayed = False

        async def replay() -> Message:
            nonlocal replayed
            if not replayed:
                replayed = True
                return {"type": "http.request", "body": body, "more_body": False}
            return await receive()

        await self.app(scope, replay, send)


class SecurityHeadersMiddleware:
    def __init__(self, app: ASGIApp):
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        async def send_with_headers(msg: Message) -> None:
            if msg["type"] == "http.response.start":
                present = {k.lower() for k, _ in msg.get("headers", [])}
                extra = [(k, v) for k, v in SECURITY_HEADERS if k not in present]
                msg["headers"] = list(msg.get("headers", [])) + extra
            await send(msg)

        await self.app(scope, receive, send_with_headers)
