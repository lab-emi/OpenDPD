"""Local access boundary: loopback-only sessions, CSRF, Host/Origin checks.

Threat model (enforced by tests/integration/test_hardening.py): the server listens on
127.0.0.1, but any web page the user visits can still send requests to
``http://127.0.0.1:<port>``. Defences, in order:

1. A launcher **bootstrap secret** (printed by the launcher, embedded in the
   URL it opens) is exchanged for a session cookie; API routes require it.
2. State-changing requests must carry ``X-OpenDPD-CSRF`` equal to the
   session's CSRF token. A foreign page cannot read that token and cannot
   add custom headers cross-origin without a CORS preflight, which is
   refused because no CORS headers are ever sent.
3. ``Host`` must be a loopback host and ``Origin``/``Referer`` (when present)
   must match the server's own origin.
4. Request bodies are capped, with or without a ``Content-Length`` header, and
   so is the nesting of JSON bodies (``opendpd.core.json_limits``).
5. Every response carries a Content-Security-Policy that allows only same-origin
   scripts, styles, images and connections (no inline scripts, no CDN, no
   framing), plus ``nosniff`` and a same-origin referrer policy; API responses
   are never cached.
"""

from __future__ import annotations

import hmac
import re
import secrets
import threading
import time
from dataclasses import dataclass, field
from typing import Dict, Optional
from urllib.parse import urlsplit

from opendpd.core.json_limits import json_problem

SESSION_COOKIE = "opendpd_session"
CSRF_HEADER = "x-opendpd-csrf"
SESSION_MAX_AGE = 7 * 24 * 3600
BOOTSTRAP_MAX_AGE = 120
LAUNCHER_HEADER = "x-opendpd-launcher"
DEFAULT_MAX_BODY = 2 * 1024 * 1024
UPLOAD_MAX_BODY = 2 * 1024 * 1024 * 1024      # /api/v1/datasets/upload streams to disk in chunks
UPLOAD_PATHS = ("/api/v1/datasets/upload", "/api/v1/imports")
LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1", "[::1]"}
SAFE_METHODS = {"GET", "HEAD", "OPTIONS"}
# The frontend is a static bundle: no inline scripts, no eval, no external hosts.
# Inline *styles* stay allowed because Plotly and MUI/Emotion set element styles at runtime.
CONTENT_SECURITY_POLICY = ("default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
                           "img-src 'self' data: blob:; font-src 'self' data:; connect-src 'self'; "
                           "object-src 'none'; base-uri 'none'; frame-ancestors 'none'; form-action 'self'")
SECURITY_HEADERS = (
    (b"content-security-policy", CONTENT_SECURITY_POLICY.encode()),
    (b"x-content-type-options", b"nosniff"),
    (b"x-frame-options", b"DENY"),
    (b"referrer-policy", b"same-origin"),
    (b"cross-origin-opener-policy", b"same-origin"),
    (b"cross-origin-resource-policy", b"same-origin"),
    (b"permissions-policy", b"camera=(), microphone=(), geolocation=(), payment=()"),
)
NO_STORE_PREFIXES = ("/api/", "/bootstrap", "/healthz", "/readyz")


@dataclass
class Session:
    session_id: str
    csrf_token: str
    created_at: float = field(default_factory=time.monotonic)


class SessionStore:
    """In-memory sessions bound to one server process."""

    def __init__(self, bootstrap_token: Optional[str] = None):
        self.bootstrap_token = bootstrap_token or secrets.token_urlsafe(32)
        self.launcher_secret = secrets.token_urlsafe(32)
        self._tokens = {self.bootstrap_token: time.monotonic() + BOOTSTRAP_MAX_AGE}
        self._sessions: Dict[str, Session] = {}
        self._lock = threading.Lock()

    def exchange(self, token: str) -> Optional[Session]:
        with self._lock:
            now = time.monotonic()
            expiry = self._tokens.pop(token, 0)
            if not token or now >= expiry:
                return None
            session = Session(session_id=secrets.token_urlsafe(32), csrf_token=secrets.token_urlsafe(32))
            self._sessions = {key: value for key, value in self._sessions.items() if now - value.created_at < SESSION_MAX_AGE}
            if len(self._sessions) >= 128:
                self._sessions.pop(next(iter(self._sessions)))
            self._sessions[session.session_id] = session
        return session

    def mint(self, launcher_secret: str) -> Optional[str]:
        if not launcher_secret or not launcher_secret.isascii() or not hmac.compare_digest(launcher_secret, self.launcher_secret):
            return None
        with self._lock:
            now = time.monotonic()
            self._tokens = {k: v for k, v in self._tokens.items() if v > now}
            if len(self._tokens) >= 32:
                self._tokens.pop(next(iter(self._tokens)))
            token = secrets.token_urlsafe(32)
            self._tokens[token] = now + BOOTSTRAP_MAX_AGE
            return token

    def get(self, session_id: Optional[str]) -> Optional[Session]:
        if not session_id:
            return None
        with self._lock:
            session = self._sessions.get(session_id)
            if session and time.monotonic() - session.created_at >= SESSION_MAX_AGE:
                self._sessions.pop(session_id, None)
                return None
            return session


def host_is_loopback(host_header: Optional[str]) -> bool:
    if not host_header:
        return False
    match = re.fullmatch(r'(?:localhost|127\.0\.0\.1|\[::1\])(?::([0-9]{1,5}))?', host_header, re.IGNORECASE)
    return bool(match and (match[1] is None or 0 < int(match[1]) <= 65535))


def origin_matches(origin: Optional[str], host_header: Optional[str]) -> bool:
    """True when ``origin`` (an Origin or Referer value) targets this server."""
    if not origin:
        return True   # non-browser clients; CSRF header still required for writes
    try:
        parts = urlsplit(origin)
        parts.port  # Validate malformed IPv6 and port fields before comparison.
    except ValueError:
        return False
    if parts.scheme not in ("http", "https") or not parts.netloc or parts.username or parts.password:
        return False
    return parts.netloc.lower() == (host_header or "").strip().lower()


def _body_problem(body: bytes) -> str | None:
    """Why a JSON body is refused before a route parses it: the framework's own answer to these has another shape."""
    try:
        body.decode("utf-8")
    except UnicodeDecodeError as err:
        return f"JSON must be UTF-8 text; byte {err.start} is not"
    return json_problem(body)


class _BodyRefused(Exception):
    pass


class DatasetImportBoundary:
    """Pause custom-data web entry points before multipart parsing or file access."""

    PATHS = {
        "/api/v1/datasets/upload", "/api/v1/datasets/inspect", "/api/v1/datasets/import",
        "/api/v1/datasets/csv", "/api/v1/datasets/csv/preview", "/api/v1/imports",
        "/api/v1/datasets/synthetic", "/api/v1/pa-library/datasets", "/api/v1/signal-generator/import",
    }

    def __init__(self, app, enabled: bool = False):
        self.app = app
        self.enabled = enabled

    async def __call__(self, scope, receive, send):
        path = scope.get("path", "").rstrip("/")
        blocked = (path in self.PATHS or path == "/api/v1/datasets/import-roots" or path.startswith("/api/v1/datasets/import-roots/")
                   or (path.startswith(("/api/v1/signal-generator/signals/", "/api/v1/pa-library/simulations/")) and path.endswith("/dataset")))
        if scope["type"] == "http" and not self.enabled and blocked:
            await _reject(send, 403, "custom_datasets_coming_soon", "Custom dataset uploads and imports are coming soon. Use a built-in dataset.")
            return
        await self.app(scope, receive, send)


class LocalBoundaryMiddleware:
    """Pure ASGI middleware: Host/Origin checks, body size cap and security headers for every request."""

    def __init__(self, app, max_body: int = DEFAULT_MAX_BODY):
        self.app = app
        self.max_body = max_body

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        raw_headers = [(k.decode('latin-1').lower(), v.decode('latin-1')) for k, v in scope.get('headers', [])]
        for key in ('host', 'origin', 'referer', 'cookie', CSRF_HEADER, LAUNCHER_HEADER, 'sec-fetch-site', 'content-length'):
            if sum(name == key for name, _ in raw_headers) > 1:
                await _reject(send, 400, 'ambiguous_headers', 'duplicate security headers are refused')
                return
        headers = dict(raw_headers)
        method = scope.get("method", "GET").upper()
        host = headers.get("host")
        if scope.get('path', '').startswith('/api/') and headers.get('sec-fetch-site', 'none') not in {'same-origin', 'none'}:
            await _reject(send, 403, "cross_origin_request", "API requests must originate from Studio")
            return
        if not host_is_loopback(host):
            await _reject(send, 400, "host_not_allowed", "this server only answers loopback hosts")
            return
        limit = UPLOAD_MAX_BODY if scope.get("path") in UPLOAD_PATHS else self.max_body
        if scope.get("path") == "/api/v1/backbones/uploads":
            limit = 64 * 1024
        if scope.get('path') in ('/api/v1/datasets/upload', '/api/v1/signal-analyzer/upload'):
            limit = 26 * 1024 * 1024  # 25 MiB CSV plus bounded multipart framing
        if scope.get('path') == '/api/v1/hardware/reports/upload':
            limit = 6 * 1024 * 1024
        if method not in SAFE_METHODS:
            origin = headers.get("origin") or headers.get("referer")
            if not origin_matches(origin, host):
                await _reject(send, 403, "cross_origin_write", "cross-origin state changes are refused")
                return
            length = headers.get("content-length")
            if length and length.isdigit() and int(length) > limit:
                await _reject(send, 413, "payload_too_large", f"request body exceeds {limit} bytes")
                return
        if method == "OPTIONS":
            await _reject(send, 403, "cors_not_supported", "cross-origin requests are not supported")
            return

        started = False
        refusal = None
        no_store = scope.get("path", "").startswith(NO_STORE_PREFIXES)

        async def send_with_headers(message):
            nonlocal started
            if refusal:
                # The app noticed the truncated read and is answering on its own (FastAPI: 400
                # "error parsing the body"); the body was refused here, so this answer replaces it.
                if not started:
                    started = True
                    await _reject(send, *refusal)
                return
            if message["type"] == "http.response.start":
                started = True
                extra = list(SECURITY_HEADERS)
                if no_store:
                    extra.append((b"cache-control", b"no-store"))
                replaced = {key for key, _ in extra}
                existing = [(key, value) for key, value in message.get('headers', []) if key.lower() not in replaced]
                message = {**message, "headers": existing + extra}
            await send(message)

        received = 0
        json_body = bytearray() if "json" in headers.get("content-type", "").partition(";")[0].lower() else None

        async def receive_capped():
            # Chunked (no Content-Length) bodies are counted as they arrive so the
            # cap holds for every request, not only for those that announce a size.
            nonlocal received, refusal
            message = await receive()
            if message["type"] == "http.request":
                chunk = message.get("body", b"")
                received += len(chunk)
                if received > limit:
                    refusal = (413, "payload_too_large", f"request body exceeds {limit} bytes")
                    raise _BodyRefused()
                if json_body is not None:
                    json_body.extend(chunk)
                    # Withholding the last chunk is enough: no route parses a body it has not read to the end.
                    problem = None if message.get("more_body") else _body_problem(bytes(json_body))
                    if problem:
                        refusal = (400, "invalid_json", problem)
                        raise _BodyRefused()
            return message

        try:
            await self.app(scope, receive_capped, send_with_headers)
        except _BodyRefused:
            if not started:
                started = True
                await _reject(send, *refusal)
        except Exception:
            # Answered here because Starlette's own 500 page is sent outside this middleware, without its headers.
            if not started:
                await _reject(send, 500, "internal_error",
                              "Studio could not complete this request; the terminal that runs it shows the error")
            raise


async def _reject(send, status: int, code: str, message: str) -> None:
    import json
    from opendpd.schemas.common import error_payload
    body = json.dumps(error_payload(code, message)).encode()
    await send({"type": "http.response.start", "status": status,
                "headers": [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode()),
                            (b"cache-control", b"no-store"), *SECURITY_HEADERS]})
    await send({"type": "http.response.body", "body": body})
