"""Vercel entry point: Vercel looks for `app` in api/index.py.

Vercel rewrites every request to /api/index.py (see vercel.json), and
the ASGI scope path can arrive as that destination instead of the
original URL, which made FastAPI 404 on "/" in production even though
the same routes work locally. This wrapper restores the original path
(from the forwarded-uri headers Vercel sets, or by stripping the
/api/index.py prefix) before FastAPI routes the request.
"""

import sys
from pathlib import Path
from urllib.parse import parse_qs, urlparse

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scout.web import app as _fastapi_app  # noqa: E402

_PREFIXES = ("/api/index.py", "/api/index", "/index.py")
_FORWARDED_HEADERS = (b"x-forwarded-uri", b"x-original-uri",
                      b"x-vercel-original-url", b"x-original-url")


def _original_path(scope: dict) -> str:
    # vercel.json rewrite passes the original path as ?__path=/...
    query = parse_qs((scope.get("query_string") or b"").decode("latin-1"))
    if query.get("__path"):
        return query["__path"][0] or "/"
    headers = dict(scope.get("headers") or [])
    for name in _FORWARDED_HEADERS:
        value = headers.get(name)
        if value:
            path = urlparse(value.decode("latin-1")).path
            if path:
                return path
    path = scope.get("path") or "/"
    for prefix in _PREFIXES:
        if path == prefix:
            return "/"
        if path.startswith(prefix + "/"):
            return path[len(prefix):]
    return path


async def app(scope, receive, send):
    """ASGI app Vercel serves; normalizes the rewritten path first."""
    if scope.get("type") in ("http", "websocket"):
        scope = dict(scope)
        scope["path"] = _original_path(scope)
        scope["raw_path"] = scope["path"].encode()
    await _fastapi_app(scope, receive, send)
