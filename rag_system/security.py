"""Public research access with protected administration, or a private API."""
import hmac
import ipaddress
import os
import threading
import time
from collections import OrderedDict, deque
from urllib.parse import urlsplit

from starlette.responses import JSONResponse

_buckets = OrderedDict()
_lock = threading.Lock()


def public_research_request(method, path):
    """Allow only the research routes, leaving new/unknown routes protected."""
    path = path.rstrip("/")
    if method == "POST":
        return path in {"/api/query", "/api/query/stream", "/api/research/stream"}
    if method == "GET":
        return (path in {"/api/papers", "/api/stats", "/api/graph/stats", "/api/privacy"}
                or path.startswith("/api/graph/paper/")
                or path.startswith("/api/graph/author/"))
    return False


def account_request(path):
    """Sign-in and chat-history routes check the visitor's own session, not the administrator token."""
    path = path.rstrip("/")
    return path.startswith("/api/auth/") or path == "/api/conversations" or path.startswith("/api/conversations/")


def cross_site(request):
    """Browsers send cookies with some cross-site requests; refuse those that change account data."""
    if request.headers.get("sec-fetch-site", "") in {"cross-site", "same-site"}:
        return True
    origin = request.headers.get("origin")
    return bool(origin) and urlsplit(origin).netloc.lower() != request.headers.get("host", "").lower()


def research_rate_limit():
    """Deep research runs allowed per client per hour; unreadable values use the default of 20."""
    try:
        return max(1, int(os.getenv("RAG_RESEARCH_RATE_LIMIT_PER_HOUR", "20")))
    except ValueError:
        return 20


def rate_allowed(client, group, limit, window=60, now=None):
    now = time.monotonic() if now is None else now
    with _lock:
        key = (client, group)
        bucket = _buckets.pop(key, deque())
        while bucket and bucket[0] <= now - window:
            bucket.popleft()
        allowed = len(bucket) < limit
        if allowed:
            bucket.append(now)
        _buckets[key] = bucket
        while len(_buckets) > 10000:
            _buckets.popitem(last=False)
        return allowed


async def guard_api(request, call_next):
    if not request.url.path.startswith("/api/") or request.url.path == "/api/health":
        return await call_next(request)
    if request.method == "OPTIONS":
        return await call_next(request)
    client = request.client.host if request.client else "unknown"
    limit = int(os.getenv("RAG_RATE_LIMIT_PER_MINUTE", "60"))
    if not rate_allowed(client, "api", limit):
        return JSONResponse({"detail": "Request limit reached. Try again later."}, 429, headers={"Retry-After": "60"})
    token = os.getenv("RAG_API_TOKEN", "")
    mode = os.getenv("RAG_AUTH_MODE", "local")
    account = account_request(request.url.path)
    if account and request.method not in {"GET", "HEAD"} and cross_site(request):
        return JSONResponse({"detail": "Cross-site request refused."}, 403)
    # Deleting an account checks the password, so it shares sign-in's guessing limit.
    if request.url.path.rstrip("/") in {"/api/auth/login", "/api/auth/register", "/api/auth/delete-account"}:
        if not rate_allowed(client, "sign-in", 10, window=60):
            return JSONResponse({"detail": "Too many sign-in attempts. Try again in a minute."}, 429,
                                headers={"Retry-After": "60"})
        if request.url.path.rstrip("/") == "/api/auth/register" and not rate_allowed(client, "register", 10, window=3600):
            return JSONResponse({"detail": "Too many new accounts from this network. Try again later."}, 429,
                                headers={"Retry-After": "3600"})
    public_research = mode == "public" and (account or public_research_request(request.method, request.url.path))
    if token and not public_research:
        supplied = request.headers.get("Authorization", "")
        if not hmac.compare_digest(supplied.encode(), ("Bearer " + token).encode()):
            return JSONResponse({"detail": "Authentication required."}, 401,
                                headers={"WWW-Authenticate": "Bearer"})
    elif not public_research:
        if mode == "public":
            return JSONResponse({"detail": "Administrator access is not configured."}, 503)
        host = request.url.hostname
        try:
            local_client = ipaddress.ip_address(client).is_private
        except ValueError:
            local_client = client == "testclient"
        if (mode != "local" or not local_client
                or host not in {"localhost", "127.0.0.1", "::1", "testserver"}):
            return JSONResponse({"detail": "Hosted API access requires RAG_API_TOKEN."}, 503)
    if request.url.path == "/api/eval/run" and not rate_allowed(client, "evaluation", 2, window=3600):
        return JSONResponse({"detail": "Evaluation limit reached."}, 429, headers={"Retry-After": "3600"})
    # One research run makes several model calls, so it has its own hourly allowance.
    if (request.url.path.rstrip("/") == "/api/research/stream"
            and not rate_allowed(client, "research", research_rate_limit(), window=3600)):
        return JSONResponse({"detail": "Deep research limit reached. Try again later."}, 429,
                            headers={"Retry-After": "3600"})
    if request.method in {"POST", "PUT", "PATCH"}:
        # A saved answer carries the full report and its sources, so it may be larger than a question.
        saving_answer = account and request.url.path.rstrip("/").endswith("/turns")
        max_body = 262144 if saving_answer else 65536
        body = bytearray()
        async for chunk in request.stream():
            body.extend(chunk)
            if len(body) > max_body:
                return JSONResponse({"detail": f"Request body exceeds {max_body // 1024} KiB."}, 413)
        request._body = bytes(body)
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "same-origin"
    return response
