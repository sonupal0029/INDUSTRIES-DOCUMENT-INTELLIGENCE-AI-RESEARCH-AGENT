"""Application factory.

Run (from the backend folder):
    uvicorn app.main:create_app --factory --reload --port 8000
Interactive docs:  http://localhost:8000/docs
"""
from __future__ import annotations

import logging
import time
import uuid

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, PlainTextResponse

from app.api.errors import error_payload, internal_error_payload
from app.api.routes import compare, documents, health, qa
from app.api.security import Authenticator, RateLimiter, parse_api_keys
from app.core.config import Settings, get_settings
from app.core.errors import AppError
from app.observability import Metrics
from app.version import __version__
from app.services.container import AppServices, build_services

log = logging.getLogger("app")
VERSION = __version__


def create_app(services: AppServices | None = None, settings: Settings | None = None) -> FastAPI:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")   # no-op if already configured
    settings = settings or get_settings()
    keys = parse_api_keys(settings.api_keys)                  # raises ValueError at startup on a malformed value
    app = FastAPI(title="Enterprise Document Intelligence API", version=VERSION)
    if services is None:
        services = build_services(settings)
        if settings.rebuild_indexes_on_start:          # a restart empties the in-memory search indexes; the stored documents are still there
            services.rebuild_indexes()
    app.state.services = services
    app.state.auth = Authenticator(keys, settings.allow_anonymous_dev)
    app.state.limiter = RateLimiter(settings.rate_limit_per_minute)
    app.state.auth_failures = RateLimiter(10)                 # 10 wrong keys per minute per IP
    if not keys and not settings.allow_anonymous_dev:
        log.warning("No API_KEYS configured: every /api request will be refused. Set API_KEYS (or ALLOW_ANONYMOUS_DEV=true locally).")

    origins = [o.strip() for o in settings.cors_origins.split(",") if o.strip() and o.strip() != "*"]
    app.add_middleware(CORSMiddleware, allow_origins=origins, allow_methods=["GET", "POST", "DELETE"],
                       allow_headers=["X-API-Key", "Content-Type"],
                       expose_headers=["X-Request-ID", "X-Report-Id", "X-Report-Warning", "Content-Disposition"])   # the browser may only read headers listed here

    metrics = Metrics(VERSION) if settings.metrics_enabled else None

    @app.middleware("http")
    async def request_context(request: Request, call_next):
        request.state.request_id = request.headers.get("x-request-id") or uuid.uuid4().hex[:16]
        started = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception:
            log.exception("Unhandled error [request_id=%s] %s %s", request.state.request_id, request.method, request.url.path)
            response = JSONResponse(internal_error_payload(request.state.request_id), status_code=500)
        elapsed = time.perf_counter() - started
        response.headers["X-Request-ID"] = request.state.request_id
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Cache-Control"] = response.headers.get("Cache-Control", "no-store")
        route = request.scope.get("route")
        template = getattr(route, "path", None) or "unmatched"          # unknown URLs share ONE label, so scanners cannot inflate the metrics
        if metrics is not None:
            metrics.observe(request.method, template, response.status_code, elapsed)
        if request.url.path not in ("/health", "/metrics"):             # the container health check runs every 15 s: keep it out of the log
            # path only (never the query string) and never any header: nothing secret can end up in this line
            log.info("request id=%s method=%s route=%s status=%d ms=%.1f", request.state.request_id, request.method, template, response.status_code, elapsed * 1000)
        return response

    @app.exception_handler(AppError)
    async def handle_app_error(request: Request, exc: AppError):
        status, body, headers = error_payload(exc, getattr(request.state, "request_id", None))
        return JSONResponse(body, status_code=status, headers=headers)

    if metrics is not None:
        @app.get("/metrics", include_in_schema=False)
        def metrics_endpoint() -> PlainTextResponse:
            return PlainTextResponse(metrics.render(), media_type="text/plain; version=0.0.4")

    app.include_router(health.router)
    app.include_router(documents.router)
    app.include_router(compare.router)
    app.include_router(qa.router)
    return app
