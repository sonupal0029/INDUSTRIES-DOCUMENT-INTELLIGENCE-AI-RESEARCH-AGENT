"""FastAPI dependencies: who is calling (workspace) and which services to use."""
from __future__ import annotations

from fastapi import Header, Request

from app.api.security import Authenticator, RateLimiter
from app.core.errors import AuthenticationError
from app.services.container import AppServices


def get_services(request: Request) -> AppServices:
    return request.app.state.services


async def get_workspace(request: Request, x_api_key: str | None = Header(default=None)) -> str:
    """Resolve the workspace from the API key (never from the request body) and apply rate limits."""
    auth: Authenticator = request.app.state.auth
    ip = request.client.host if request.client else "unknown"
    try:
        workspace = auth.workspace_for(x_api_key)
    except AuthenticationError:
        request.app.state.auth_failures.check(f"ip:{ip}")      # slows down key guessing
        raise
    limiter: RateLimiter = request.app.state.limiter
    limiter.check(f"ws:{workspace}")
    return workspace
