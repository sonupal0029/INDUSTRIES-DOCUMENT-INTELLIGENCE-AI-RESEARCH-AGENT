"""Map domain errors to HTTP responses. Framework-free so the mapping itself is unit-tested."""
from __future__ import annotations

from app.core.errors import (AppError, AuthenticationError, DuplicateDocument, EmbeddingUnavailable, NotFoundError,
                             OCRUnavailable, ProcessingError, ProviderError, RateLimitExceeded, ValidationFailure,
                             VectorStoreError)

# Order matters only for subclasses; none of these inherit from each other except via AppError.
STATUS: dict[type[AppError], int] = {
    AuthenticationError: 401, NotFoundError: 404, DuplicateDocument: 409, ValidationFailure: 422,
    ProcessingError: 422, RateLimitExceeded: 429, ProviderError: 502,
    VectorStoreError: 503, EmbeddingUnavailable: 503, OCRUnavailable: 503,
}


def status_for(exc: AppError) -> int:
    for cls, code in STATUS.items():
        if isinstance(exc, cls):
            return code
    return 400


def error_payload(exc: AppError, request_id: str | None) -> tuple[int, dict, dict]:
    """-> (status, json body, extra headers)"""
    code = status_for(exc)
    body = {"error": type(exc).__name__, "detail": exc.message, "request_id": request_id}
    headers: dict[str, str] = {}
    if isinstance(exc, DuplicateDocument):
        body["existing_document_id"] = exc.existing_document_id
    if isinstance(exc, RateLimitExceeded):
        headers["Retry-After"] = str(exc.retry_after_s)
    if isinstance(exc, AuthenticationError):
        headers["WWW-Authenticate"] = "ApiKey"
    return code, body, headers


def internal_error_payload(request_id: str | None) -> dict:
    """Unexpected errors never reveal details (stack traces, paths, SQL). The details go to the log under the request id."""
    return {"error": "InternalError", "detail": "Something went wrong on the server.", "request_id": request_id}
