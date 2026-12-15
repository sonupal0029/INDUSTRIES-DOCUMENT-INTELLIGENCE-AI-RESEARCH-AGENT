
"""Domain errors. Each one carries a message that is safe to show to a user."""


class AppError(Exception):
    """Base class for expected, user-presentable errors."""

    def __init__(self, message: str):
        super().__init__(message)
        self.message = message


class ValidationFailure(AppError):
    """The uploaded file is not acceptable (type, size, content)."""


class DuplicateDocument(AppError):
    """The same file content already exists in the workspace."""

    def __init__(self, message: str, existing_document_id: str):
        super().__init__(message)
        self.existing_document_id = existing_document_id


class ProcessingError(AppError):
    """The file was accepted but its content could not be extracted."""


class EmbeddingUnavailable(AppError):
    """The requested embedding model/package is not installed or could not be loaded."""


class OCRUnavailable(AppError):
    """Tesseract is not installed or not configured."""


class VectorStoreError(AppError):
    """The vector database is unreachable, misconfigured, or rejected a request."""


class ProviderError(AppError):
    """The LLM provider is misconfigured or returned an error."""


# Phase 8: HTTP API errors
class AuthenticationError(AppError):
    """The API key is missing or invalid."""


class NotFoundError(AppError):
    """The requested resource does not exist in this workspace."""


class RateLimitExceeded(AppError):
    """The client has exceeded the allowed request rate."""

    def __init__(self, message: str, retry_after_s: int):
        super().__init__(message)
        self.retry_after_s = max(1, int(retry_after_s))

class DependencyMissing(AppError):
    """An optional dependency required for a feature is not installed."""