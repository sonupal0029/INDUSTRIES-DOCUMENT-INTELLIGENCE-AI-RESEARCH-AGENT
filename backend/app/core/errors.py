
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
