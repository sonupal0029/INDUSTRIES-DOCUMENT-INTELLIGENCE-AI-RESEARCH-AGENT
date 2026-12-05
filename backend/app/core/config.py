
"""Settings read from environment variables (and the project's .env file).

Pydantic converts the strings in .env into the right types (int, bool) and
rejects invalid values, so a typo fails at startup instead of deep inside a request.
"""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

try:  # python-dotenv is optional
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover
    load_dotenv = None

PROJECT_ROOT = Path(__file__).resolve().parents[3]


class Settings(BaseModel):
    max_upload_mb: int = 25
    allowed_extensions: tuple[str, ...] = ("pdf", "docx", "txt", "csv", "xlsx")
    ocr_enabled: bool = True
    ocr_min_chars: int = 40
    ocr_language: str = "eng"
    tesseract_cmd: str | None = None

    # Phase 5: chunking
    chunk_strategy: Literal["recursive", "token", "structure"] = "structure"
    chunk_size: int = 900
    chunk_overlap: int = 120
    chunk_tokens: int = 150
    chunk_token_overlap: int = 25

    # Phase 5: embeddings
    embedding_provider: Literal["local-hashing", "sentence-transformers"] = "local-hashing"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_dim: int = 1024

    # Phase 6: vector database
    vector_backend: Literal["memory", "qdrant"] = "memory"
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: str | None = None
    qdrant_collection: str = "document_chunks"

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024


@lru_cache
def get_settings() -> Settings:
    if load_dotenv:
        load_dotenv(PROJECT_ROOT / ".env")
    values = {}
    for name in Settings.model_fields:
        raw = os.environ.get(name.upper())
        if raw not in (None, ""):
            values[name] = raw
    return Settings(**values)
