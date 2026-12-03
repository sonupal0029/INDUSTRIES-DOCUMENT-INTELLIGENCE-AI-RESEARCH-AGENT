"""Settings read from environment variables (and the project's .env file).

Pydantic converts the strings in .env into the right types (int, bool) and
rejects invalid values, so a typo fails at startup instead of deep inside a request.
"""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from pydantic import BaseModel

try:  # python-dotenv is optional: without it we just use real environment variables
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover
    load_dotenv = None

# backend/app/core/config.py -> parents[3] is the project root that holds .env
PROJECT_ROOT = Path(__file__).resolve().parents[3]


class Settings(BaseModel):
    max_upload_mb: int = 25
    allowed_extensions: tuple[str, ...] = ("pdf", "docx", "txt", "csv", "xlsx")
    ocr_enabled: bool = True
    ocr_min_chars: int = 40          # a PDF page with fewer characters is treated as scanned
    ocr_language: str = "eng"
    tesseract_cmd: str | None = None  # full path to tesseract.exe on Windows if not on PATH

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
