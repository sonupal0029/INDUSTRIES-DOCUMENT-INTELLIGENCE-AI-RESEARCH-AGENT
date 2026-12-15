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

    # Chunking. recursive/structure measure size in CHARACTERS, token measures it in WORDS.
    chunk_strategy: Literal["recursive", "token", "structure"] = "structure"
    chunk_size: int = 900
    chunk_overlap: int = 120
    chunk_tokens: int = 150
    chunk_token_overlap: int = 25

    # Embeddings
    embedding_provider: Literal["local-hashing", "sentence-transformers"] = "local-hashing"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_dim: int = 1024         # only used by local-hashing (neural models define their own)

    # LLM provider ("none" = no model: the app answers in clearly labelled extractive mode)
    llm_provider: Literal["none", "openai", "groq", "gemini", "ollama"] = "none"
    llm_model: str = ""
    llm_base_url: str | None = None
    llm_api_key: str | None = None
    llm_timeout_s: float = 60.0

    # Retrieval / RAG
    retrieval_top_k: int = 6
    min_retrieval_coverage: float = 0.5   # share of question concepts the best chunk must contain
    min_dense_score: float | None = None  # optional: calibrate for your embedding model (Phase 14)
    context_token_budget: int = 3000

    # Vector database
    vector_backend: Literal["memory", "qdrant"] = "memory"
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: str | None = None
    qdrant_collection: str = "document_chunks"

    # API (Phase 8)
    api_keys: str = ""                 # "key1:workspaceA,key2:workspaceB" - each key is bound to ONE workspace
    allow_anonymous_dev: bool = False  # local development only: no key needed, workspace "dev"
    rate_limit_per_minute: int = 60
    cors_origins: str = "http://localhost:5173"   # comma separated; the React dev server (Phase 13)
    max_question_chars: int = 2000
    metrics_enabled: bool = False      # serves /metrics (not authenticated: only enable behind a network that outsiders cannot reach)

    # Database (Phase 12). Empty = everything stays in memory (lost on restart).
    #   sqlite:///./data/app.db                    quick local use, no server
    #   postgresql+psycopg://user:pass@localhost:5432/docintel     production
    database_url: str | None = None
    db_pool_size: int = 5
    rebuild_indexes_on_start: bool = True

    # Agents (Phase 9)
    agent_engine: Literal["builtin", "langgraph"] = "builtin"   # builtin = our small tested executor; langgraph = same graph on LangGraph
    agent_max_steps: int = 12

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
