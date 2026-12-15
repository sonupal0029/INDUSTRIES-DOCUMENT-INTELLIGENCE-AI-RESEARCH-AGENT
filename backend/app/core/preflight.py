"""Pre-flight checks for a real deployment: refuse to start with a configuration that is unsafe or would silently lose data.

Local development keeps working without these (the checks run from docker_entrypoint.py, not from create_app)."""
from __future__ import annotations

import shutil
from dataclasses import dataclass

from app.api.security import parse_api_keys
from app.core.config import Settings

RECOMMENDED_KEY_LENGTH = 24


@dataclass(frozen=True)
class Problem:
    severity: str          # "error" blocks startup, "warning" is printed
    message: str

    def __str__(self) -> str:
        return f"[{self.severity.upper()}] {self.message}"


def check(settings: Settings, which=shutil.which) -> list[Problem]:
    out: list[Problem] = []
    err = lambda m: out.append(Problem("error", m))        # noqa: E731
    warn = lambda m: out.append(Problem("warning", m))     # noqa: E731

    try:
        keys = parse_api_keys(settings.api_keys)
    except ValueError as exc:
        keys = {}
        err(f"API_KEYS is malformed: {exc}")
    else:
        if not keys:
            err("API_KEYS is empty: every /api request would be refused. Set API_KEYS=key:workspace (generate a long random key).")
        for k in keys:
            if len(k) < RECOMMENDED_KEY_LENGTH:
                warn(f"An API key is shorter than {RECOMMENDED_KEY_LENGTH} characters. Use a long random value.")
                break
    if settings.allow_anonymous_dev:
        err("ALLOW_ANONYMOUS_DEV=true lets anyone use the API. It is for local development only.")

    origins = [o.strip() for o in settings.cors_origins.split(",") if o.strip()]
    if "*" in origins:
        warn("CORS_ORIGINS contains '*'. The application ignores it; list the real origin(s) instead.")
    if any(o.startswith("http://") and "localhost" not in o and "127.0.0.1" not in o for o in origins):
        warn("CORS_ORIGINS has a plain http:// origin that is not localhost. Use https:// in production.")

    url = (settings.database_url or "").strip()
    if not url:
        err("DATABASE_URL is empty: documents, history and reports would be lost on every restart.")
    elif url.startswith("sqlite"):
        warn("DATABASE_URL points to SQLite. Fine for one small instance; use PostgreSQL for anything shared.")

    if settings.llm_provider not in ("none", "ollama") and not settings.llm_api_key:
        err(f"LLM_PROVIDER={settings.llm_provider} needs LLM_API_KEY.")
    if settings.llm_provider != "none" and not settings.llm_model:
        err("LLM_PROVIDER is set but LLM_MODEL is empty.")
    if settings.vector_backend == "qdrant" and not settings.qdrant_url:
        err("VECTOR_BACKEND=qdrant needs QDRANT_URL.")
    if settings.rate_limit_per_minute <= 0:
        warn("RATE_LIMIT_PER_MINUTE is 0 or negative: check what that means for your deployment.")
    if settings.ocr_enabled and not (settings.tesseract_cmd or which("tesseract")):
        warn("OCR_ENABLED=true but Tesseract is not installed in this image: scanned PDFs will fail. Build with INSTALL_TESSERACT=1 or set OCR_ENABLED=false.")
    return out


def errors(problems: list[Problem]) -> list[Problem]:
    return [p for p in problems if p.severity == "error"]
