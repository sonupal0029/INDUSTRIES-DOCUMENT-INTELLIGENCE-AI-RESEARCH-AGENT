# syntax=docker/dockerfile:1
# Backend image. Build context = the backend/ folder.
#   docker build -t edi-backend ./backend
#   docker build --build-arg INSTALL_TESSERACT=1 -t edi-backend ./backend        # scanned-PDF OCR
#   docker build --build-arg INSTALL_EMBEDDINGS=1 -t edi-backend ./backend       # neural embeddings (adds ~1-2 GB)

# ---- stage 1: build the virtual environment (compilers and pip caches stay behind) ----
FROM python:3.13-slim AS builder
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
RUN python -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH
WORKDIR /build
COPY requirements.txt requirements-embeddings.txt ./
ARG INSTALL_EMBEDDINGS=0
RUN pip install -r requirements.txt \
 && if [ "$INSTALL_EMBEDDINGS" = "1" ]; then pip install -r requirements-embeddings.txt; fi

# ---- stage 2: the runtime image ----
FROM python:3.13-slim
ARG INSTALL_TESSERACT=0
RUN if [ "$INSTALL_TESSERACT" = "1" ]; then \
      apt-get update && apt-get install -y --no-install-recommends tesseract-ocr tesseract-ocr-eng && rm -rf /var/lib/apt/lists/*; \
    fi
# A fixed non-root user: a bug in the app cannot write to system files.
RUN groupadd --system --gid 10001 app && useradd --system --uid 10001 --gid app --home-dir /app --shell /usr/sbin/nologin app
COPY --from=builder /opt/venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
WORKDIR /app
COPY --chown=app:app app ./app
COPY --chown=app:app alembic ./alembic
COPY --chown=app:app alembic.ini docker_entrypoint.py ./
USER 10001:10001
EXPOSE 8000
# Liveness only (the /health route reveals nothing). Python is already here, so no curl is needed.
HEALTHCHECK --interval=15s --timeout=5s --start-period=45s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)"
ENTRYPOINT ["python", "docker_entrypoint.py"]
