# Industries Document Intelligence & AI Research Agent

Upload contracts, invoices, policies and spreadsheets. Ask questions in plain language and get answers **with the page they came from**, compare two versions of a contract, extract structured fields, and generate reports. Built as a full stack: FastAPI backend, retrieval-augmented generation (RAG), agent workflow, PostgreSQL, React dashboard, Docker, CI.

> **Status: version 0.16.0.** Everything below was built and tested step by step. [`docs/VERIFICATION_STATUS.md`](docs/VERIFICATION_STATUS.md) states exactly what has been verified, where, and what has not. Read it before quoting any claim from this README.

## What it does

| Capability | How |
|---|---|
| Ingest PDF, Word, Excel, CSV, text (and scanned PDFs with OCR) | `app/document_processing/` — validation by content, cleaning, structure-aware chunking |
| Question answering with citations | hybrid search (keyword + vector, rank fusion) → "is the evidence enough?" check → answer → citation verification |
| Works **without** a language model | extractive mode quotes sentences from your documents and says so; an LLM (OpenAI, Groq, Gemini, Ollama) is optional |
| Refuses to guess | if the evidence is weak the answer is "not found", never an invented one |
| Compare two documents | aligns sections and fields, reports what changed and its priority |
| Agent workflow | a router sends the question to QA, extraction, summary, comparison or report (own executor; LangGraph optional) |
| Reports | PDF / Markdown / JSON, optionally saved |
| Multi-tenant | each API key is bound to one workspace; nothing crosses workspaces |
| Persistence | in-memory for development, SQLite or PostgreSQL with Alembic migrations |

## Architecture

```mermaid
flowchart LR
  U[Browser] -->|HTTPS| C[Caddy]
  C --> N[nginx: dashboard and /api forwarder]
  N --> B[FastAPI backend]
  B --> P[(PostgreSQL)]
  B --> V[(Vector index: memory or Qdrant)]
  B -.optional.-> L[LLM provider]
```

Inside the backend, the framework-free core (ingestion, retrieval, agents, comparison, reports) sits behind a thin HTTP layer, and storage is reached through interfaces so memory, SQLite and PostgreSQL are interchangeable. Details and the reasons behind each choice: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

## Run it

**Backend + dashboard, locally (PowerShell):**
```powershell
cd backend
python -m venv .venv ; .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
$env:ALLOW_ANONYMOUS_DEV = "true"        # development only; never in production
uvicorn app.main:create_app --factory --port 8000
# second terminal
cd frontend ; npm ci ; npm run dev       # http://localhost:5173
```

**Everything in Docker** (PostgreSQL + backend + dashboard):
```powershell
Copy-Item infrastructure\.env.example infrastructure\.env      # then edit it
docker compose --env-file infrastructure/.env -f infrastructure/docker-compose.yml up --build -d
```
Open http://localhost:8080. Full instructions: [`infrastructure/README.md`](infrastructure/README.md).

## API

| Method | Path | Purpose |
|---|---|---|
| POST / GET | `/api/v1/documents` | upload / list |
| GET / DELETE | `/api/v1/documents/{id}` | one document |
| POST | `/api/v1/search` | search passages |
| POST | `/api/v1/ask`, `/api/v1/ask/stream` | answer with citations (the second streams) |
| POST | `/api/v1/agent` | routed agent workflow |
| POST | `/api/v1/compare` | compare documents |
| POST / GET / DELETE | `/api/v1/reports`, `/api/v1/reports/{id}` | generate, list, fetch, delete |
| GET / DELETE | `/api/v1/history` | question history |
| GET | `/api/v1/status`, `/health` | workspace status, liveness |

Every `/api` call needs an `X-API-Key` header. Interactive documentation at `/docs` when running the backend directly.

## How it is evaluated

An evaluation framework ships with the project ([`backend/app/evaluation/`](backend/app/evaluation/)): it loads the public **CUAD** contract dataset, asks one question per clause category, and measures whether the retrieved passages contain the lawyer-labelled answer (Recall@k, MRR, false-answer rate on clauses that are not there, with bootstrap confidence intervals).

**Results on CUAD: not yet measured.** The evaluation must be run on a machine that can download the dataset:
```powershell
python scripts\eval_cuad.py --cuad-json C:\data\CUAD_v1\CUAD_v1.json --contracts 25
```
| Run | Recall@1 | Recall@3 | Recall@5 | Recall@10 | False-answer rate |
|---|---|---|---|---|---|
| **CUAD, 25 contracts** | *fill in after you run it* | | | | |
| Synthetic benchmark (generated contracts, **not** CUAD) | 53.5% | 73.6% | 84.0% | 97.9% | 4.2% |

The synthetic row is a regression alarm, not a quality claim: its contracts have only 7–12 chunks each, so Recall@10 is inflated, and the keyword/hashing embedder struggles when a question shares no words with the clause (Recall@3 43% for indirectly-worded questions against 89% for direct wording). The system also abstains on about 60% of questions whose clause *is* present; a threshold sweep showed that moving the threshold trades that for many more false answers, so the real fix is a better relevance signal (for example a neural reranker), not a number.

## Engineering practices

* **Tests:** several hundred automated backend tests (PostgreSQL included when `TEST_DATABASE_URL` is set), frontend component tests, and real-browser checks with Playwright. Key tests were validated by deliberately breaking the code and confirming they fail ("mutation checks"). Counts change with every release; run `python -m pytest -q` for the current number.
* **Regression gate:** `scripts/eval_gate.py` fails when retrieval quality drops beyond a tolerance.
* **CI:** A GitHub Actions workflow is configured for backend and frontend tests, the evaluation gate, dependency audits, and a Docker Compose smoke test. A successful GitHub Actions run has not yet been verified.
* **Security:** API keys bound to workspaces, rate limits, upload validation by content, model output rendered as text only (never HTML), strict Content-Security-Policy, non-root containers, startup refusal on unsafe configuration, `/metrics` never public.
* **Operations:** structured request logs with request ids (no secrets, no query strings), Prometheus-format metrics, backup and restore runbook, outside-in deployment verifier.

## Known limits (honest list)

* Extractive answers (no LLM) are crude: they can quote the right document but the wrong sentence, and they can mix figures from different contract versions.
* The LLM code paths are tested with recorded and fake responses, not against live providers.
* One backend process only (in-memory index and rate limiter); scaling out needs Qdrant and a shared limiter.
* A single server in the provided cloud design: no high availability, no alerting.
* Relevance relies on a keyword/hashing embedder by default; neural embeddings are supported but were not measured.

## Project layout
```
backend/      FastAPI app (app/), Alembic migrations, tests
frontend/     React + TypeScript dashboard, Playwright browser checks (e2e/)
infrastructure/  Docker Compose (dev and production), nginx/Caddy config, deploy scripts, runbooks
scripts/      demos, evaluation, regression gate, deployment verifier
data/         sample documents, evaluation baselines
docs/         architecture, verification status, interview preparation, portfolio pitch
```

## License
No license file is included yet. Choose one (for example MIT) before publishing the repository.
