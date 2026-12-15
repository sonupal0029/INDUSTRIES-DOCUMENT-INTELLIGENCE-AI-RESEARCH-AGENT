# Running the whole system with Docker (Phase 15, Part A)

## First start (PowerShell, from the project root)
```powershell
Copy-Item infrastructure\.env.example infrastructure\.env
notepad infrastructure\.env          # set POSTGRES_PASSWORD and API_KEYS (instructions are inside the file)
docker compose -f infrastructure/docker-compose.yml up --build -d
docker compose -f infrastructure/docker-compose.yml ps        # wait until backend and frontend say "healthy"
```
Open http://localhost:8080 , leave "Backend address" empty, type the key part of `API_KEYS` (the text before the colon).

## Everyday commands
```powershell
docker compose -f infrastructure/docker-compose.yml logs -f backend      # follow the API log
docker compose -f infrastructure/docker-compose.yml restart backend
docker compose -f infrastructure/docker-compose.yml down                 # stop (data is kept in the edi_pgdata volume)
docker compose -f infrastructure/docker-compose.yml down -v              # stop AND DELETE all data
```

## What runs
| Container | Role | Reachable from |
|---|---|---|
| postgres | documents, history, reports | the backend only |
| backend | API (one worker, see below) | the frontend container only |
| frontend | nginx: the dashboard + forwards /api | http://localhost:8080 (this computer only) |

## Rules that are deliberate
* **One backend worker.** The in-memory search index and the rate limiter live inside the process. More workers would each see a different index. The start-up script refuses `WEB_CONCURRENCY` other than 1. Scaling out needs the Qdrant backend and a shared rate limiter (not built yet).
* **The backend refuses to start with an unsafe configuration** (no API key, anonymous mode on, no database, LLM provider without a key). Read the messages in `docker compose logs backend`.
* **Migrations run automatically** at every backend start (`alembic upgrade head`). Run only one backend container.
* The database password is placed inside a URL: use letters and digits only.

## Troubleshooting
| Symptom | Likely cause |
|---|---|
| `set POSTGRES_PASSWORD in infrastructure/.env` | `.env` is missing or not in `infrastructure\` |
| backend restarts in a loop | `docker compose logs backend`: look for `[ERROR]` lines from the pre-flight check |
| browser shows "Cannot reach the server" | backend not healthy yet, or you typed an address: leave the field empty |
| upload fails with 413 | file bigger than 30 MB (nginx). The application limit is 25 MB (`MAX_UPLOAD_MB`) |
| scanned PDFs fail | build with `INSTALL_TESSERACT=1` in `.env` and `OCR_ENABLED=true`, then `up --build` |
