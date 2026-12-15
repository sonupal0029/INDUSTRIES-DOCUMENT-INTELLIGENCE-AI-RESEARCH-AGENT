# Verification status

Project version: 0.16.0

This page distinguishes recorded project-local verification from work that has not been verified. Update it only when a check is actually run, and record where it ran.

## Code and tests

| Claim | Evidence | Status |
|---|---|---|
| Backend regression tests | Recorded project result: 599 passed, 45 skipped, 9 warnings; exit code 0, using the alternate Python 3.12 environment | Verified locally |
| Phase 16-specific tests | Recorded result: 63 passed, 3 skipped; exit code 0 | Verified locally |
| Frontend and browser checks | Earlier project record: 22/22 real Chromium browser checks passed; do not infer a fresh frontend test run from this | Previously verified |
| GitHub Actions workflow | Workflow configuration exists in `.github/workflows/ci.yml`; no green GitHub Actions run has been verified | **?** Not verified |

## Retrieval quality

| Claim | Evidence | Status |
|---|---|---|
| Evaluation framework | CUAD loader, metrics, synthetic benchmark, and regression gate are present in the project | Implemented; evaluation results must be reported separately |
| Synthetic benchmark | README reports Recall@1/3/5/10 of 53.5/73.6/84.0/97.9% and false-answer rate of 4.2%; generated data, not CUAD | Synthetic only |
| Results on real contracts (CUAD) | `scripts/eval_cuad.py`; no verified CUAD run or measured result is recorded | **—** Not verified |
| Neural embedder quality | No verified quality benchmark recorded | **?** Not measured |
| Live LLM answer quality | LLM paths have been tested with fake and recorded responses; no verified live-provider quality evaluation recorded | **?** Not measured |

## Local Docker

| Claim | Evidence | Status |
|---|---|---|
| Local Docker Compose stack | Recorded local project validation: backend, frontend, and PostgreSQL containers reached a healthy state; frontend available at `http://localhost:8080` | Verified locally |
| GitHub Actions Docker smoke test | Workflow contains a Docker build/start/smoke-test job; no successful GitHub run recorded | **?** Not verified |
| CUAD evaluation on real contracts | Dataset evaluation has not been run and measured results are unavailable | **?** Not performed |

## Explicit unverified checks

| Claim | Evidence | Status |
|---|---|---|
| Docker images build in GitHub Actions | CI Docker job is configured; successful CI execution is not verified | **—** Not verified |
| GitHub Actions workflow passes | No green GitHub Actions run has been observed | **—** Not verified |
| Results on real contracts (CUAD) | No measured CUAD evaluation result is recorded | **?** Not measured |

The local Docker Compose stack was separately verified on your machine. The unverified Docker claim above refers specifically to the GitHub Actions Docker job.

## What you may truthfully say today

- Built a document-intelligence application with document ingestion, hybrid retrieval, citations, comparison, extraction, agents, reports, a dashboard, and PostgreSQL persistence.
- Ran the recorded backend regression suite and verified the local Docker Compose stack.
- Implemented a CUAD evaluation harness and a synthetic retrieval benchmark. Clearly label synthetic metrics as synthetic.
- Configured a GitHub Actions workflow, but do not claim that GitHub Actions has passed until a green run is observed.

## What remains unverified

- CUAD performance numbers on real contracts.
- A successful GitHub Actions run.
- Live LLM answer quality and neural embedder quality.

## Local Docker command

Use the environment-file argument when starting the local stack:

```powershell
docker compose --env-file infrastructure/.env -f infrastructure/docker-compose.yml up --build -d
```

Do not use `docker compose down -v` on the existing local stack; it can delete persistent database data.
