# Architecture

## Components

| Part | Responsibility | Where |
|---|---|---|
| HTTP layer | auth, rate limits, validation, errors, streaming | `backend/app/api/`, `backend/app/main.py` |
| Service container | wires everything together; the only place that knows about all parts | `backend/app/services/container.py` |
| Ingestion | validate by content → extract text and pages (OCR if scanned) → clean → chunk | `backend/app/document_processing/` |
| Indexing | embed chunks, store vectors and a keyword index per workspace | `backend/app/services/indexing.py`, `backend/app/embeddings/`, `backend/app/vectorstore/`, `backend/app/rag/bm25.py` |
| Retrieval | hybrid search → rank fusion → rerank → dedupe → sufficiency check | `backend/app/rag/retriever.py` |
| Answering | context assembly → LLM (or extractive mode) → citation verification | `backend/app/rag/pipeline.py`, `backend/app/rag/citations.py`, `backend/app/llm/` |
| Extraction | classify documents, pull entities and contract/invoice fields | `backend/app/extraction/` |
| Comparison | segment, align, diff documents; priority of changes | `backend/app/comparison/` |
| Agents | router → QA / extract / summarize / compare / report, with a verify-and-retry step | `backend/app/agents/` |
| Reports | build and render PDF, Markdown, JSON | `backend/app/reports/` |
| Persistence | registries, history and report stores behind interfaces: memory, SQLite, PostgreSQL | `backend/app/db/`, `backend/alembic/` |
| Evaluation | CUAD loader, metrics, synthetic benchmark, regression gate, calibration | `backend/app/evaluation/` |
| Dashboard | typed API client, SSE parser, five pages | `frontend/src/` |
| Delivery | Docker images, nginx, Caddy, CI, deploy scripts | `infrastructure/`, `.github/` |

## Data flow: upload
1. The browser sends a multipart upload with `X-API-Key`.
2. The key maps to **one workspace**; the workspace is never taken from the request body.
3. The file is validated by its **content** (not just its name), size-limited, and its SHA-256 computed. A duplicate in the same workspace is refused by a database uniqueness rule.
4. Text and page numbers are extracted (scanned pages go through OCR), cleaned, and split into chunks that remember their page.
5. Chunks are embedded and added to the vector index and the keyword index of that workspace. The registry stores the document and its pages.

## Data flow: ask
1. The question is checked (length, content) and rewritten into search terms.
2. Keyword search and vector search both return candidates; **reciprocal rank fusion** merges the two lists; a lexical rerank and a near-duplicate filter follow.
3. **Sufficiency check:** the best chunks must cover enough of the question's concepts (`MIN_RETRIEVAL_COVERAGE`, default 0.5). If not, the answer is "not found" and no model is called.
4. The context is assembled within a token budget; the LLM answers from it (or extractive mode quotes sentences).
5. **Citation verification** checks that cited chunks exist and support the statement; problems are reported with the answer.
6. The answer returns with page-level citations; history is stored.

## Decisions and trade-offs

| Decision | Why | Cost |
|---|---|---|
| Framework-free core, thin HTTP layer | Core logic is testable without a server | One more layer to maintain |
| Ports and adapters for storage | Same tests run against memory, SQLite, PostgreSQL | Interface must stay small and honest |
| Hybrid keyword + vector search | Contracts contain exact terms (names, numbers) that vectors blur | Two indexes to keep in step |
| Refuse when evidence is weak | In legal/financial documents a wrong confident answer is worse than none | Abstains on many answerable questions (measured: ~60% of present clauses on the synthetic benchmark) |
| Works without an LLM | Demonstrable anywhere; no hidden dependency | Extractive answers are crude |
| Workspace bound to the API key | Cannot be spoofed from a request body | Key rotation is a config change |
| One backend process | In-memory index and limiter are simple and correct | No horizontal scaling until Qdrant and a shared limiter |
| Alembic migrations, refuse to start on wrong schema | Prevents silent corruption | Operators must run/allow migrations |
| Hand-written SSE parser in the browser | `EventSource` cannot send an `X-API-Key` header | More code than the built-in |
| Model output rendered as text only | Prevents script injection through generated text | No rich formatting in answers |
| Same-origin deployment (nginx forwards `/api`) | No CORS surface, one address | Dashboard and API must share a host |
| Strict CSP (`script-src 'self'`, no inline) | Limits damage of any injected content | UI must avoid inline scripts and styles |
| Python entrypoint instead of shell script | Immune to Windows line endings | — |
| Pre-flight checks refuse unsafe configs | A running misconfigured system is worse than a stopped one | A config error blocks start |

## Failure behaviour worth knowing
* Database unreachable at start: the container waits, then exits with a message that does not contain the password.
* Restart: the search index is rebuilt from the stored documents.
* LLM provider error: reported to the caller; the retrieval part still works.
* Too many failed key attempts from one address: HTTP 429.
