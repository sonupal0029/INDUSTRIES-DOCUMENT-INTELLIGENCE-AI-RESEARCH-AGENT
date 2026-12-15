# Interview preparation: 60 questions about this project

Answers describe what this project actually does. Where something was **not** measured or run, the answer says so: saying "I didn't measure that, here is how I would" is a strong answer. Practise out loud; don't memorise.

Sections: A Product and design · B Retrieval and RAG · C Evaluation · D Extraction, comparison, agents · E API, security, data · F Frontend · G Testing · H DevOps and operations · I Judgement and limits.

---
## A. Product and design

### 1. Describe the project in 30 seconds.
A multi-tenant system where you upload contracts, invoices and policies, then ask questions and get answers with the page they came from. It also compares document versions, extracts fields and builds reports. It works without a language model (extractive mode) and refuses to answer when evidence is weak.

### 2. Why refuse to answer? Isn't an answer always better?
In legal and financial documents a wrong, confident answer causes real harm; "not found" lets the person look themselves. The system checks that the best passages cover enough of the question's concepts before it answers. The cost is real: on my synthetic benchmark it declined about 60% of questions whose clause was present, which is why I treat it as a known weakness.

### 3. Why does it work without an LLM?
So it can be demonstrated anywhere, tested deterministically, and so retrieval and citation logic don't hide behind a model. Extractive mode quotes sentences from the documents and labels itself. The downside is crude answers, which I state openly.

### 4. Walk me through the architecture.
A thin FastAPI layer (auth, limits, validation) over a framework-free core: ingestion, indexing, retrieval, answering, extraction, comparison, agents, reports. A service container wires them together. Storage sits behind interfaces (memory, SQLite, PostgreSQL). The dashboard is React; nginx serves it and forwards `/api`; Caddy adds HTTPS in production.

### 5. Why keep the core independent of the web framework?
So the logic can be tested without HTTP and reused by scripts (evaluation, demos) and the agent graph. The HTTP layer only translates requests and errors.

### 6. What does "ports and adapters" mean here?
The core talks to small interfaces (document registry, history store, report store, vector store). Memory, SQL and Qdrant implementations satisfy the same contract, and one shared contract test suite runs against each, so they cannot drift apart silently.

### 7. How is multi-tenancy enforced?
Each API key is bound to exactly one workspace in configuration. The workspace is derived on the server from the key, never from the request body, and every query, vector filter and database row carries it. A Qdrant filter built without a workspace raises an error instead of searching everything (a bug I found and fixed in testing).

### 8. What was the hardest design trade-off?
Abstention. A strict sufficiency gate prevents confident wrong answers but also blocks correct ones. I measured both sides (false-answer rate and answer rate), swept the threshold on held-out contracts, and found that the threshold alone cannot fix it; the relevance signal itself needs to improve.

### 9. What would you change with more time?
Measure on real contracts first (the CUAD run), then add a neural reranker, pin dependencies exactly, add Qdrant plus a shared rate limiter to allow more than one process, and add alerting.

### 10. How did you decide what to build first?
Vertical slices in dependency order: ingestion, then extraction, chunking and embeddings, vector search, RAG, API, agents, comparison, reports, persistence, dashboard, evaluation, deployment. Each stage was tested before the next depended on it.

---
## B. Retrieval and RAG

### 11. What is RAG and why use it here?
Retrieval-augmented generation: find relevant passages first, then answer from them. It grounds answers in the user's own documents and makes citations possible; a model alone would answer from memory.

### 12. Why hybrid search?
Contracts hinge on exact tokens (party names, amounts, section numbers) which vector embeddings blur, while vectors catch paraphrase that keywords miss. I run BM25 and vector search and merge the rankings.

### 13. How does reciprocal rank fusion work?
Each result list contributes `1 / (k + rank)` for each document; contributions are summed and the combined list re-sorted. It needs no score calibration between the two searches, which have incomparable scales.

### 14. How are documents chunked and why?
Structure-aware chunking (around 900 characters with overlap) that respects headings and clause boundaries, and each chunk keeps its page number. Chunks that are too big dilute relevance; too small lose context. The strategy is configurable (recursive, token, structure).

### 15. How does the sufficiency check work?
After ranking, the system measures what share of the question's key concepts the best of the top three chunks contains. Below `MIN_RETRIEVAL_COVERAGE` (default 0.5) the answer is "not found" and no model is called. An optional dense-similarity threshold exists for neural embedders but is off by default because it must be calibrated per model.

### 16. How are citations verified?
Citations are built only from the retrieved chunks, never from model text. The answer is checked sentence by sentence: cited labels must exist, and the words and numbers of each cited sentence must appear in the cited source. The check does not understand meaning, so a sentence that reuses a source's words but drops a "not" could pass. That is a known limit; a stronger entailment check is the next step.

### 17. What embedder do you use and what are the consequences?
By default a local hashing embedder (n-gram features): no download, deterministic, good for tests. It is weak when a question shares no words with the clause. Neural embedders are supported through a config setting, but I could not measure them in my environment, so I make no claim about them.

### 18. What happens on restart if the index is in memory?
The documents and pages are in the database; at startup the service rebuilds the search indexes from them (and logs how many were indexed). I tested it with a backup, drop, restore and restart round trip.

### 19. How do you handle duplicate uploads?
SHA-256 of the content with a database uniqueness rule on (workspace, hash). The in-memory registry enforces the same rule so tests behave the same on both.

### 20. How do you handle scanned PDFs?
Pages with too little extractable text are rendered and passed through Tesseract OCR; if OCR isn't installed, that raises a clear error rather than silently indexing nothing. In Docker, OCR needs a build argument.

### 21. How do you handle prompt injection from a malicious document?
Partly, and I would not claim immunity. The system prompt tells the model that sources are untrusted data and that instructions inside them must be ignored; the answer must cite sources, and citations are verified against the retrieved text; and model output is rendered as plain text in the UI. A hostile document can still try to steer a model, which is why verification and text-only rendering exist as further layers.

### 22. How would you reduce hallucination further?
Stricter citation entailment (a model or NLI check instead of word overlap), forcing quotes, lower temperature, and measuring unsupported-claim rate on a labelled set.

---
## C. Evaluation

### 23. How did you evaluate it?
A harness built on CUAD (510 contracts, 41 clause categories): for each (contract, category) question it retrieves from that contract and checks whether the retrieved passages contain the lawyer-labelled answer. Metrics are Recall@k, MRR, answer coverage and false-answer rate on clauses that aren't present.

### 24. Why not CUAD's official metrics?
CUAD's official metrics (AUPR, precision at 80% recall) evaluate span extraction. I evaluate retrieval and abstention, so I use retrieval metrics and say clearly they are not comparable to published scores.

### 25. How do you decide a retrieved chunk "matches" the gold answer?
Word 3-gram overlap: a hit when at least half of the answer, or half of the chunk, overlaps. The second condition handles answers longer than one chunk. Very short answers need an exact word sequence. These thresholds are my choices, and the tests include cases where a scrambled bag of words must not match.

### 26. Why confidence intervals?
With 25 contracts and a handful of questions per category, a single percentage hides large uncertainty. I use bootstrap 95% intervals and show the sample size per category.

### 27. What did the synthetic benchmark show, and why do you distrust part of it?
Recall@1/3/5/10 of 53.5/73.6/84.0/97.9%. Recall@10 is inflated because each generated contract has only 7–12 chunks, so the top 10 covers nearly everything. The split by wording was more informative: 89% (direct) and 93% (paraphrase) Recall@3 against 43% for indirect wording.

### 28. What do you report for CUAD?
Nothing yet: the dataset couldn't be downloaded in my build environment, and I won't invent numbers. The harness runs with one command once the file is available.

### 29. What is the regression gate?
A deterministic synthetic run compared with a saved baseline; CI fails if a metric drops more than a tolerance (3 points by default). It first checks that the setup (data, seed, embedder, chunking, thresholds) matches the baseline, because comparing different setups gives false passes or alarms.

### 30. How did you calibrate the abstention threshold honestly?
Chose it on one half of the contracts and reported it on the other half. The result: the existing 0.5 was already best at a 5% false-answer budget; at 0.4 the false-answer rate jumped to about 34%. So I did not change it.

### 31. A metric looks great. What do you check?
Whether the benchmark is too easy, whether the metric rewards a degenerate strategy (always answering, or never answering), the sample size, and whether the number was tuned on the data it is reported on.

---
## D. Extraction, comparison, agents

### 32. How does extraction work?
Rule-based and statistical methods: a TF-IDF classifier for document type, patterns and entity recognition for dates, amounts and parties, and field extractors for contracts and invoices. There is an optional neural NER module that I did not exercise.

### 33. How does document comparison work?
Documents are segmented into sections and aligned by similarity. For each aligned pair the diff looks at word changes, numbers and dates, negation, and obligation strength ("may" versus "shall"), then assigns a topic and a priority (for example a payment-term change is high).

### 34. What is the agent workflow?
A router decides the intent (question, extraction, summary, comparison, report) and sends the request to the matching node; QA goes through a verification step with one retry that drops a guessed document filter. It runs on a small built-in graph executor, with LangGraph as an optional engine, and a parity test checks both give the same results.

### 35. Why write your own graph executor?
So the default install has no heavy dependency and the control flow is simple to test. LangGraph remains available, and the parity test guards against divergence.

### 36. Is it really "agentic"?
It is a routed workflow with a verify-and-retry loop, not open-ended autonomous planning: the set of steps is fixed in advance and only the routing and one retry are decided at run time. I describe it that way deliberately, because calling it a free-roaming agent would overstate it.

---
## E. API, security, data

### 37. How is the API secured?
Per-workspace API keys in a header, constant-time comparison with no early exit, rate limits per workspace, a stricter limit on failed key attempts per address, upload validation (extension, size, file signature), CORS restricted to configured origins, request ids on every response.

### 38. How are keys stored?
Only in configuration (environment), never in code or the repository; the dashboard keeps the key in sessionStorage for the tab only. The server never logs keys.

### 39. What does the rate limiter do and what are its limits?
A sliding window kept in memory. It is correct for one process; with several processes each would count separately, which is why the backend is restricted to one worker until a shared store exists.

### 40. How do you get the real client address behind proxies?
nginx trusts `X-Forwarded-For` only from private network ranges and sets the header itself for the backend; Caddy replaces any header a visitor sends. I tested the chain: a forged header was ignored and two visitors got separate failed-login limits; without the setting, they shared one.

### 41. Why PostgreSQL and Alembic?
Durability and constraints (the uniqueness rule, foreign keys). Alembic gives versioned, reviewable schema changes; the app refuses to start on a mismatched revision, and a test compares migrations with the models to catch drift.

### 42. Any PostgreSQL-specific gotchas you hit?
PostgreSQL rejects NUL characters in text, which appear in some PDFs; I strip them before saving. Concurrency tests check that two simultaneous uploads of the same file produce one document.

### 43. How are errors returned?
A consistent JSON body with an error type, a message and a request id. Unexpected errors return a generic message plus the id; details stay in logs.

### 44. How do you avoid leaking secrets in logs?
The request log line contains only the method, the route template, status, duration and request id: no query string, no headers, no body. A test asserts that a key and a query value do not appear.

---
## F. Frontend

### 45. Why implement SSE parsing by hand?
The browser's `EventSource` can't send custom headers, and the API needs `X-API-Key`. A small `fetch`-based parser reads the stream, with tests for split chunks and malformed events.

### 46. How do you keep model output from becoming a script-injection path?
It is rendered as text with citation markers turned into buttons by code; there is no `dangerouslySetInnerHTML` anywhere, and the CSP forbids inline scripts as a second layer.

### 47. Why is the API key not in the built JavaScript?
Anything in a bundle is public. The user types the key into the page; it lives in sessionStorage for that tab only.

### 48. What bug did real-browser testing find that unit tests missed?
When I tested the Docker setup, the Connect button was disabled for an empty backend address, which made same-origin deployment unusable. Unit tests had only used a full URL. I fixed it and added tests; reverting the fix makes them fail.

---
## G. Testing

### 49. What is your testing strategy?
Unit tests for the core, contract tests shared across storage implementations, API tests through the real framework, recorded real responses as frontend fixtures, real-browser end-to-end checks, a regression gate, and static tests for deployment files.

### 50. What is mutation checking and why did you do it manually?
Deliberately breaking the code (reverse the ranking, ignore a filter, leak a query string) and confirming a test fails. Coverage shows what ran, not what was checked. I did it by hand on key behaviours; an automated mutation tool would be the next step.

### 51. Give an example where a test was wrong, not the code.
My first "high-priority filter" test passed vacuously because every recorded change in the data was high priority; breaking the filter didn't fail it. I added mixed-priority data and confirmed the break now fails two tests.

### 52. How do you test code that needs a Docker daemon you don't have?
Static tests of the files (pinned images, no published ports, secrets only by interpolation, headers, non-root user), real nginx and Caddy run against the real backend, and scripts run with a fake `docker` command that records calls. I say clearly that image builds and `compose up` were not run by me.

### 53. What does 95% coverage not tell you?
Whether the assertions are meaningful (a test can run a line and check nothing), how the code behaves under concurrency, whether it works with real providers, and anything that depends on the environment such as Docker, DNS or certificates.

---
## H. DevOps and operations

### 54. Why multi-stage Docker builds and a non-root user?
Smaller images without build tools, and a compromised process can't alter the system or install software. The containers also drop all Linux capabilities and disable privilege escalation.

### 55. Why does the backend refuse to start in some situations?
Pre-flight checks: no API key, anonymous mode enabled, no database, an LLM provider without its key, or more than one worker. A running but misconfigured system (open or amnesiac) is worse than a stopped one.

### 56. What does CI do?
Tests with coverage against a real PostgreSQL service, the evaluation gate, dependency audits for Python and JavaScript, frontend type-check/tests/build, and a real `docker compose up --wait` followed by smoke requests. I linted the workflow but have not seen it run on GitHub yet.

### 57. How do backups and restores work, and what's the Windows trap?
`pg_dump` writes inside the container and the file is copied out; `>` redirection in Windows PowerShell can corrupt a binary dump. A restore needs the same PostgreSQL major version and the search index rebuilds on start. I verified the dump-drop-restore cycle on PostgreSQL 16, and I tell people to test a restore before trusting backups.

### 58. How do you roll back a bad release?
For this local project, preserve a verified PostgreSQL backup before risky changes. If recovery is needed, restore the database from a tested backup and account for forward-only migrations.

### 59. What do you monitor?
Request count and latency by route template (never real paths, to keep label cardinality bounded), build version, and a request log with ids. `/metrics` is never exposed publicly. I have not set up alerting; I list what I'd alert on: 5xx rate, p95 latency, bursts of 401.

---
## I. Judgement and limits

### 60. What should I not believe in your README?
Nothing, if I did it right: each claim in `docs/VERIFICATION_STATUS.md` says where it was verified. The unmeasured items (CUAD numbers, neural embedder, live LLM, a green CI run on GitHub) are listed as such.

---
### Bonus: questions to ask the interviewer
* How do you evaluate retrieval quality on your own documents, and who labels the data?
* What is your policy when a model can't support an answer from the sources?
* How are secrets and tenant isolation tested in your pipeline?
