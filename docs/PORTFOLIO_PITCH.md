# Portfolio pitch kit

Use only what is true for you. The brackets `[ ]` must be filled with numbers **you measured**. See `VERIFICATION_STATUS.md` for what you may claim today.

## One-line description (GitHub "About")
Document intelligence for contracts and invoices: ask questions and get answers with page citations, compare versions, extract fields. FastAPI, hybrid RAG, PostgreSQL, React, Docker, CI.

## 30-second pitch
"I built a document-intelligence system for contracts and invoices. You upload documents, ask questions, and every answer comes with the page it was taken from. If the evidence is weak it says it can't find an answer instead of guessing. It runs with or without a language model. I also built the evaluation harness for the public CUAD contract dataset and a regression gate in CI, so I can show what changed when I change retrieval."

## 2-minute walk-through (follow this order in an interview)
1. **Problem:** people lose hours finding clauses; a wrong confident answer in a contract is worse than no answer.
2. **Demo** (see script below).
3. **Design:** hybrid keyword + vector search, an "is there enough evidence?" gate, citation verification, workspace isolation through the API key.
4. **Proof:** tests that were validated by breaking the code; an evaluation framework with confidence intervals; findings, including the ones that hurt (the system abstains too often; I measured that a threshold change only trades it for false answers).
5. **Delivery:** Docker Compose locally, nginx with a strict CSP, a configured CI workflow (GitHub run not yet verified), and runbooks.
6. **Honest limits and next step:** one process, no live-LLM measurement, CUAD number `[ ]`, a neural reranker is the next improvement.

## Demo script (5 minutes)
1. Start the stack (`docker compose --env-file infrastructure/.env -f infrastructure/docker-compose.yml up --build -d`), open the dashboard, connect with the key.
2. Use the local demo files `data/sample_documents/vendor_agreement_2025.pdf` and `vendor_agreement_2026.docx`, if available. These sample documents are intentionally excluded from GitHub. If they are unavailable, use your own non-sensitive test documents.
3. **Ask:** "How many days does the vendor have to pay an invoice?" → show the streamed answer, click a citation, show the page.
4. **Ask something absent:** "What is the meaning of life on Mars?" → show the refusal and no sources.
5. **Compare** the two agreements → show changed terms with priority.
6. **Report** → generate the PDF.
7. Show `docs/VERIFICATION_STATUS.md` and one evaluation report. Say plainly what is measured and what is not.

## Resume bullets (choose 3–4; fill the brackets with your own measured values)
* Built a multi-tenant document-intelligence platform (FastAPI, PostgreSQL, React/TypeScript) answering questions over contracts and invoices with page-level citations and an abstain-when-unsure policy.
* Implemented hybrid retrieval (BM25 + vector search with reciprocal rank fusion), a sufficiency gate and citation verification; evaluated on CUAD with Recall@k/MRR and bootstrap confidence intervals `[Recall@3 = __% on __ contracts]`.
* Created an evaluation and regression-gate pipeline (CUAD loader, synthetic benchmark, threshold calibration on a held-out split) wired into CI.
* Shipped with Docker Compose, nginx (strict CSP), Caddy HTTPS, configured GitHub Actions workflow (tests, coverage, dependency audit, Compose smoke test; successful run not yet verified) and backup/restore runbooks `[deployed at __ — only if true]`.
* Wrote `[N]` automated tests and validated them by mutation (deliberately breaking code to confirm failures).

## What to say about weaknesses (this builds trust)
* "Extractive mode is crude; it's a fallback when no LLM is configured."
* "On my synthetic benchmark the system refuses about 60% of questions it could answer. I swept the threshold: lowering it raised false answers sharply, so the real fix is a better relevance signal."
* "I have not measured a neural embedder or a live LLM." (Replace once you have.)

## Before you publish the repository
* Choose a license. * Make sure no `.env` is committed (`.gitignore` covers it). * Run `git log -p | grep -i "api_key\|password"` and rotate anything that ever leaked. * Fill in the CUAD table in `README.md`. * Add 2–3 screenshots (`the dashboard screenshots folder`).
