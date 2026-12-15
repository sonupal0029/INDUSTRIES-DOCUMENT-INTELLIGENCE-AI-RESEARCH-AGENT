"""Running the evaluation: for every (contract, category) question, retrieve from THAT contract only and check the retrieved text against the gold answers."""
from __future__ import annotations

import asyncio
import re
import time
from dataclasses import dataclass, field
from typing import Callable

from app.evaluation.dataset import Contract, EvalItem
from app.evaluation.metrics import chunk_matches, covered_golds, first_hit_rank


@dataclass
class Retrieved:
    texts: list[str]                 # complete chunk texts, best first
    confidence: float
    sufficient: bool                 # would the system answer from this evidence?
    diagnostics: list[dict] = field(default_factory=list)


@dataclass
class ItemResult:
    item_id: str
    title: str
    category: str
    n_gold: int
    first_rank: int | None
    covered: dict[int, int]          # k -> how many gold answers the top-k chunks cover
    sufficient: bool
    confidence: float
    latency_ms: float
    query: str


@dataclass
class AnswerOutcome:
    found: bool
    citation_texts: list[str]


@dataclass
class AnswerResult:
    item_id: str
    category: str
    n_gold: int
    found: bool
    citation_hit: bool | None        # only meaningful when found and the item has gold answers
    latency_ms: float


RetrieveFn = Callable[[EvalItem, str, int], Retrieved]
AnswerFn = Callable[[EvalItem, str], AnswerOutcome]


def evaluate_retrieval(items: list[EvalItem], retrieve: RetrieveFn, query_style: str = "plain", ks: tuple[int, ...] = (1, 3, 5, 10),
                       progress: Callable[[int, int], None] | None = None,
                       false_positive_traces: list[dict] | None = None) -> list[ItemResult]:
    max_k = max(ks)
    out: list[ItemResult] = []
    for n, item in enumerate(items, start=1):
        query = item.query(query_style)
        t0 = time.perf_counter()
        got = retrieve(item, query, max_k)
        latency = (time.perf_counter() - t0) * 1000
        golds = list(item.golds)
        if not golds and got.sufficient and false_positive_traces is not None:
            false_positive_traces.append({
                "item_id": item.item_id,
                "title": item.title,
                "category": item.category,
                "query": query,
                "confidence": got.confidence,
                "sufficient": got.sufficient,
                "retrieved": got.diagnostics,
            })
        out.append(ItemResult(
            item.item_id, item.title, item.category, len(golds),
            first_hit_rank(got.texts, golds) if golds else None,
            {k: covered_golds(got.texts[:k], golds) for k in ks} if golds else {k: 0 for k in ks},
            got.sufficient, got.confidence, latency, query))
        if progress and (n % 25 == 0 or n == len(items)):
            progress(n, len(items))
    return out


def evaluate_answers(items: list[EvalItem], answer: AnswerFn, query_style: str = "plain",
                     progress: Callable[[int, int], None] | None = None) -> list[AnswerResult]:
    out: list[AnswerResult] = []
    for n, item in enumerate(items, start=1):
        t0 = time.perf_counter()
        res = answer(item, item.query(query_style))
        latency = (time.perf_counter() - t0) * 1000
        hit = None
        if res.found and item.golds:
            hit = any(chunk_matches(t, g) for t in res.citation_texts for g in item.golds)
        out.append(AnswerResult(item.item_id, item.category, len(item.golds), res.found, hit, latency))
        if progress and (n % 25 == 0 or n == len(items)):
            progress(n, len(items))
    return out


# ---------------------------------------------------------------------------------------------- connecting to the real application
@dataclass
class Corpus:
    document_ids: dict[str, str] = field(default_factory=dict)       # contract title -> document id
    failed: dict[str, str] = field(default_factory=dict)             # contract title -> reason


def _filename(title: str, used: set[str]) -> str:
    base = re.sub(r"[^A-Za-z0-9._-]+", "_", title).strip("_")[:100] or "contract"
    name, i = f"{base}.txt", 1
    while name in used:
        i += 1
        name = f"{base}_{i}.txt"
    used.add(name)
    return name


def ingest_contracts(services, workspace_id: str, contracts: list[Contract], progress: Callable[[int, int], None] | None = None) -> Corpus:
    """Upload each contract's text through the NORMAL ingestion path (validation, cleaning, chunking, embedding, indexing)."""
    corpus, used = Corpus(), set()
    for n, c in enumerate(contracts, start=1):
        try:
            rec = services.upload(workspace_id, _filename(c.title, used), c.text.encode("utf-8"))
            if rec.status.value == "indexed":
                corpus.document_ids[c.title] = rec.document_id
            else:
                corpus.failed[c.title] = rec.error or f"status {rec.status.value}"
        except Exception as exc:                                       # one bad contract must not stop the run
            corpus.failed[c.title] = f"{type(exc).__name__}: {exc}"
        if progress:
            progress(n, len(contracts))
    return corpus


def services_retriever(services, workspace_id: str, corpus: Corpus) -> RetrieveFn:
    def retrieve(item: EvalItem, query: str, top_k: int) -> Retrieved:
        r = services.retrieve_chunks(workspace_id, query, top_k=top_k, document_ids=[corpus.document_ids[item.title]])
        diagnostics = [
            {
                "rank": rank,
                "chunk_id": h.chunk.chunk_id,
                "document_name": h.chunk.document_name,
                "page_number": h.chunk.page_number,
                "section": h.chunk.section,
                "chunk_index": h.chunk.chunk_index,
                "score": h.score,
                "dense": h.dense,
                "bm25": h.bm25,
                "coverage": h.coverage,
                "text": h.chunk.text,
            }
            for rank, h in enumerate(r.hits, start=1)
        ]
        return Retrieved(
            [h.chunk.text for h in r.hits],
            r.confidence,
            r.sufficient,
            diagnostics,
        )
    return retrieve


def services_answerer(services, workspace_id: str, corpus: Corpus) -> AnswerFn:
    loop = asyncio.new_event_loop()

    def answer(item: EvalItem, query: str) -> AnswerOutcome:
        a = loop.run_until_complete(services.ask(workspace_id, query, document_ids=[corpus.document_ids[item.title]], record_history=False))
        return AnswerOutcome(a.found, [c.excerpt for c in a.citations])
    return answer
