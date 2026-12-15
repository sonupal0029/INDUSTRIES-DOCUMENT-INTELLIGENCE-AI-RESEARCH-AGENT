"""One function that runs a whole evaluation and writes the reports. Used by scripts/eval_cuad.py and scripts/eval_synthetic.py."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Callable

from app.core.config import Settings, get_settings
from app.embeddings.providers import build_embedder
from app.evaluation.dataset import Contract, EvalItem, dataset_stats
from app.evaluation.report import summarize, to_markdown
from app.evaluation.runner import (evaluate_answers, evaluate_retrieval, ingest_contracts, services_answerer, services_retriever)
from app.services.container import build_services
from app.vectorstore.memory_store import InMemoryVectorStore

WORKSPACE = "evaluation"


def eval_settings(base: Settings | None = None) -> Settings:
    """The user's normal settings (chunking, embedder...) but: never touch their database, no OCR, no upload-size surprises."""
    s = base or get_settings()
    return s.model_copy(update={"database_url": None, "ocr_enabled": False, "max_upload_mb": 200, "rebuild_indexes_on_start": False})


def run_evaluation(contracts: list[Contract], items: list[EvalItem], *, dataset_name: str, banner: str | None = None, settings: Settings | None = None,
                   ks: tuple[int, ...] = (1, 3, 5, 10), query_style: str = "plain", with_answers: bool = False, out_dir: Path | None = None,
                   extra_meta: dict | None = None, log: Callable[[str], None] = lambda m: print(m, file=sys.stderr)) -> tuple[dict, str]:
    settings = eval_settings(settings)
    embedder = build_embedder(settings)
    services = build_services(settings, store=InMemoryVectorStore(), embedder=embedder, use_llm_from_settings=with_answers)
    log(f"Indexing {len(contracts)} contracts with {embedder.name if hasattr(embedder, 'name') else type(embedder).__name__} ...")
    corpus = ingest_contracts(services, WORKSPACE, contracts, progress=lambda n, t: log(f"  indexed {n}/{t}") if n % 10 == 0 or n == t else None)
    usable = [i for i in items if i.title in corpus.document_ids]
    skipped = len(items) - len(usable)
    if not usable:
        raise RuntimeError(f"No contract could be indexed. First problems: {dict(list(corpus.failed.items())[:3])}")
    log(f"Retrieval: {len(usable)} questions ...")
    false_positive_traces: list[dict] = []
    results = evaluate_retrieval(
        usable,
        services_retriever(services, WORKSPACE, corpus),
        query_style,
        ks,
        progress=lambda n, t: log(f"  {n}/{t}"),
        false_positive_traces=false_positive_traces,
    )
    answers = None
    if with_answers:
        log("Answers: running the full question-answering path ...")
        answers = evaluate_answers(usable, services_answerer(services, WORKSPACE, corpus), query_style, progress=lambda n, t: log(f"  {n}/{t}"))
    summary = summarize(results, ks, answers)
    stats = dataset_stats([c for c in contracts if c.title in corpus.document_ids], usable)
    meta = {"dataset": dataset_name, "banner": banner,
            "contracts indexed": f"{stats['contracts']} of {len(contracts)}" + (f" (failed: {len(corpus.failed)})" if corpus.failed else ""),
            "questions": f"{stats['questions']} ({stats['with_answer']} with a gold answer, {stats['no_answer']} without), {stats['categories']} categories",
            "query style": query_style, "embedder": f"{settings.embedding_provider} ({settings.embedding_model if settings.embedding_provider != 'local-hashing' else f'dim {settings.embedding_dim}'})",
            "chunking": f"{settings.chunk_strategy}, size {settings.chunk_size}, overlap {settings.chunk_overlap}",
            "answer mode": "language model" if (with_answers and services.pipeline.llm) else ("extractive" if with_answers else "not run"),
            **(extra_meta or {})}
    if skipped:
        meta["skipped questions (contract failed to index)"] = skipped
    md = to_markdown(summary, meta)
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "report.md").write_text(md, encoding="utf-8")
        (out_dir / "results.json").write_text(json.dumps({"meta": meta, "summary": summary, "failed_contracts": corpus.failed,
                                                          "items": [r.__dict__ for r in results]}, indent=2, default=str), encoding="utf-8")
        (out_dir / "false_positive_traces.json").write_text(
            json.dumps(false_positive_traces, indent=2, ensure_ascii=False, default=str),
            encoding="utf-8",
        )
    return summary, md
