"""Failure analysis: WHERE does retrieval fail? Slices results by any attribute (category, wording...) and lists the misses."""
from __future__ import annotations

from typing import Callable

from app.evaluation.dataset import EvalItem
from app.evaluation.metrics import bootstrap_ci, mean
from app.evaluation.runner import ItemResult


def recall_by(results: list[ItemResult], items: list[EvalItem], key: Callable[[EvalItem], str], k: int = 3) -> dict[str, dict]:
    """Recall@k per slice, only over questions that have a gold answer. Each slice carries n and a bootstrap CI so small slices look small."""
    by_id = {i.item_id: i for i in items}
    groups: dict[str, list[float]] = {}
    for r in results:
        if r.n_gold == 0 or r.item_id not in by_id:
            continue
        groups.setdefault(key(by_id[r.item_id]), []).append(1.0 if (r.first_rank and r.first_rank <= k) else 0.0)
    out = {}
    for name, vals in groups.items():
        lo, hi = bootstrap_ci(vals)
        out[name] = {"recall": mean(vals), "lo": lo, "hi": hi, "n": len(vals)}
    return dict(sorted(out.items(), key=lambda kv: kv[1]["recall"]))          # worst first


def misses(results: list[ItemResult], k: int = 3, limit: int = 20) -> list[dict]:
    """Questions with a gold answer that the top-k did NOT find, with the rank where it was eventually found (None = never)."""
    bad = [r for r in results if r.n_gold and not (r.first_rank and r.first_rank <= k)]
    bad.sort(key=lambda r: (r.first_rank is not None, r.confidence))          # never-found first, then least confident
    return [{"item_id": r.item_id, "category": r.category, "query": r.query, "found_at_rank": r.first_rank, "confidence": r.confidence} for r in bad[:limit]]


def abstention_misses(results: list[ItemResult]) -> dict:
    """Two different kinds of abstention mistake, kept apart because they have different fixes."""
    gold = [r for r in results if r.n_gold]
    empty = [r for r in results if not r.n_gold]
    found_but_refused = [r for r in gold if r.first_rank and r.first_rank <= 3 and not r.sufficient]
    return {"retrieved_in_top3_but_system_would_refuse": len(found_but_refused), "of_with_answer": len(gold),
            "claimed_evidence_for_absent_clause": sum(1 for r in empty if r.sufficient), "of_absent": len(empty)}
