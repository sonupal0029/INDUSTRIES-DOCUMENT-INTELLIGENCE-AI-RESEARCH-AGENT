"""Turning raw per-question results into numbers a human can read - with uncertainty."""
from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone

from app.evaluation.metrics import bootstrap_ci, mean, percentile
from app.evaluation.runner import AnswerResult, ItemResult


def _rate(values: list[float]) -> dict:
    lo, hi = bootstrap_ci(values)
    return {"value": mean(values), "lo": lo, "hi": hi, "n": len(values)}


def _retrieval_block(rs: list[ItemResult], ks: tuple[int, ...]) -> dict:
    gold = [r for r in rs if r.n_gold > 0]
    empty = [r for r in rs if r.n_gold == 0]
    max_k = max(ks)
    return {
        "n_items": len(rs), "n_with_answer": len(gold), "n_no_answer": len(empty),
        "recall": {k: _rate([1.0 if (r.first_rank and r.first_rank <= k) else 0.0 for r in gold]) for k in ks},
        "answer_coverage": {k: _rate([r.covered[k] / r.n_gold for r in gold]) for k in ks},
        "mrr": _rate([1.0 / r.first_rank if (r.first_rank and r.first_rank <= max_k) else 0.0 for r in gold]),
        # for contracts WITHOUT the clause: how often would the system still claim to have enough evidence?
        "false_answer_rate": _rate([1.0 if r.sufficient else 0.0 for r in empty]),
        "answer_threshold_hit_rate": _rate([1.0 if r.sufficient else 0.0 for r in gold]),
    }


def summarize(results: list[ItemResult], ks: tuple[int, ...] = (1, 3, 5, 10), answers: list[AnswerResult] | None = None) -> dict:
    by_cat: dict[str, list[ItemResult]] = defaultdict(list)
    for r in results:
        by_cat[r.category].append(r)
    categories = {c: _retrieval_block(rs, ks) for c, rs in by_cat.items()}
    with_gold = [b for b in categories.values() if b["n_with_answer"]]
    summary = {
        "ks": list(ks),
        "overall": _retrieval_block(results, ks),
        "macro_recall": {k: mean([b["recall"][k]["value"] for b in with_gold]) for k in ks},     # every category counts equally
        "categories": dict(sorted(categories.items(), key=lambda kv: -kv[1]["n_with_answer"])),
        "latency_ms": {"mean": mean([r.latency_ms for r in results]), "p50": percentile([r.latency_ms for r in results], 50),
                       "p95": percentile([r.latency_ms for r in results], 95)},
    }
    if answers is not None:
        gold = [a for a in answers if a.n_gold]
        empty = [a for a in answers if not a.n_gold]
        found_gold = [a for a in gold if a.found]
        summary["answers"] = {
            "n_with_answer": len(gold), "n_no_answer": len(empty),
            "found_rate": _rate([1.0 if a.found else 0.0 for a in gold]),
            "citation_hit_rate_when_found": _rate([1.0 if a.citation_hit else 0.0 for a in found_gold]),
            "correct_end_to_end": _rate([1.0 if (a.found and a.citation_hit) else 0.0 for a in gold]),     # found AND cited the right text
            "abstention_accuracy": _rate([0.0 if a.found else 1.0 for a in empty]),
            "latency_ms": {"p50": percentile([a.latency_ms for a in answers], 50), "p95": percentile([a.latency_ms for a in answers], 95)},
        }
    return summary


def _pct(r: dict) -> str:
    return "–" if r["n"] == 0 else f"{r['value'] * 100:.1f}% ({r['lo'] * 100:.0f}–{r['hi'] * 100:.0f})"


CAVEATS = [
    "A hit means a retrieved chunk shares at least half of its 3-word sequences with a gold answer (or vice versa). This is an automatic proxy; it is not a lawyer's judgement.",
    "Intervals are 95% bootstrap confidence intervals. With few items they are wide; do not read small differences between runs as real.",
    "Retrieval is measured inside ONE contract at a time (the CUAD setting). Searching a whole library of contracts is a harder problem and is not measured here.",
    "'False answer rate' counts questions about clauses that are NOT in the contract where the system still judged its evidence sufficient. Lower is better.",
]


def to_markdown(summary: dict, meta: dict) -> str:
    ks = summary["ks"]
    o = summary["overall"]
    lines = [f"# Evaluation report: {meta.get('dataset', 'unknown dataset')}", "",
             f"Generated {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC", ""]
    if meta.get("banner"):
        lines += [f"> **{meta['banner']}**", ""]
    lines += ["## Setup", ""] + [f"- **{k}**: {v}" for k, v in meta.items() if k not in ("dataset", "banner")] + [""]
    lines += [f"## Retrieval (questions with a gold answer: {o['n_with_answer']}; without: {o['n_no_answer']})", "",
              "| Metric | " + " | ".join(f"@{k}" for k in ks) + " |", "|---|" + "---|" * len(ks),
              "| Recall (a top-k chunk hits a gold answer) | " + " | ".join(_pct(o["recall"][k]) for k in ks) + " |",
              "| Gold answers covered | " + " | ".join(_pct(o["answer_coverage"][k]) for k in ks) + " |",
              "| Recall, categories weighted equally | " + " | ".join(f"{summary['macro_recall'][k] * 100:.1f}%" for k in ks) + " |", "",
              f"- MRR: {_pct(o['mrr'])}",
              f"- False answer rate on clauses that are absent: {_pct(o['false_answer_rate'])}",
              f"- Evidence judged sufficient when a clause IS present: {_pct(o['answer_threshold_hit_rate'])}",
              f"- Retrieval latency per question: p50 {summary['latency_ms']['p50']:.1f} ms, p95 {summary['latency_ms']['p95']:.1f} ms", ""]
    if "answers" in summary:
        a = summary["answers"]
        lines += ["## Answers (the full question-answering path)", "",
                  f"- Answer found when a clause is present: {_pct(a['found_rate'])}",
                  f"- Cited text really contains the clause (of the found ones): {_pct(a['citation_hit_rate_when_found'])}",
                  f"- Found **and** correctly cited: {_pct(a['correct_end_to_end'])}",
                  f"- Correctly declined when the clause is absent: {_pct(a['abstention_accuracy'])}",
                  f"- Latency per question: p50 {a['latency_ms']['p50']:.1f} ms, p95 {a['latency_ms']['p95']:.1f} ms", ""]
    lines += ["## By category (weakest first among those with enough examples)", "",
              "| Category | With answer | Recall@" + str(ks[0]) + " | Recall@" + str(ks[len(ks) // 2]) + " | Recall@" + str(ks[-1]) + " | Absent | False answers |",
              "|---|---|---|---|---|---|---|"]
    rows = [(c, b) for c, b in summary["categories"].items() if b["n_with_answer"]]
    rows.sort(key=lambda cb: cb[1]["recall"][ks[-1]]["value"])
    mid = ks[len(ks) // 2]
    for c, b in rows:
        lines.append(f"| {c} | {b['n_with_answer']} | {_pct(b['recall'][ks[0]])} | {_pct(b['recall'][mid])} | {_pct(b['recall'][ks[-1]])} | {b['n_no_answer']} | "
                     f"{_pct(b['false_answer_rate'])} |")
    lines += ["", "## How to read this", ""] + [f"- {c}" for c in CAVEATS] + [""]
    return "\n".join(lines)
