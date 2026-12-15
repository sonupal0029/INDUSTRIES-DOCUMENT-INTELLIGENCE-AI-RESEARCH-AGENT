"""Calibrating the 'is the evidence sufficient?' threshold (MIN_RETRIEVAL_COVERAGE) from saved evaluation results.

Honest procedure: choose the threshold on one half of the CONTRACTS (tune) and report on the other half (holdout). Reporting the number you tuned on would flatter it."""
from __future__ import annotations

import zlib
from dataclasses import dataclass

from app.evaluation.runner import ItemResult


@dataclass
class Point:
    threshold: float
    answer_rate: float          # of questions whose clause IS present: how often the system would answer
    false_answer_rate: float    # of questions whose clause is ABSENT: how often it would answer anyway
    n_present: int
    n_absent: int


def sweep(results: list[ItemResult], thresholds: list[float]) -> list[Point]:
    present = [r for r in results if r.n_gold]
    absent = [r for r in results if not r.n_gold]
    pts = []
    for t in thresholds:
        a = sum(1 for r in present if r.confidence >= t) / len(present) if present else float("nan")
        f = sum(1 for r in absent if r.confidence >= t) / len(absent) if absent else float("nan")
        pts.append(Point(t, a, f, len(present), len(absent)))
    return pts


def split_by_contract(results: list[ItemResult], seed: int = 0) -> tuple[list[ItemResult], list[ItemResult]]:
    """Stable hash split on the contract title: all questions about one contract land on the same side."""
    tune, hold = [], []
    for r in results:
        (tune if zlib.crc32(f"{seed}:{r.title}".encode()) % 2 == 0 else hold).append(r)
    return tune, hold


def choose(points: list[Point], max_false_answer: float) -> Point | None:
    """The threshold that answers most often while keeping false answers within budget. Ties go to the higher (safer) threshold."""
    ok = [p for p in points if p.false_answer_rate <= max_false_answer and p.answer_rate == p.answer_rate]      # NaN answer rate = nothing present to optimise
    if not ok:
        return None
    return max(ok, key=lambda p: (p.answer_rate, p.threshold))


def calibrate(results: list[ItemResult], max_false_answer: float = 0.05, thresholds: list[float] | None = None, seed: int = 0) -> dict:
    thresholds = thresholds or [round(0.05 * i, 2) for i in range(0, 21)]
    tune, hold = split_by_contract(results, seed)
    chosen = choose(sweep(tune, thresholds), max_false_answer)
    out = {"max_false_answer": max_false_answer, "n_tune": len(tune), "n_holdout": len(hold), "chosen": None}
    if chosen:
        h = sweep(hold, [chosen.threshold])[0]
        out["chosen"] = {"threshold": chosen.threshold, "tune": chosen.__dict__, "holdout": h.__dict__}
    return out
