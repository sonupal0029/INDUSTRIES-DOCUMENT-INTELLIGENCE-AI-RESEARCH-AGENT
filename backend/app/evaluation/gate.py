"""Regression gate: compare a fresh evaluation with a saved baseline and fail loudly if quality dropped.

Only meaningful when BOTH runs use the same data, seed, embedder and chunking - the gate checks that first, because comparing different setups is the classic way to get a fake pass or a fake alarm."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

HIGHER_IS_BETTER = ("recall@1", "recall@3", "recall@5", "recall@10", "mrr", "evidence_sufficient_when_present")
LOWER_IS_BETTER = ("false_answer_rate",)


def key_metrics(summary: dict) -> dict[str, float]:
    o = summary["overall"]
    m = {f"recall@{k}": o["recall"][k]["value"] if k in o["recall"] else o["recall"][str(k)]["value"] for k in summary["ks"]}
    m["mrr"] = o["mrr"]["value"]
    m["false_answer_rate"] = o["false_answer_rate"]["value"]
    m["evidence_sufficient_when_present"] = o["answer_threshold_hit_rate"]["value"]
    return m


def make_baseline(summary: dict, setup: dict) -> dict:
    return {"setup": setup, "n_with_answer": summary["overall"]["n_with_answer"], "n_no_answer": summary["overall"]["n_no_answer"],
            "metrics": key_metrics(summary)}


@dataclass
class GateResult:
    passed: bool
    problems: list[str] = field(default_factory=list)       # regressions or setup mismatches (these fail the gate)
    notes: list[str] = field(default_factory=list)          # improvements and anything worth knowing (these never fail it)


def compare(summary: dict, baseline: dict, setup: dict, tolerance: float = 0.03) -> GateResult:
    """Fail if a higher-is-better metric fell by more than `tolerance` (absolute, 0.03 = 3 percentage points) or a lower-is-better one rose by more."""
    res = GateResult(True)
    if baseline["setup"] != setup:
        diff = {k: (baseline["setup"].get(k), setup.get(k)) for k in set(baseline["setup"]) | set(setup) if baseline["setup"].get(k) != setup.get(k)}
        res.passed = False
        res.problems.append(f"Setup differs from the baseline, so the numbers are not comparable: {diff}. Re-save the baseline if the change was intended.")
        return res
    o = summary["overall"]
    if (o["n_with_answer"], o["n_no_answer"]) != (baseline["n_with_answer"], baseline["n_no_answer"]):
        res.passed = False
        res.problems.append("Question counts differ from the baseline (different data?).")
        return res
    now = key_metrics(summary)
    for name, was in baseline["metrics"].items():
        cur = now.get(name)
        if cur is None:
            res.passed = False
            res.problems.append(f"{name}: missing from the new results")
            continue
        delta = cur - was
        worse = -delta if name in HIGHER_IS_BETTER else delta
        if worse > tolerance:
            res.passed = False
            res.problems.append(f"{name}: {was:.1%} -> {cur:.1%} ({delta:+.1%}), worse than the {tolerance:.0%} tolerance")
        elif worse < -tolerance:
            res.notes.append(f"{name}: improved {was:.1%} -> {cur:.1%}. If intended, re-save the baseline so the gain is protected.")
    return res


def save(path: Path, baseline: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(baseline, indent=2, sort_keys=True), encoding="utf-8")


def load(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"No baseline at {path}. Create one first with --save-baseline (on a version you trust).")
    return json.loads(path.read_text(encoding="utf-8"))
