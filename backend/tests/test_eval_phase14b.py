"""Analysis, regression gate and threshold calibration."""
import json

import pytest

from app.evaluation import gate
from app.evaluation.analysis import abstention_misses, misses, recall_by
from app.evaluation.calibrate import Point, calibrate, choose, split_by_contract, sweep
from app.evaluation.dataset import EvalItem
from app.evaluation.pipeline import run_evaluation
from app.evaluation.runner import ItemResult
from app.evaluation.synthetic import make_synthetic


def res(i, cat="A", title="T", n_gold=1, rank=1, conf=0.9, sufficient=True):
    return ItemResult(f"i{i}", title, cat, n_gold, rank, {1: 1, 3: 1, 5: 1, 10: 1}, sufficient, conf, 1.0, "q")


# ---------- analysis
def test_recall_by_slice_is_sorted_worst_first_and_skips_absent_clauses():
    items = [EvalItem(f"i{i}", "T", "A", w, ("g",)) for i, w in enumerate(["direct", "direct", "indirect", "indirect"])] + [EvalItem("i4", "T", "A", "", ())]
    rs = [res(0, rank=1), res(1, rank=2), res(2, rank=None), res(3, rank=9), res(4, n_gold=0, rank=None)]
    out = recall_by(rs, items, lambda it: it.details, k=3)
    assert list(out) == ["indirect", "direct"] and out["indirect"]["recall"] == 0 and out["direct"]["recall"] == 1 and out["direct"]["n"] == 2


def test_misses_lists_never_found_first_and_ignores_hits_and_absent():
    rs = [res(0, rank=1), res(1, rank=7, conf=0.1), res(2, rank=None, conf=0.8), res(3, n_gold=0, rank=None)]
    m = misses(rs, k=3)
    assert [x["item_id"] for x in m] == ["i2", "i1"] and m[1]["found_at_rank"] == 7


def test_abstention_misses_separates_the_two_mistake_kinds():
    rs = [res(0, rank=1, sufficient=False), res(1, rank=1, sufficient=True), res(2, n_gold=0, rank=None, sufficient=True), res(3, n_gold=0, rank=None, sufficient=False)]
    a = abstention_misses(rs)
    assert a == {"retrieved_in_top3_but_system_would_refuse": 1, "of_with_answer": 2, "claimed_evidence_for_absent_clause": 1, "of_absent": 2}


# ---------- calibration
def make_results():
    rs = []
    for c in range(20):                                         # 20 contracts; present clauses score 0.6-0.9, absent ones 0.1-0.45
        rs.append(res(f"p{c}", title=f"C{c}", conf=0.6 + 0.015 * c))
        rs.append(res(f"a{c}", title=f"C{c}", n_gold=0, rank=None, conf=0.1 + 0.0175 * c))
    return rs


def test_sweep_counts_exactly():
    rs = [res(0, conf=0.8), res(1, conf=0.4), res(2, n_gold=0, rank=None, conf=0.6), res(3, n_gold=0, rank=None, conf=0.2)]
    p = sweep(rs, [0.5])[0]
    assert (p.answer_rate, p.false_answer_rate, p.n_present, p.n_absent) == (0.5, 0.5, 2, 2)


def test_choose_prefers_most_answers_within_budget_then_higher_threshold():
    pts = [Point(0.3, 0.9, 0.5, 10, 10), Point(0.5, 0.7, 0.04, 10, 10), Point(0.6, 0.7, 0.0, 10, 10), Point(0.8, 0.2, 0.0, 10, 10)]
    assert choose(pts, 0.05).threshold == 0.6                      # tie on answer rate -> safer threshold
    assert choose([Point(0.3, 0.9, 0.5, 10, 10)], 0.05) is None


def test_split_keeps_each_contract_on_one_side_and_is_stable():
    rs = make_results()
    tune, hold = split_by_contract(rs)
    assert {r.title for r in tune}.isdisjoint({r.title for r in hold}) and len(tune) + len(hold) == len(rs) and tune and hold
    assert split_by_contract(rs) == (tune, hold)


def test_calibrate_reports_holdout_and_handles_impossible_budget():
    out = calibrate(make_results(), 0.05)
    ch = out["chosen"]
    assert ch and ch["holdout"]["n_present"] > 0 and ch["tune"]["false_answer_rate"] <= 0.05
    assert calibrate([res(0, n_gold=0, rank=None, conf=1.0)] * 4, 0.0)["chosen"] is None        # absent-only data: nothing to optimise
    both = [res(0, title="X", conf=0.9), res(1, title="X", n_gold=0, rank=None, conf=1.0)] * 3
    assert calibrate(both, 0.0, thresholds=[0.5, 1.0])["chosen"] is None or calibrate(both, 0.0, thresholds=[0.5, 1.0])["chosen"]["threshold"] == 1.0


# ---------- gate
@pytest.fixture(scope="module")
def run():
    contracts, items = make_synthetic(8, 3)
    s, _ = run_evaluation(contracts, items, dataset_name="g", log=lambda m: None)
    return s


SETUP = {"contracts": 8, "seed": 3}


def test_gate_passes_on_identical_results_and_survives_json_round_trip(run):
    base = json.loads(json.dumps(gate.make_baseline(run, SETUP)))
    assert gate.compare(run, base, SETUP).passed


def worse(summary, factor=0.5, fa=0.5):
    s = json.loads(json.dumps(summary))                              # deep copy (string keys, like a saved file)
    for k in s["overall"]["recall"]:
        s["overall"]["recall"][k]["value"] *= factor
    s["overall"]["mrr"]["value"] *= factor
    s["overall"]["false_answer_rate"]["value"] = min(1.0, s["overall"]["false_answer_rate"]["value"] + fa)
    return s


def test_gate_fails_on_every_kind_of_regression(run):
    base = gate.make_baseline(run, SETUP)
    r = gate.compare(worse(run), base, SETUP)
    assert not r.passed
    text = " ".join(r.problems)
    assert "recall@5" in text and "mrr" in text and "false_answer_rate" in text


def test_gate_tolerance_boundaries(run):
    base = gate.make_baseline(run, SETUP)
    small = json.loads(json.dumps(run))
    small["overall"]["mrr"]["value"] -= 0.02
    assert gate.compare(small, base, SETUP, tolerance=0.03).passed
    assert not gate.compare(small, base, SETUP, tolerance=0.01).passed


def test_gate_improvement_passes_with_a_note(run):
    better = json.loads(json.dumps(run))
    better["overall"]["mrr"]["value"] = min(1.0, better["overall"]["mrr"]["value"] + 0.2)
    r = gate.compare(better, gate.make_baseline(run, SETUP), SETUP)
    assert r.passed and any("improved" in n for n in r.notes)


def test_gate_refuses_to_compare_different_setups_or_data(run):
    base = gate.make_baseline(run, SETUP)
    r = gate.compare(run, base, {"contracts": 8, "seed": 4})
    assert not r.passed and "not comparable" in r.problems[0]
    other = json.loads(json.dumps(run))
    other["overall"]["n_no_answer"] += 1
    assert not gate.compare(other, base, SETUP).passed


def test_baseline_save_load_and_missing_file(run, tmp_path):
    p = tmp_path / "sub" / "b.json"
    gate.save(p, gate.make_baseline(run, SETUP))
    assert gate.load(p)["setup"] == SETUP
    with pytest.raises(FileNotFoundError, match="--save-baseline"):
        gate.load(tmp_path / "nope.json")


def test_the_committed_baseline_matches_a_fresh_run():
    """If this fails after you changed chunking/retrieval: read the gate output, then re-save the baseline only if the change is intended."""
    from pathlib import Path
    from app.evaluation.pipeline import eval_settings
    path = Path(__file__).resolve().parents[2] / "data" / "eval" / "baseline_synthetic.json"
    if not path.exists():
        pytest.skip("baseline not saved yet")
    base = gate.load(path)
    s = eval_settings()
    contracts, items = make_synthetic(base["setup"]["contracts"], base["setup"]["seed"])
    summary, _ = run_evaluation(contracts, items, dataset_name="gate", log=lambda m: None)
    setup = {**base["setup"], "embedder": f"{s.embedding_provider}/{s.embedding_model if s.embedding_provider != 'local-hashing' else s.embedding_dim}",
             "chunking": f"{s.chunk_strategy}/{s.chunk_size}/{s.chunk_overlap}", "min_coverage": s.min_retrieval_coverage, "min_dense": s.min_dense_score}
    r = gate.compare(summary, base, setup)
    assert r.passed, r.problems
