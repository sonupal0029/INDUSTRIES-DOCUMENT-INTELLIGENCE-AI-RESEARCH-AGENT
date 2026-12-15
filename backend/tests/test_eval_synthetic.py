"""Synthetic benchmark: determinism, label correctness, and a REAL end-to-end run of the actual pipeline with floors under the measured values."""
import json

import pytest

from app.evaluation.dataset import load_cuad
from app.evaluation.pipeline import run_evaluation
from app.evaluation.synthetic import CLAUSES, make_synthetic


def test_deterministic_and_seed_sensitive():
    a, ia = make_synthetic(6, seed=1)
    b, ib = make_synthetic(6, seed=1)
    c, _ = make_synthetic(6, seed=2)
    assert a == b and ia == ib and a != c


def test_gold_spans_are_exact_substrings_of_their_contract():
    contracts, items = make_synthetic(10)
    text = {c.title: c.text for c in contracts}
    gold = [i for i in items if i.golds]
    assert gold and all(g in text[i.title] for i in gold for g in i.golds)


def test_every_contract_is_asked_about_every_category():
    contracts, items = make_synthetic(10)
    assert all(len([i for i in items if i.title == c.title]) == len(CLAUSES) for c in contracts)
    absent = [i for i in items if not i.golds]
    assert absent and all(i.details == "" or i.details not in ("direct", "paraphrase", "indirect") for i in absent)


def test_every_category_appears_with_all_three_wordings():
    _, items = make_synthetic(20)
    seen = {}
    for i in items:
        if i.golds:
            seen.setdefault(i.category, set()).add(i.details)
    assert set(seen) == set(CLAUSES) and all(v == {"direct", "paraphrase", "indirect"} for v in seen.values())


@pytest.fixture(scope="module")
def evaluated(tmp_path_factory):
    contracts, items = make_synthetic(20, seed=7)
    out = tmp_path_factory.mktemp("eval")
    summary, md = run_evaluation(contracts, items, dataset_name="synthetic test", banner="Synthetic data.", out_dir=out, log=lambda m: None)
    return contracts, items, summary, md, out


def test_real_pipeline_meets_floors(evaluated):
    _, items, s, md, out = evaluated
    o = s["overall"]
    # measured on this benchmark: R@5 84%, R@10 97.9%, false-answer 4.2%. Floors leave room for noise but catch real breakage.
    assert o["recall"][5]["value"] >= 0.75 and o["recall"][10]["value"] >= 0.90 and o["recall"][1]["value"] >= 0.40
    assert o["false_answer_rate"]["value"] <= 0.15
    assert o["n_with_answer"] + o["n_no_answer"] == len(items)
    assert (out / "report.md").read_text(encoding="utf-8") == md
    data = json.loads((out / "results.json").read_text(encoding="utf-8"))
    assert len(data["items"]) == len(items) and data["meta"]["dataset"] == "synthetic test"


def test_indirect_wording_is_harder_than_direct(evaluated):
    from app.evaluation.metrics import mean
    _, items, s, _, out = evaluated
    rows = json.loads((out / "results.json").read_text(encoding="utf-8"))["items"]
    det = {i.item_id: i.details for i in items}
    def r3(w):
        return mean([1.0 if (r["first_rank"] and r["first_rank"] <= 3) else 0.0 for r in rows if det[r["item_id"]] == w])
    assert r3("direct") > r3("indirect")          # if this ever flips, the benchmark stopped measuring what it claims to


def test_cuad_format_round_trip_gives_the_same_results(evaluated, tmp_path):
    """Write the synthetic data in CUAD's own file layout, load it with the CUAD loader, evaluate: the numbers must match."""
    contracts, items, summary, _, _ = evaluated
    Q = 'Highlight the parts (if any) of this contract related to "{c}" that should be reviewed by a lawyer. Details: {d}'
    data = {"data": [{"title": c.title, "paragraphs": [{"context": c.text, "qas": [
        {"id": i.item_id, "question": Q.format(c=i.category, d=i.details), "is_impossible": not i.golds,
         "answers": [{"text": g, "answer_start": c.text.find(g)} for g in i.golds]} for i in items if i.title == c.title]}]} for c in contracts]}
    p = tmp_path / "CUAD_like.json"
    p.write_text(json.dumps(data), encoding="utf-8")
    c2, i2 = load_cuad(p)
    assert len(c2) == len(contracts) and len(i2) == len(items)
    s2, _ = run_evaluation(c2, i2, dataset_name="roundtrip", log=lambda m: None)
    for k in (1, 3, 5, 10):
        assert s2["overall"]["recall"][k]["value"] == summary["overall"]["recall"][k]["value"]
    assert s2["overall"]["false_answer_rate"]["value"] == summary["overall"]["false_answer_rate"]["value"]
