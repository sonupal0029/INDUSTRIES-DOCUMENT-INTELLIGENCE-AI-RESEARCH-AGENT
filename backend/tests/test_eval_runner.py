import pytest

from app.evaluation.dataset import EvalItem
from app.evaluation.report import summarize, to_markdown
from app.evaluation.runner import AnswerOutcome, Retrieved, evaluate_answers, evaluate_retrieval

G1 = "This Agreement shall be governed by and construed in accordance with the laws of the State of Delaware."
G2 = "Either party may terminate this Agreement for convenience upon thirty days prior written notice."
NOISE = [f"Unrelated paragraph number {i} about delivery schedules, packaging rules and invoices for the goods." for i in range(12)]


def item(i, cat, golds, title="T"):
    return EvalItem(f"{title}__{cat}__{i}", title, cat, "", tuple(golds))


def fake(rank_of_gold: dict[str, int | None], sufficient=True, confidence=0.9):
    """A retriever whose behaviour is KNOWN: it puts the gold text of each item at the rank we choose (None = never)."""
    def retrieve(it, query, k):
        texts = list(NOISE[:k])
        r = rank_of_gold.get(it.item_id)
        if r and r <= k and it.golds:
            texts[r - 1] = it.golds[0]
        return Retrieved(texts, confidence, sufficient)
    return retrieve


def test_perfect_retriever_scores_100_percent():
    items = [item(i, "Governing Law", [G1]) for i in range(5)]
    s = summarize(evaluate_retrieval(items, fake({i.item_id: 1 for i in items})))
    o = s["overall"]
    assert [o["recall"][k]["value"] for k in (1, 3, 5, 10)] == [1, 1, 1, 1] and o["mrr"]["value"] == 1 and o["answer_coverage"][1]["value"] == 1


def test_useless_retriever_scores_zero():
    items = [item(i, "Governing Law", [G1]) for i in range(5)]
    o = summarize(evaluate_retrieval(items, fake({})))["overall"]
    assert [o["recall"][k]["value"] for k in (1, 3, 5, 10)] == [0, 0, 0, 0] and o["mrr"]["value"] == 0


def test_rank_arithmetic_is_exact():
    items = [item(0, "A", [G1]), item(1, "A", [G1]), item(2, "A", [G1]), item(3, "A", [G1])]
    ranks = {items[0].item_id: 1, items[1].item_id: 3, items[2].item_id: 7, items[3].item_id: None}
    o = summarize(evaluate_retrieval(items, fake(ranks)))["overall"]
    assert [o["recall"][k]["value"] for k in (1, 3, 5, 10)] == [0.25, 0.5, 0.5, 0.75]
    assert o["mrr"]["value"] == pytest.approx((1 + 1 / 3 + 1 / 7 + 0) / 4)      # k=10 is the MRR cutoff, so rank 7 counts


def test_mrr_cutoff_is_the_largest_k():
    it = [item(0, "A", [G1])]
    r = evaluate_retrieval(it, fake({it[0].item_id: 7}), ks=(1, 5))
    assert summarize(r, (1, 5))["overall"]["mrr"]["value"] == 0                    # rank 7 is beyond k=5, so it earns nothing
    r = evaluate_retrieval(it, fake({it[0].item_id: 7}), ks=(1, 10))
    assert summarize(r, (1, 10))["overall"]["mrr"]["value"] == pytest.approx(1 / 7)


def test_multiple_gold_answers_partial_coverage():
    it = EvalItem("T__X", "T", "X", "", (G1, G2))
    def retrieve(_, __, k):
        return Retrieved([G1] + NOISE[: k - 1], 0.9, True)                         # only the first gold is retrieved
    r = evaluate_retrieval([it], retrieve)[0]
    assert r.first_rank == 1 and r.covered[10] == 1
    assert summarize([r])["overall"]["answer_coverage"][10]["value"] == 0.5


def test_absent_clauses_measure_false_answers_not_recall():
    present = [item(0, "A", [G1])]
    absent = [item(i, "A", []) for i in range(1, 5)]
    eager = summarize(evaluate_retrieval(present + absent, fake({present[0].item_id: 1}, sufficient=True)))["overall"]
    careful = summarize(evaluate_retrieval(present + absent, fake({present[0].item_id: 1}, sufficient=False)))["overall"]
    assert eager["n_with_answer"] == 1 and eager["n_no_answer"] == 4
    assert eager["false_answer_rate"]["value"] == 1.0 and careful["false_answer_rate"]["value"] == 0.0
    assert eager["recall"][1]["n"] == 1                                            # absent items are NOT counted in recall


def test_categories_are_reported_separately_and_macro_weights_them_equally():
    big = [item(i, "Big", [G1]) for i in range(9)]
    small = [item(100, "Small", [G1])]
    ranks = {i.item_id: 1 for i in big}                                             # Big always found; Small never
    s = summarize(evaluate_retrieval(big + small, fake(ranks)))
    assert s["overall"]["recall"][1]["value"] == pytest.approx(0.9)
    assert s["macro_recall"][1] == pytest.approx(0.5)                               # (1.0 + 0.0) / 2
    assert list(s["categories"])[0] == "Big"                                        # most examples first


def test_answer_evaluation():
    items = [item(0, "A", [G1]), item(1, "A", [G1]), item(2, "A", [G1]), item(3, "A", []), item(4, "A", [])]
    behaviour = {0: AnswerOutcome(True, [G1]),            # found and cited correctly
                 1: AnswerOutcome(True, [NOISE[0]]),      # found but cited the wrong text
                 2: AnswerOutcome(False, []),             # missed it
                 3: AnswerOutcome(False, []),             # correctly declined
                 4: AnswerOutcome(True, [NOISE[1]])}      # claimed an answer for a clause that is not there
    res = evaluate_answers(items, lambda it, q: behaviour[int(it.item_id.split("__")[-1])] if False else behaviour[items.index(it)])
    a = summarize(evaluate_retrieval(items, fake({})), answers=res)["answers"]
    assert a["found_rate"]["value"] == pytest.approx(2 / 3)
    assert a["citation_hit_rate_when_found"]["value"] == 0.5
    assert a["correct_end_to_end"]["value"] == pytest.approx(1 / 3)
    assert a["abstention_accuracy"]["value"] == 0.5


def test_markdown_report_contains_numbers_caveats_and_banner():
    items = [item(i, "Governing Law", [G1]) for i in range(4)] + [item(9, "Governing Law", [])]
    s = summarize(evaluate_retrieval(items, fake({i.item_id: 1 for i in items[:2]})))
    md = to_markdown(s, {"dataset": "TEST SET", "banner": "Synthetic data.", "embedder": "x"})
    assert "# Evaluation report: TEST SET" in md and "> **Synthetic data.**" in md and "- **embedder**: x" in md
    assert "| Governing Law | 4 |" in md and "50.0%" in md                          # 2 of 4 found
    assert "How to read this" in md and "bootstrap" in md and "not a lawyer's judgement" in md


def test_progress_callback_and_latency():
    items = [item(i, "A", [G1]) for i in range(30)]
    seen = []
    res = evaluate_retrieval(items, fake({}), progress=lambda n, t: seen.append((n, t)))
    assert seen == [(25, 30), (30, 30)] and all(r.latency_ms >= 0 for r in res)
    assert summarize(res)["latency_ms"]["p95"] >= summarize(res)["latency_ms"]["p50"]
