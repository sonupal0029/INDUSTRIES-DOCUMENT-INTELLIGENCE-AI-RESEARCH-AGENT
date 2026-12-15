import json

import pytest

from app.evaluation.dataset import DatasetError, EvalItem, dataset_stats, load_cuad, parse_question, select_subset
from app.evaluation.queries import PLAIN, build_query

Q = 'Highlight the parts (if any) of this contract related to "{cat}" that should be reviewed by a lawyer. Details: {det}'
TEXT_A = "DISTRIBUTOR AGREEMENT. This Agreement is governed by the laws of the State of Delaware. Either party may terminate on 30 days notice."
TEXT_B = "LICENSE AGREEMENT between X and Y. The licensee shall pay royalties quarterly."


def qa(title, cat, det, answers, impossible=None):
    return {"id": f"{title}__{cat}", "question": Q.format(cat=cat, det=det), "answers": [{"text": t, "answer_start": 0} for t in answers],
            "is_impossible": not answers if impossible is None else impossible}


def squad(path):
    data = {"version": "aok_v1.0", "data": [
        {"title": "A_DISTRIBUTOR", "paragraphs": [{"context": TEXT_A, "qas": [
            qa("A_DISTRIBUTOR", "Governing Law", "Which state's law governs", ["governed by the laws of the State of Delaware"]),
            qa("A_DISTRIBUTOR", "Insurance", "Insurance requirements", []),
            qa("A_DISTRIBUTOR", "Termination For Convenience", "Right to terminate", ["Either party may terminate on 30 days notice", "  "]),
        ]}]},
        {"title": "B_LICENSE", "paragraphs": [{"context": TEXT_B, "qas": [qa("B_LICENSE", "Governing Law", "x", [])]}]},
    ]}
    path.write_text(json.dumps(data), encoding="utf-8")


def test_parse_question_extracts_category_and_details():
    assert parse_question(Q.format(cat="Governing Law", det="Which state's law governs")) == ("Governing Law", "Which state's law governs")
    assert parse_question("some odd question", "TITLE__Cap On Liability") == ("Cap On Liability", "")
    assert parse_question("some odd question", "")[0] == "some odd question"


def test_load_squad_layout(tmp_path):
    p = tmp_path / "CUAD_v1.json"
    squad(p)
    contracts, items = load_cuad(p)
    assert [c.title for c in contracts] == ["A_DISTRIBUTOR", "B_LICENSE"] and contracts[0].text == TEXT_A
    by = {i.item_id: i for i in items}
    assert by["A_DISTRIBUTOR__Governing Law"].golds == ("governed by the laws of the State of Delaware",)
    assert by["A_DISTRIBUTOR__Insurance"].golds == ()                                        # no clause in this contract
    assert by["A_DISTRIBUTOR__Termination For Convenience"].golds == ("Either party may terminate on 30 days notice",)     # blank answer dropped
    assert by["A_DISTRIBUTOR__Governing Law"].category == "Governing Law" and by["A_DISTRIBUTOR__Governing Law"].details == "Which state's law governs"
    assert dataset_stats(contracts, items) == {"contracts": 2, "questions": 4, "with_answer": 2, "no_answer": 2, "categories": 3, "gold_spans": 2,
                                               "avg_contract_chars": round((len(TEXT_A) + len(TEXT_B)) / 2)}


@pytest.mark.parametrize("jsonl", [False, True])
@pytest.mark.parametrize("answers_as_dict", [True, False])
def test_load_flat_rows_like_the_huggingface_export(tmp_path, jsonl, answers_as_dict):
    rows = []
    for cat, ans in [("Governing Law", ["governed by the laws of the State of Delaware"]), ("Insurance", [])]:
        a = {"text": ans, "answer_start": [0] * len(ans)} if answers_as_dict else [{"text": t, "answer_start": 0} for t in ans]
        rows.append({"id": f"A__{cat}", "title": "A", "context": TEXT_A, "question": Q.format(cat=cat, det="d"), "answers": a})
    p = tmp_path / "flat.json"
    p.write_text("\n".join(json.dumps(r) for r in rows) if jsonl else json.dumps(rows), encoding="utf-8")
    contracts, items = load_cuad(p)
    assert len(contracts) == 1 and [i.golds for i in items] == [("governed by the laws of the State of Delaware",), ()]


def test_helpful_errors(tmp_path):
    with pytest.raises(DatasetError, match="atticusprojectai.org/cuad"):
        load_cuad(tmp_path / "missing.json")
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps([{"title": "", "context": "x", "question": "q"}]))
    with pytest.raises(DatasetError, match="missing title"):
        load_cuad(bad)
    conflict = tmp_path / "c.json"
    conflict.write_text(json.dumps([{"title": "T", "context": "one", "question": "q1", "answers": []}, {"title": "T", "context": "two", "question": "q2", "answers": []}]))
    with pytest.raises(DatasetError, match="share the title"):
        load_cuad(conflict)
    empty = tmp_path / "e.json"
    empty.write_text(json.dumps({"data": []}))
    with pytest.raises(DatasetError, match="No questions"):
        load_cuad(empty)


def test_select_subset_is_reproducible_and_filters_categories(tmp_path):
    p = tmp_path / "x.json"
    squad(p)
    contracts, items = load_cuad(p)
    c1, i1 = select_subset(contracts, items, 1, seed=3)
    c2, i2 = select_subset(contracts, items, 1, seed=3)
    assert c1 == c2 and i1 == i2 and len(c1) == 1 and all(i.title == c1[0].title for i in i1)
    assert {c.title for seed in range(8) for c in select_subset(contracts, items, 1, seed=seed)[0]} == {"A_DISTRIBUTOR", "B_LICENSE"}      # seed matters
    _, only = select_subset(contracts, items, None, categories=["governing   LAW"])
    assert {i.category for i in only} == {"Governing Law"} and len(only) == 2
    with pytest.raises(DatasetError, match="Known categories"):
        select_subset(contracts, items, None, categories=["Not A Category"])
    assert select_subset(contracts, items, 50)[0] == contracts                                                  # asking for more than exist keeps all


def test_query_styles():
    assert build_query("Governing Law", "Which state", "category") == "Governing Law"
    assert build_query("Governing Law", "Which state", "cuad") == "Governing Law: Which state"
    assert build_query("Governing Law", "Which state", "plain") == PLAIN["governing law"]
    assert build_query("Some New Category", "what it is", "plain") == "Some New Category: what it is"      # unknown category falls back to CUAD's text
    assert build_query("  governing   law ", "", "plain") == PLAIN["governing law"]
    with pytest.raises(ValueError):
        build_query("x", "", "fancy")


def test_all_41_cuad_categories_have_a_plain_query():
    assert len(PLAIN) == 41 and all(len(q.split()) >= 3 for q in PLAIN.values())
