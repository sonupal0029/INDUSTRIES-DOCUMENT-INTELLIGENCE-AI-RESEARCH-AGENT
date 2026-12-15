import math

import pytest

from app.evaluation.metrics import (bootstrap_ci, chunk_matches, covered_golds, first_hit_rank, mean, overlap, percentile, tokens)

CLAUSE = "This Agreement shall be governed by and construed in accordance with the laws of the State of Delaware."


def test_tokens_ignore_case_and_punctuation():
    assert tokens("Net-30 days, Section 4.2!") == ["net", "30", "days", "section", "4", "2"]


def test_identical_text_overlaps_fully_and_unrelated_text_not_at_all():
    o = overlap(CLAUSE, CLAUSE)
    assert (o.answer_coverage, o.chunk_coverage) == (1.0, 1.0)
    o = overlap("Supplier shall deliver the products to the warehouse each Monday morning.", CLAUSE)
    assert o.answer_coverage == 0.0 and o.chunk_coverage == 0.0


def test_a_chunk_containing_the_whole_clause_plus_other_text_hits():
    chunk = "Payment is due in 30 days of receipt of invoice. " + CLAUSE + " Notices must be in writing and delivered by hand."
    o = overlap(chunk, CLAUSE)
    assert o.answer_coverage == 1.0 and o.chunk_coverage < 0.6
    assert chunk_matches(chunk, CLAUSE)


def test_a_chunk_that_is_part_of_a_long_answer_hits_even_if_it_holds_little_of_it():
    long_answer = " ".join(f"word{i} alpha{i} beta{i}" for i in range(200))        # a clause far longer than one chunk
    chunk = " ".join(f"word{i} alpha{i} beta{i}" for i in range(20, 40))
    o = overlap(chunk, long_answer)
    assert o.answer_coverage < 0.2 and o.chunk_coverage > 0.9
    assert chunk_matches(chunk, long_answer)


def test_a_chunk_with_only_a_few_shared_words_does_not_hit():
    assert not chunk_matches("governed by the laws of Mars and nothing else of interest to anyone reading this chunk today", CLAUSE)


def test_word_order_matters_not_just_vocabulary():
    shuffled = " ".join(reversed(tokens(CLAUSE)))
    assert not chunk_matches(shuffled, CLAUSE)          # same words, scrambled: a bag-of-words check would wrongly accept it


def test_short_answers_need_the_exact_word_sequence():
    assert chunk_matches("The laws of Delaware apply to this contract.", "Delaware")
    assert not chunk_matches("The laws of New York apply to this contract.", "Delaware")
    assert chunk_matches("Payment within 30 days of receipt.", "30 days")
    assert not chunk_matches("Payment within days of 30 receipt.", "30 days")


def test_empty_inputs_never_hit():
    assert not chunk_matches("", CLAUSE) and not chunk_matches(CLAUSE, "") and not chunk_matches("", "")


def test_first_hit_rank_is_one_based_and_none_when_missing():
    other = "Unrelated paragraph about delivery schedules and packaging requirements for the goods."
    assert first_hit_rank([other, other, CLAUSE], [CLAUSE]) == 3
    assert first_hit_rank([CLAUSE, other], [CLAUSE]) == 1
    assert first_hit_rank([other, other], [CLAUSE]) is None
    assert first_hit_rank([], [CLAUSE]) is None
    assert first_hit_rank([other, CLAUSE], ["nothing like this at all in any text here", CLAUSE]) == 2     # any gold counts


def test_covered_golds_counts_each_gold_once():
    g1, g2 = CLAUSE, "Either party may terminate this Agreement without cause upon thirty days prior written notice."
    other = "Unrelated paragraph about delivery schedules and packaging requirements for the goods."
    assert covered_golds([g1, g1, other], [g1, g2]) == 1
    assert covered_golds([g1, g2], [g1, g2]) == 2
    assert covered_golds([other], [g1, g2]) == 0


def test_bootstrap_ci_properties():
    assert bootstrap_ci([1.0] * 20) == (1.0, 1.0)
    assert all(math.isnan(x) for x in bootstrap_ci([]))
    vals = [1.0] * 30 + [0.0] * 70
    lo, hi = bootstrap_ci(vals)
    assert lo <= mean(vals) <= hi and 0.2 < lo < 0.3 < hi < 0.4
    assert bootstrap_ci(vals) == bootstrap_ci(vals)                                  # same seed, same answer
    lo_s, hi_s = bootstrap_ci([1.0] * 3 + [0.0] * 7)
    assert (hi_s - lo_s) > (hi - lo)                                                  # fewer items -> wider interval (the honest message)


def test_percentile_and_mean():
    assert percentile([1, 2, 3, 4, 5], 50) == 3 and percentile([10], 95) == 10 and percentile([0, 10], 50) == 5
    assert math.isnan(percentile([], 50)) and math.isnan(mean([]))
    assert mean([1, 2, 3]) == 2
