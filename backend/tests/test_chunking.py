import pytest

from app.document_processing.chunking import (ChunkingConfig, chunk_document, count_tokens, is_heading,
                                              recursive_spans, sections, token_spans)
from app.document_processing.models import ExtractedDocument, PageContent

LONG = " ".join(f"Sentence number {i} talks about payment and delivery." for i in range(60))


def doc(*texts):
    return ExtractedDocument(pages=[PageContent(page_number=i, text=t) for i, t in enumerate(texts, 1)])


def run(d, strategy="recursive", size=200, overlap=40):
    return chunk_document(d, document_id="d1", workspace_id="w1", document_name="a.pdf",
                          config=ChunkingConfig(strategy, size, overlap))


# ---------- config ----------
@pytest.mark.parametrize("args", [("bogus", 100, 10), ("recursive", 0, 0), ("recursive", 100, 100), ("recursive", 100, -1)])
def test_invalid_config_rejected(args):
    with pytest.raises(ValueError):
        ChunkingConfig(*args)


def test_fingerprint_changes_with_any_setting():
    base = ChunkingConfig("recursive", 200, 40).fingerprint
    assert base != ChunkingConfig("recursive", 300, 40).fingerprint != ChunkingConfig("token", 200, 40).fingerprint


# ---------- recursive ----------
def test_chunks_respect_size_and_cover_all_text():
    chunks = run(doc(LONG), "recursive", 200, 40)
    assert len(chunks) > 3 and all(len(c.text) <= 200 for c in chunks)
    covered = set()
    for c in chunks:
        covered.update(range(c.char_start, c.char_end))
    assert all(i in covered for i, ch in enumerate(LONG) if not ch.isspace())


def test_chunk_text_is_exact_slice_of_page_with_offsets():
    for strategy in ("recursive", "token", "structure"):
        for c in run(doc(LONG), strategy, 200 if strategy != "token" else 20, 40 if strategy != "token" else 5):
            assert LONG[c.char_start:c.char_end] == c.text


def test_overlap_means_consecutive_chunks_share_text():
    chunks = run(doc(LONG), "recursive", 200, 60)
    assert any(a.char_end > b.char_start for a, b in zip(chunks, chunks[1:]))


def test_no_overlap_when_zero():
    chunks = run(doc(LONG), "recursive", 200, 0)
    assert all(a.char_end <= b.char_start for a, b in zip(chunks, chunks[1:]))


def test_no_chunk_is_a_duplicate_tail_of_the_previous_one():
    chunks = run(doc(LONG), "recursive", 200, 60)
    for a, b in zip(chunks, chunks[1:]):
        assert not (b.char_start >= a.char_start and b.char_end <= a.char_end)


def test_giant_word_without_spaces_is_hard_cut():
    chunks = run(doc("x" * 1000), "recursive", 100, 10)
    assert len(chunks) >= 10 and all(len(c.text) <= 100 for c in chunks)


def test_short_page_is_one_chunk_and_empty_page_is_skipped():
    chunks = run(doc("Short text.", "   ", "Page three."), "recursive", 500, 50)
    assert [(c.page_number, c.text) for c in chunks] == [(1, "Short text."), (3, "Page three.")]


# ---------- provenance / ids ----------
def test_chunks_keep_their_own_page_numbers_and_metadata():
    chunks = run(doc(LONG, LONG), "recursive", 300, 30)
    assert {c.page_number for c in chunks} == {1, 2}
    assert all(c.document_id == "d1" and c.workspace_id == "w1" and c.document_name == "a.pdf" for c in chunks)
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))
    assert all(c.token_count == count_tokens(c.text) and c.config_fingerprint == "recursive:300:30" for c in chunks)


def test_ids_deterministic_and_change_with_config():
    a = [c.chunk_id for c in run(doc(LONG), "recursive", 200, 40)]
    assert a == [c.chunk_id for c in run(doc(LONG), "recursive", 200, 40)]
    assert set(a).isdisjoint(c.chunk_id for c in run(doc(LONG), "recursive", 250, 40))
    assert len(set(a)) == len(a)


# ---------- token ----------
def test_token_strategy_counts_words():
    chunks = run(doc(LONG), "token", 20, 5)
    assert all(c.token_count <= 20 for c in chunks) and chunks[0].token_count == 20


def test_token_spans_overlap_in_words():
    spans = token_spans("a b c d e f g h", 0, 15, 4, 2)
    words = ["a b c d", "c d e f", "e f g h"]
    assert ["a b c d e f g h"[s:e] for s, e in spans] == words


# ---------- structure ----------
@pytest.mark.parametrize("line,expected", [
    ("# Vendor Agreement", True), ("PAYMENT TERMS", True), ("Payment Terms", True), ("2. Termination", True),
    ("Section 4 Fees", True), ("Employees receive 18 days of paid leave.", False),
    ("Effective Date: 1 January 2025.", False), ("Support plan 2 20,000.00", False), ("", False),
])
def test_heading_detection(line, expected):
    assert is_heading(line) is expected


def test_sections_start_at_headings():
    text = "Intro line here is long enough.\nPayment Terms\nPay within 45 days of receipt.\nTermination\nGive 60 days notice."
    secs = sections(text)
    assert [t for t, _ in secs] == [None, "Payment Terms", "Termination"]
    assert text[secs[1][1][0]:secs[1][1][1]].startswith("Payment Terms")


def test_structure_chunks_carry_section_and_never_mix_sections():
    page = ("Payment Terms\nNorthwind Ltd shall pay all invoices within 45 days of receipt.\n"
            "Termination\nEither party may terminate this Agreement with 60 days written notice.")
    chunks = run(doc(page), "structure", 900, 100)
    assert [c.section for c in chunks] == ["Payment Terms", "Termination"]
    assert "terminate" not in chunks[0].text and "45 days" not in chunks[1].text


def test_embedding_text_adds_document_and_section_context():
    c = run(doc("Payment Terms\nPay within 45 days."), "structure", 900, 100)[0]
    assert c.embedding_text.startswith("a.pdf > Payment Terms\n") and c.text in c.embedding_text


def test_recursive_spans_directly():
    spans = recursive_spans("aaa bbb ccc ddd", 0, 15, 8, 0)
    assert [("aaa bbb ccc ddd")[s:e].strip() for s, e in spans] == ["aaa bbb", "ccc ddd"]
