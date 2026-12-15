from app.document_processing.models import Chunk
from app.rag.bm25 import BM25Index
from app.rag.query import build_plan, coverage, valid_rewrite
from app.rag.retriever import deduplicate, Retrieved, rrf_fuse
from app.rag.text_utils import numbers_in, stem, terms
from app.vectorstore.base import SearchFilter


def chunk(i, text, doc="d1", ws="w1", page=1):
    return Chunk(chunk_id=f"c{i}", document_id=doc, workspace_id=ws, document_name=f"{doc}.pdf", chunk_index=i,
                 page_number=page, char_start=0, char_end=len(text), text=text)


# ---------------- text utils & query plan ----------------
def test_terms_keep_ids_split_compounds_and_drop_stopwords():
    t = terms("What is INV-1001 for the one-year terms?")
    assert "inv-1001" in t and "inv" in t and "year" in t and "one" in t and "term" in t and "what" not in t


def test_stem_is_light():
    assert [stem(x) for x in ["invoices", "days", "policies", "class", "pay"]] == ["invoice", "day", "policy", "class", "pay"]


def test_numbers_in():
    assert numbers_in("Pay 45 days, INV-1001, 59,000.00 on 14/02/2026 to Acme") == {"45", "inv-1001", "59,000.00", "14/02/2026"}


def test_synonyms_make_cancel_match_terminate():
    plan = build_plan("How do I cancel the contract?")
    assert any({"cancel", "terminate", "termination"} <= g for g in plan.groups)
    assert coverage(plan.groups, set(terms("Either party may terminate this Agreement"))) == 1.0


def test_coverage_partial_and_empty():
    plan = build_plan("payment terms days")
    assert 0 < coverage(plan.groups, {"pay"}) < 1 and coverage([], {"x"}) == 0.0


def test_document_hint_detected_from_name():
    known = {"id1": "vendor_agreement_2025.pdf", "id2": "vendor_agreement_2026.docx"}
    assert build_plan("what does vendor agreement 2026 say about payment", known_documents=known).document_hints == ["id2"]
    assert build_plan("payment terms", known_documents=known).document_hints == []


def test_valid_rewrite_guards():
    assert valid_rewrite("payment terms in the 2026 contract", "2026 contract payment terms")
    assert not valid_rewrite("payment terms in the 2026 contract", "payment terms")         # lost the number
    assert not valid_rewrite("q", "") and not valid_rewrite("q", "line one\nline two")
    assert not valid_rewrite("q", "x" * 2000)


# ---------------- BM25 ----------------
def test_bm25_finds_exact_identifier_and_ranks_rare_terms():
    idx = BM25Index()
    idx.add([chunk(1, "Invoice INV-1001 total due"), chunk(2, "General invoice terms apply"), chunk(3, "Leave policy text")])
    hits = idx.search(terms("INV-1001"), "w1")
    assert hits and hits[0][0].chunk_id == "c1"


def test_bm25_workspace_boundary_filters_and_removal():
    idx = BM25Index()
    idx.add([chunk(1, "payment within 45 days", doc="a", page=1), chunk(2, "payment within 30 days", doc="b", page=2),
             chunk(3, "payment within 45 days", doc="z", ws="w2")])
    q = terms("payment days")
    assert {c.document_id for c, _ in idx.search(q, "w1")} == {"a", "b"}
    assert [c.document_id for c, _ in idx.search(q, "w1", document_ids=("b",))] == ["b"]
    assert [c.document_id for c, _ in idx.search(q, "w1", page_min=2)] == ["b"]
    assert idx.search(q, "w3") == []
    idx.remove_document("w1", "a")
    assert idx.count("w1") == 1 and idx.count("w2") == 1


def test_bm25_readding_a_chunk_replaces_it():
    idx = BM25Index()
    idx.add([chunk(1, "old text about apples")])
    idx.add([chunk(1, "new text about oranges")])
    assert idx.count("w1") == 1 and idx.search(terms("apples"), "w1") == [] and idx.search(terms("oranges"), "w1")


# ---------------- fusion / dedupe ----------------
def test_rrf_rewards_items_ranked_well_in_both_lists():
    a, b, c = chunk(1, "a"), chunk(2, "b"), chunk(3, "c")
    fused = rrf_fuse([[a, b, c], [b, a]])
    assert fused["c2"] > fused["c3"] and fused["c1"] > fused["c3"] and abs(fused["c1"] - fused["c2"]) < 0.01


def test_deduplicate_drops_near_copies_keeps_best():
    same = "Either party may terminate this Agreement with sixty days written notice to the other party"
    hits = [Retrieved(chunk(1, same), 0.9), Retrieved(chunk(2, same + " ."), 0.8), Retrieved(chunk(3, "Totally different text about leave"), 0.5)]
    assert [h.chunk.chunk_id for h in deduplicate(hits)] == ["c1", "c3"]


# ---------------- end-to-end retrieval on the sample workspace ----------------
def test_payment_question_finds_the_payment_clause_first(space):
    res = space.w.retriever.retrieve("how many days to pay invoices", space.ws, known_documents=space.w.known(space.ws))
    top = res.hits[0]
    assert res.sufficient and top.chunk.document_name == "vendor_agreement_2025.pdf" and top.chunk.page_number == 2
    assert "45 days" in top.chunk.text and top.dense is not None and top.bm25 is not None


def test_synonym_query_cancel_contract_finds_termination_clause(space):
    res = space.w.retriever.retrieve("cancel the contract", space.ws, known_documents=space.w.known(space.ws))
    # Both contracts contain a termination clause, so both must be on top (their scores are nearly equal).
    top2 = res.hits[:2]
    assert res.sufficient and all("terminate" in h.chunk.text for h in top2)
    assert {h.chunk.document_name for h in top2} == {"vendor_agreement_2025.pdf", "vendor_agreement_2026.docx"}


def test_basic_dense_only_misses_what_hybrid_finds(space):
    """Documents the weakness of basic RAG with this lexical embedder (see Phase 5/6)."""
    basic = space.w.retriever.retrieve("cancel the contract", space.ws, mode="dense")
    assert basic.hits[0].chunk.section != "Termination"


def test_exact_identifier_question(space):
    res = space.w.retriever.retrieve("what is invoice INV-1001", space.ws)
    assert res.hits[0].chunk.document_name == "invoice_INV-1001.pdf" and res.sufficient


def test_unrelated_question_is_insufficient(space):
    for q in ["what is the capital of France", "zebra quantum chromodynamics", ""]:
        assert not space.w.retriever.retrieve(q, space.ws).sufficient


def test_other_workspace_data_never_returned(space):
    res = space.w.retriever.retrieve("suppliers within 90 days secret pricing", space.ws)
    assert all(h.chunk.workspace_id == "w1" for h in res.hits)
    assert not space.w.retriever.retrieve("suppliers within 90 days", "w3").hits


def test_document_name_in_question_scopes_the_search(space):
    res = space.w.retriever.retrieve("what does vendor_agreement_2026 say about payment days", space.ws,
                                     known_documents=space.w.known(space.ws))
    assert {h.chunk.document_name for h in res.hits} == {"vendor_agreement_2026.docx"}


def test_per_document_cap_gives_multi_document_coverage(space):
    res = space.w.retriever.retrieve("payment terms days invoices", space.ws, top_k=6, per_document_cap=1)
    names = [h.chunk.document_name for h in res.hits]
    assert len(names) == len(set(names)) and {"vendor_agreement_2025.pdf", "vendor_agreement_2026.docx"} <= set(names)


def test_filters_still_apply(space):
    res = space.w.retriever.retrieve("payment days", space.ws, flt=SearchFilter(doc_types=("invoice",)))
    assert all(h.chunk.doc_type == "invoice" for h in res.hits)


def test_workspace_required(space):
    import pytest

    with pytest.raises(ValueError):
        space.w.retriever.retrieve("anything", "")

# ---------------- license grant ranking regression ----------------
def test_license_grant_ranks_operative_grants_above_termination_and_survival():
    from app.rag.retriever import lexical_rerank

    query = "what licence is granted and to whom"
    plan = build_plan(query)

    clauses = [
        chunk(
            101,
            "Theravance hereby grants to GSK an exclusive license "
            "in the Field under the Theravance Patents."
        ),
        chunk(
            102,
            "All licenses granted hereunder relating to Terminated "
            "Collaboration Products shall terminate."
        ),
        chunk(
            103,
            "All licenses granted by Theravance to GSK under this "
            "Agreement shall survive termination."
        ),
        chunk(
            104,
            "GSK shall grant to Theravance the appropriate licenses "
            "in the Territory."
        ),
    ]

    candidates = [Retrieved(c, 0.0) for c in clauses]
    fused = {c.chunk_id: 1.0 for c in clauses}

    ranked = lexical_rerank(plan, candidates, fused)
    ranks = {hit.chunk.chunk_id: rank for rank, hit in enumerate(ranked, 1)}

    # Actual grants to a named party should outrank termination/survival references.
    assert ranks["c101"] < ranks["c102"]
    assert ranks["c101"] < ranks["c103"]

    # A grant in the reverse direction is still an operative grant.
    assert ranks["c104"] < ranks["c102"]
    assert ranks["c104"] < ranks["c103"]


# ---------------- evidence intent regression tests ----------------
def test_evidence_intent_rejects_unrelated_license_and_expiration():
    from app.rag.retriever import _evidence_matches_intent

    # An actual contractual license grant is relevant.
    assert _evidence_matches_intent(
        "what licence is granted and to whom",
        "Theravance hereby grants to GSK an exclusive license "
        "in the Field under the Theravance Patents."
    )

    # Regulatory licenses and permits are not contractual license grants.
    assert not _evidence_matches_intent(
        "what licence is granted and to whom",
        "Subcontractor shall obtain and maintain all licenses, "
        "permits or certificates required by applicable law."
    )

    # A reference to termination or survival is not the grant itself.
    assert not _evidence_matches_intent(
        "what licence is granted and to whom",
        "All licenses granted hereunder shall terminate upon "
        "termination of the collaboration."
    )

    # A post-termination reference to expiration is not the agreement's expiry.
    assert not _evidence_matches_intent(
        "when does this agreement expire",
        "The restrictions continue after expiration or earlier "
        "termination thereof."
    )

    # Actual agreement-term expiry remains relevant.
    assert _evidence_matches_intent(
        "when does this agreement expire",
        "The term of this Agreement shall expire on December 31, 2027."
    )

    # An agreement ending when a defined cooperation period expires is relevant.
    assert _evidence_matches_intent(
        "when does this agreement expire",
        "This Agreement shall terminate upon expiry of the Cooperation Period."
    )


def test_phase14b_legal_intent_category_guards():
    from app.rag.retriever import _evidence_matches_intent

    # Third-party beneficiary: explicit enforcement language is relevant.
    assert _evidence_matches_intent(
        "can anyone who is not a party enforce this agreement",
        "This Agreement is solely for the benefit of the parties hereto "
        "and is not enforceable by any other persons."
    )
    assert not _evidence_matches_intent(
        "can anyone who is not a party enforce this agreement",
        "The Receiving Party shall maintain all Confidential Information "
        "in confidence and shall not disclose it to any Third Party."
    )

    # Warranty duration: require a duration, not merely a disclaimer.
    assert _evidence_matches_intent(
        "how long does the warranty last",
        "Supplier warrants the products for a period of twelve months "
        "following delivery."
    )
    assert not _evidence_matches_intent(
        "how long does the warranty last",
        "Neither party makes any representations or warranties, "
        "express or implied."
    )

    # Termination for convenience: require termination without cause.
    assert _evidence_matches_intent(
        "can a party terminate this agreement without cause by giving notice",
        "Either party may terminate this Agreement without cause "
        "upon thirty days written notice."
    )
    assert not _evidence_matches_intent(
        "can a party terminate this agreement without cause by giving notice",
        "A party may terminate this Agreement following a material breach "
        "if the breach is not cured within thirty days after written notice."
    )

    # Post-termination services: require an express post-term service duty.
    assert _evidence_matches_intent(
        "services or support the parties must provide after termination",
        "Following termination, Supplier shall provide transition services "
        "and reasonable technical support for ninety days."
    )
    assert not _evidence_matches_intent(
        "services or support the parties must provide after termination",
        "During the Term, Supplier shall provide maintenance services "
        "and technical support."
    )

    # Renewal: a reference to renewal terms alone is not automatic renewal.
    assert _evidence_matches_intent(
        "does the agreement renew automatically and for how long",
        "This Agreement shall automatically renew for successive "
        "one-year periods unless either party gives notice."
    )
    assert not _evidence_matches_intent(
        "does the agreement renew automatically and for how long",
        "During the Term and any renewal terms of the Agreement, "
        "Customer shall comply with the non-solicitation obligations."
    )

    # Effective date: require commencement of the agreement itself.
    assert _evidence_matches_intent(
        "what is the effective date when this agreement takes effect",
        "This Agreement shall become effective on the date of the last "
        "signature below."
    )
    assert not _evidence_matches_intent(
        "what is the effective date when this agreement takes effect",
        "The Board shall increase its size, effective as of its next meeting."
    )
