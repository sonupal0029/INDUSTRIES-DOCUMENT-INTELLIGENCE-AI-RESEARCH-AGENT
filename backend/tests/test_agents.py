import pytest

from app.agents.executor import END, GraphSpec, Route, next_node, run_graph, traced
from app.agents.router import classify_intent, resolve_documents, strip_document_names
from app.agents.verifier import is_negated, negation_conflict, number_context_caveat, question_number_caveat, verify_draft
from app.agents.workflow import build_langgraph
from app.core.config import Settings
from app.core.errors import AppError, DependencyMissing
from app.embeddings.providers import HashingEmbedder
from app.rag.context import NOT_FOUND
from app.services.container import build_services
from app.vectorstore.memory_store import InMemoryVectorStore
from tests.conftest import POLICY, run
from tests.helpers import make_docx, make_text_pdf
from tests.sample_builders import CONTRACT_2025, CONTRACT_2026, make_invoice_pdf
from tests.test_rag_citations_pipeline import FakeLLM


# ------------------------------------------------------------------ router
@pytest.mark.parametrize("q,intent", [
    ("How can the contract be cancelled?", "qa"),
    ("what is the total number of employees", "qa"),                    # 'total' without invoice context is a normal question
    ("Compare the 2025 and 2026 agreements", "compare"),
    ("What are the differences between the two contracts", "compare"),
    ("Summarize the vendor agreement", "summarize"),
    ("give me an overview of the leave policy", "summarize"),
    ("What is the total on invoice INV-1001?", "extract"),
    ("What is the subtotal on invoice INV-1001?", "extract"),
    ("extract key terms from the contract", "extract"),
    ("Who are the parties?", "extract"),
    ("Generate a report on vendor risk", "report"),
])
def test_intent_classification(q, intent):
    assert classify_intent(q) == intent


KNOWN = {"d1": "vendor_agreement_2025.pdf", "d2": "vendor_agreement_2026.docx", "d3": "invoice_INV-1001.pdf", "d4": "leave_policy.txt"}


def test_resolve_documents_by_name_or_id():
    assert resolve_documents("what does vendor agreement 2025 say about notice", KNOWN) == ["d1"]
    assert resolve_documents("total on INV-1001", KNOWN) == ["d3"]
    assert resolve_documents("how many days of leave_policy", KNOWN) == ["d4"]
    assert resolve_documents("how many days to pay", KNOWN) == []


def test_strip_document_names_keeps_the_real_question():
    assert strip_document_names("How can vendor_agreement_2025 be cancelled?", KNOWN, ["d1"]) == "How can be cancelled?"
    assert strip_document_names("What is the total on invoice INV-1001?", KNOWN, ["d3"]).startswith("What is the total on")
    assert strip_document_names("anything", KNOWN, []) == "anything"


# ------------------------------------------------------------------ verifier
def test_negation_detection():
    assert is_negated("Payment shall not exceed 5 days") and is_negated("it isn't allowed") and not is_negated("Payment is due in 5 days")


def test_negation_flip_is_caught_where_the_lexical_check_misses():
    src = "Northwind Ltd shall pay all invoices within 45 days of receipt."
    assert negation_conflict("Northwind Ltd shall not pay all invoices within 45 days of receipt", src)
    assert not negation_conflict("Northwind Ltd shall pay all invoices within 45 days of receipt", src)
    both = "The vendor shall not disclose confidential information to any third party."
    assert not negation_conflict("The vendor must not disclose confidential information to third parties", both)


def test_verify_draft_removes_only_conflicting_sentences():
    cited = [("S1", "Northwind Ltd shall pay all invoices within 45 days of receipt. Interest is not charged on late invoices.")]
    out = verify_draft("how many days to pay invoices",
                       "Northwind Ltd shall not pay all invoices within 45 days of receipt [S1]. Interest is not charged on late invoices [S1].", cited)
    assert len(out["removed"]) == 1 and "Interest is not charged" in out["answer"] and "shall not pay" not in out["answer"]
    only = verify_draft("q", "Northwind Ltd shall not pay all invoices within 45 days of receipt [S1].", cited[:1])
    assert only["answer"] == NOT_FOUND


def test_question_number_must_exist_in_sources():
    assert question_number_caveat("paid within 90 days", ["pay within 45 days"]) and "90" in question_number_caveat("paid within 90 days", ["pay within 45 days"])
    assert question_number_caveat("paid within 45 days", ["pay within 45 days"]) is None
    assert question_number_caveat("how are invoices paid", ["anything"]) is None


def test_number_in_an_unrelated_sentence_gets_a_caveat():
    off = "Either party may terminate this Agreement with 90 days written notice [S1]."
    assert number_context_caveat("Which suppliers are paid within 90 days?", off) is not None
    ok = "Northwind Ltd shall pay all invoices within 90 days of receipt [S1]."
    assert number_context_caveat("Which suppliers are paid within 90 days?", ok) is None


# ------------------------------------------------------------------ executor
def spec_of(**fns):
    return GraphSpec("a", {k: traced(k, v) for k, v in fns.items()}, {})


def test_run_graph_follows_edges_appends_and_records_trace():
    async def a(s): return {"x": 1, "warnings": ["from a"], "_note": "hello"}
    async def b(s): return {"y": s["x"] + 1, "warnings": ["from b"]}
    async def finalize(s): return {"result": "done"}
    spec = spec_of(a=a, b=b, finalize=finalize)
    spec.edges = {"a": "b", "b": "finalize", "finalize": END}
    out = run(run_graph(spec, {"warnings": [], "trace": []}))
    assert out["y"] == 2 and out["result"] == "done" and out["warnings"] == ["from a", "from b"]
    assert [t["node"] for t in out["trace"]] == ["a", "b", "finalize"] and out["trace"][0]["note"] == "hello"


def test_loop_is_stopped_by_the_step_limit():
    async def a(s): return {}
    async def finalize(s): return {"result": "stopped"}
    spec = spec_of(a=a, finalize=finalize)
    spec.edges = {"a": "a", "finalize": END}                 # a -> a forever
    out = run(run_graph(spec, {"warnings": [], "trace": []}, max_steps=5))
    assert out["result"] == "stopped" and "step limit" in out["error"] and len(out["trace"]) <= 6


def test_a_crashing_agent_becomes_a_safe_error_not_an_exception():
    async def a(s): raise RuntimeError("secret path /etc/passwd")
    async def finalize(s): return {"result": s.get("error")}
    spec = spec_of(a=a, finalize=finalize)
    spec.edges = {"a": "finalize", "finalize": END}
    out = run(run_graph(spec, {"warnings": [], "trace": []}))
    assert out["result"] == "An internal step failed." and "secret" not in str(out)
    async def b(s): raise AppError("Friendly message")
    spec2 = spec_of(a=b, finalize=finalize)
    spec2.edges = {"a": "finalize", "finalize": END}
    assert run(run_graph(spec2, {"warnings": [], "trace": []}))["result"] == "Friendly message"


def test_route_to_unknown_node_is_a_programming_error():
    async def a(s): return {}
    spec = spec_of(a=a)
    spec.edges = {"a": Route(lambda s: "nowhere", ("nowhere",))}
    with pytest.raises(ValueError, match="unknown node"):
        next_node(spec, "a", {})


# ------------------------------------------------------------------ end to end
def make(llm=None):
    s = build_services(Settings(ocr_enabled=False), store=InMemoryVectorStore(), embedder=HashingEmbedder(1024), llm=llm, use_llm_from_settings=False)
    s.upload("w1", "vendor_agreement_2025.pdf", make_text_pdf(CONTRACT_2025))
    s.upload("w1", "vendor_agreement_2026.docx", make_docx(CONTRACT_2026, heading="Vendor Agreement 2026"))
    s.upload("w1", "invoice_INV-1001.pdf", make_invoice_pdf())
    s.upload("w1", "leave_policy.docx", make_docx(POLICY))
    s.upload("w2", "other.docx", make_docx(["Secret", "Other company pays suppliers within 90 days."]))
    return s


@pytest.fixture(scope="module")
def svc():
    return make()


def agent(svc, q, ws="w1", **kw):
    return run(svc.run_agent(ws, q, **kw))


def nodes(r):
    return [t["node"] for t in r.trace]


def test_invoice_total_is_extracted_with_page_and_evidence(svc):
    r = agent(svc, "What is the total on invoice INV-1001?")
    assert r.intent == "extract" and r.mode == "extraction" and r.found and nodes(r) == ["router", "extract"]
    assert "59000" in r.answer and r.citations[0].page == 1 and r.citations[0].document_name == "invoice_INV-1001.pdf"
    assert "Total" in r.citations[0].excerpt and r.data["invoice_INV-1001.pdf"]["total_amount"][0]["value"] == 59000.0
    assert "Invoice Number" not in r.answer                           # the invoice id identifies the document, it is not a second question


def test_contract_fields_are_extracted_with_pages(svc):
    r = agent(svc, "Who are the parties and what are the payment terms in vendor agreement 2025?")
    assert r.mode == "extraction" and "ABC Technologies" in r.answer and "45 days" in r.answer
    assert {c.page for c in r.citations} == {1, 2}


def test_missing_field_is_reported_not_invented(svc):
    r = agent(svc, "extract key terms from vendor_agreement_2026")
    assert "could not be found" in r.answer and r.found


def test_qa_goes_router_qa_verify_with_citations(svc):
    r = agent(svc, "How many days to pay invoices?")
    assert r.intent == "qa" and r.found and nodes(r) == ["router", "qa", "verify"] and r.attempts == 1
    assert any(c.document_name == "vendor_agreement_2025.pdf" and c.page == 2 for c in r.citations)


def test_unanswerable_question_is_not_found(svc):
    r = agent(svc, "What is the capital of France?")
    assert not r.found and r.answer == NOT_FOUND and r.citations == []


def test_inflected_cancel_word_finds_the_termination_clause(svc):
    r = agent(svc, "How can vendor_agreement_2025 be cancelled?")
    assert r.found and "60 days written notice" in r.answer and r.caveats == []     # no spurious caveat from the file name's '2025'
    assert [c.document_name for c in r.citations] == ["vendor_agreement_2025.pdf"]


def test_number_in_unrelated_passage_is_flagged(svc):
    r = agent(svc, "Which suppliers are paid within 90 days?")
    assert r.caveats and "90" in r.caveats[0]


def test_retry_drops_a_guessed_filter_and_says_so(svc):
    r = agent(svc, "What does the leave policy say about invoices?")
    assert r.attempts == 2 and nodes(r) == ["router", "qa", "verify", "retry", "qa", "verify"]
    assert any("other documents" in c for c in r.caveats)             # honest: the answer is not from the leave policy


def test_explicit_document_filter_is_never_widened(svc):
    leave = next(d for d in svc.list_documents("w1") if d.filename == "leave_policy.docx")
    # a question the leave policy cannot answer: with a GUESSED filter this would trigger a retry (see the test above)
    r = agent(svc, "what are the invoice payment days", document_ids=[leave.document_id])
    assert all(c.document_name == "leave_policy.docx" for c in r.citations)
    r = agent(svc, "which suppliers must pay invoices within 45 days of receipt", document_ids=[leave.document_id])
    assert not r.found and r.attempts == 1 and "retry" not in nodes(r) and r.caveats == []


def test_compare_is_implemented_and_report_requests_need_document_selection(svc):
    # Phase 10: document comparison is implemented.
    comparison = agent(svc, "Compare the 2025 and 2026 agreements")

    assert comparison.intent == "compare"
    assert comparison.mode == "comparison"
    assert comparison.found
    assert "vendor_agreement_2025.pdf (A)" in comparison.answer
    assert "vendor_agreement_2026.docx (B)" in comparison.answer
    assert "comparison" in comparison.data

    # Phase 11: report generation requires identifiable documents.
    report = agent(svc, "Generate a report on vendor risk")

    assert report.intent == "report"
    assert report.mode == "needs_input"
    assert not report.found
    assert "Which document" in report.answer

def test_extractive_summary_is_labelled(svc):
    r = agent(svc, "Summarize the vendor agreement 2026")
    assert r.intent == "summarize" and r.mode == "summary" and r.found and any("No LLM" in w for w in r.warnings)
    assert r.citations[0].document_name == "vendor_agreement_2026.docx"


def test_llm_summary_is_verified_and_hallucinations_removed():
    s = make(FakeLLM("This Agreement is made between ABC Technologies and Northwind Ltd [S1]. The vendor must pay a 10 percent penalty [S1]."))
    r = agent(s, "Summarize vendor agreement 2026")
    assert r.mode == "llm" and "ABC Technologies" in r.answer and "penalty" not in r.answer and any("removed" in w for w in r.warnings)


def test_verification_agent_removes_an_llm_negation_flip():
    flipped = FakeLLM("Northwind Ltd shall not pay all invoices within 45 days of receipt [S1].")
    r = agent(make(flipped), "how many days to pay invoices")
    assert r.mode == "llm" and not r.found and r.answer == NOT_FOUND
    assert any("negation" in w for w in r.warnings)
    honest = FakeLLM("Northwind Ltd shall pay all invoices within 45 days of receipt [S1].")
    assert agent(make(honest), "how many days to pay invoices").found


def test_agents_never_cross_workspaces(svc):
    r = agent(svc, "which suppliers pay within 90 days of the secret pricing", ws="w3")
    assert not r.found and r.citations == []
    assert all(c.document_name != "other.docx" for c in agent(svc, "which suppliers are paid within 90 days").citations)


def test_empty_question_is_rejected(svc):
    with pytest.raises(AppError):
        agent(svc, "   ")


def test_langgraph_missing_gives_a_clear_error():
    try:
        import langgraph  # noqa: F401
        pytest.skip("LangGraph is installed; see test_langgraph_parity.py")
    except ImportError:
        with pytest.raises(DependencyMissing, match="pip install langgraph"):
            build_langgraph(make().agent.spec)
