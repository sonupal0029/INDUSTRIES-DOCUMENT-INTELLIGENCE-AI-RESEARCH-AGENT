"""Runs the SAME workflow on LangGraph and on the built-in executor and requires identical results.
Needs `pip install langgraph`. SKIPPED when it is missing. Written without being run (LangGraph was not installable
in the authoring sandbox), so the first run on your machine is its first run."""
import pytest

pytest.importorskip("langgraph")

from tests.conftest import run  # noqa: E402
from tests.test_agents import make  # noqa: E402

QUESTIONS = ["What is the total on invoice INV-1001?", "How can vendor_agreement_2025 be cancelled?", "What does the leave policy say about invoices?",
             "What is the capital of France?", "Compare the 2025 and 2026 agreements", "Summarize the vendor agreement 2026"]


def test_langgraph_matches_builtin_engine():
    svc = make()
    for q in QUESTIONS:
        builtin = run(svc.agent.run("w1", q))
        svc.agent.engine = "langgraph"
        try:
            lg = run(svc.agent.run("w1", q))
        finally:
            svc.agent.engine = "builtin"
        assert (lg.answer, lg.found, lg.mode, lg.attempts, lg.caveats) == (builtin.answer, builtin.found, builtin.mode, builtin.attempts, builtin.caveats), q
        assert [t["node"] for t in lg.trace] == [t["node"] for t in builtin.trace], q
