"""Assemble the agents into a graph and run it (own executor by default, LangGraph optionally)."""
from __future__ import annotations

from app.agents.executor import END, GraphSpec, Route, next_node, run_graph, traced
from app.agents.nodes import build_nodes
from app.agents.state import AgentResult, AgentState
from app.core.errors import DependencyMissing

INTENT_TARGETS = ("qa", "extract", "summarize", "compare", "report")


def after_verify(state: dict) -> str:
    """Retry once with all documents if a document filter that WE guessed from the question found nothing."""
    if not state["draft"]["found"] and state.get("inferred_filter") and state.get("attempts", 1) < 2:
        return "retry"
    return "finalize"


def build_spec(svc) -> GraphSpec:
    nodes = {name: traced(name, fn) for name, fn in build_nodes(svc).items()}
    edges = {
        "router": Route(lambda s: s["intent"] if s["intent"] in INTENT_TARGETS else "qa", INTENT_TARGETS),
        "qa": "verify",
        "verify": Route(after_verify, ("retry", "finalize")),
        "retry": "qa",
        "extract": "finalize", "summarize": "finalize", "compare": "finalize", "report": "finalize",
        "finalize": END,
    }
    return GraphSpec(entry="router", nodes=nodes, edges=edges)


def build_langgraph(spec: GraphSpec):
    """The same graph on LangGraph. NOT executed in the authoring sandbox (LangGraph could not be installed there).
    Note: LangGraph forbids a node name that equals a state key; none of ours do."""
    try:
        from langgraph.graph import END as LG_END, StateGraph
    except ImportError as exc:
        raise DependencyMissing("LangGraph is not installed. Run: pip install langgraph") from exc
    g = StateGraph(AgentState)
    for name, fn in spec.nodes.items():
        g.add_node(name, fn)
    g.set_entry_point(spec.entry)
    for name in spec.nodes:
        if name == "finalize":
            g.add_edge("finalize", LG_END)
        else:
            g.add_conditional_edges(name, lambda s, n=name: next_node(spec, n, s), {t: t for t in spec.targets(name)})
    return g.compile()


class AgentWorkflow:
    def __init__(self, svc, engine: str = "builtin", max_steps: int = 12):
        self.svc, self.engine, self.max_steps = svc, engine, max_steps
        self.spec = build_spec(svc)
        self._compiled = None

    async def run(self, workspace_id: str, question: str, document_ids=None, history=None) -> AgentResult:
        question = self.svc.check_question(question)
        state = {"question": question, "workspace_id": workspace_id, "document_ids": document_ids or None,
                 "history": history or [], "warnings": [], "trace": [], "caveats": []}
        if self.engine == "langgraph":
            if self._compiled is None:
                self._compiled = build_langgraph(self.spec)
            state = await self._compiled.ainvoke(state, {"recursion_limit": self.max_steps * 2 + 5})
        else:
            state = await run_graph(self.spec, state, self.max_steps)
        return state["result"]
