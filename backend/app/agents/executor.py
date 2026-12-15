"""A tiny graph executor + the shared graph description.

`GraphSpec` describes the workflow once (nodes + which node comes next). It can be run by
  * run_graph()  - our own ~25-line loop (this is what the tests exercise), or
  * build_langgraph() in workflow.py - the SAME nodes and the SAME routing functions on LangGraph.
So the behaviour is tested here; only the LangGraph wiring itself needs to be verified on a machine that has LangGraph.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Awaitable, Callable

from app.agents.state import APPEND_KEYS
from app.core.errors import AppError

log = logging.getLogger(__name__)
END = "__end__"
NodeFn = Callable[[dict], Awaitable[dict]]


@dataclass
class Route:
    """A conditional edge: `fn(state)` returns the name of the next node (must be one of `targets`)."""
    fn: Callable[[dict], str]
    targets: tuple[str, ...]


@dataclass
class GraphSpec:
    entry: str
    nodes: dict[str, NodeFn]
    edges: dict[str, "str | Route"] = field(default_factory=dict)

    def targets(self, name: str) -> tuple[str, ...]:
        e = self.edges[name]
        t = e.targets if isinstance(e, Route) else (e,)
        return tuple(dict.fromkeys(t + ("finalize",)))     # any node may divert to finalize after an error


def next_node(spec: GraphSpec, name: str, state: dict) -> str:
    if name == "finalize":
        return END
    if state.get("error"):
        return "finalize"                                  # a failed step ends the work: finalize explains what happened
    e = spec.edges[name]
    nxt = e.fn(state) if isinstance(e, Route) else e
    if nxt != END and nxt not in spec.nodes:
        raise ValueError(f"Route from '{name}' returned unknown node '{nxt}'")
    return nxt


def traced(name: str, fn: NodeFn) -> NodeFn:
    """Wrap an agent: time it, record it in `trace`, and turn any exception into an `error` state instead of a crash."""
    async def wrapper(state: dict) -> dict:
        started = time.perf_counter()
        try:
            update = dict(await fn(state))
            note = update.pop("_note", None)
            entry = {"node": name, "ms": round((time.perf_counter() - started) * 1000, 1)}
            if note:
                entry["note"] = note
            update["trace"] = [entry]
            return update
        except AppError as exc:
            msg = exc.message
        except Exception:                                  # a bug must not leak details to the user; the log has them
            log.exception("agent '%s' failed", name)
            msg = "An internal step failed."
        return {"error": msg, "warnings": [f"{name} failed: {msg}"],
                "trace": [{"node": name, "ms": round((time.perf_counter() - started) * 1000, 1), "error": msg}]}

    return wrapper


def apply_update(state: dict, update: dict) -> None:
    for k, v in update.items():
        state[k] = list(state.get(k, [])) + list(v) if k in APPEND_KEYS else v


async def run_graph(spec: GraphSpec, state: dict, max_steps: int = 12) -> dict:
    node, steps = spec.entry, 0
    while node != END:
        steps += 1
        if steps > max_steps and node != "finalize":       # protects against loops
            state["error"] = "The workflow did not finish within its step limit."
            node = "finalize"
        apply_update(state, await spec.nodes[node](state))
        node = next_node(spec, node, state)
    return state
