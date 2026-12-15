"""State shared by all agents, and the result returned to the caller.

Each agent (node) reads the state and returns a PARTIAL update (a dict with only the keys it changes).
Two keys, `warnings` and `trace`, are APPENDED to instead of replaced; the `Annotated[..., operator.add]`
marks that for LangGraph, and our own executor applies the same rule (APPEND_KEYS).
"""
from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict

from pydantic import BaseModel, Field

APPEND_KEYS = ("warnings", "trace", "caveats")


class AgentState(TypedDict, total=False):
    # inputs
    question: str
    workspace_id: str
    document_ids: list[str] | None        # explicit filter chosen by the user (always respected)
    history: list[dict]
    # decisions
    intent: str                           # qa | extract | summarize | compare | report
    search_question: str                  # the question with document names removed (used for searching)
    targets: list[str]                    # documents the question names (inferred from its text)
    inferred_filter: bool                 # True when `targets` was guessed from the question (so a retry may drop it)
    attempts: int
    # work products
    rag: Any                              # the RagAnswer of the qa agent
    draft: dict                           # the answer being built (answer, found, mode, citations, data)
    caveats: Annotated[list[str], operator.add]    # things the reader must know; appended to, like warnings
    error: str
    result: Any                           # the final AgentResult
    # appended to (never overwritten): warnings, trace, caveats
    warnings: Annotated[list[str], operator.add]
    trace: Annotated[list[dict], operator.add]


class AgentCitation(BaseModel):
    label: str
    document_name: str
    page: int | None = None
    section: str | None = None
    excerpt: str
    chunk_id: str | None = None


class AgentResult(BaseModel):
    question: str
    intent: str
    answer: str
    found: bool
    mode: str                              # llm | extractive | extraction | summary | unavailable
    citations: list[AgentCitation] = Field(default_factory=list)
    caveats: list[str] = Field(default_factory=list)     # things the reader should know (e.g. a number in the question is absent from the sources)
    warnings: list[str] = Field(default_factory=list)
    data: dict | None = None                # structured values for extraction answers
    attempts: int = 1
    trace: list[dict] = Field(default_factory=list)      # which agents ran, in order, and how long each took
