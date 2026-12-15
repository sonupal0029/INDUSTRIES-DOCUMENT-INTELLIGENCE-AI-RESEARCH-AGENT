"""Data shapes of a comparison. Every change carries the document, page and exact text of BOTH sides, so a person can check it."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

Priority = Literal["high", "medium", "low"]
Kind = Literal["modified", "added", "removed", "unchanged"]


class Clause(BaseModel):
    index: int                      # position in the document (reading order)
    page: int
    section: str | None = None
    text: str


class ClauseRef(BaseModel):
    page: int
    section: str | None = None
    text: str


class DiffOp(BaseModel):
    op: Literal["replace", "insert", "delete"]
    old: str = ""
    new: str = ""


class ValueChange(BaseModel):
    kind: Literal["number", "date"]
    unit: str | None = None         # days, months, %, ... (None for plain numbers)
    before: str
    after: str


class ClauseChange(BaseModel):
    kind: Kind
    topic: str                       # payment, termination, renewal, ... or "other"
    priority: Priority
    headline: str                    # one human-readable line
    a: ClauseRef | None = None       # the clause in document A (None when added)
    b: ClauseRef | None = None       # the clause in document B (None when removed)
    similarity: float | None = None  # only for matched clauses (1.0 = identical wording)
    diff: list[DiffOp] = Field(default_factory=list)
    value_changes: list[ValueChange] = Field(default_factory=list)
    flags: list[str] = Field(default_factory=list)      # negation_changed, obligation_strength_changed, section_changed


class FieldChange(BaseModel):
    field: str
    status: Literal["changed", "added", "removed", "unchanged"]
    before: str | None = None
    after: str | None = None
    page_a: int | None = None
    page_b: int | None = None
    evidence_a: str | None = None
    evidence_b: str | None = None


class DocInfo(BaseModel):
    document_id: str
    filename: str
    clauses: int
    doc_type: str | None = None


class ComparisonSummary(BaseModel):
    unchanged: int
    modified: int
    added: int
    removed: int
    high_priority: int
    unchanged_share_of_a: float      # unchanged clauses / all clauses in A


class ComparisonResult(BaseModel):
    a: DocInfo
    b: DocInfo
    summary: ComparisonSummary
    changes: list[ClauseChange]      # sorted: high priority first, then by position in A (unchanged only when requested)
    field_changes: list[FieldChange] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
