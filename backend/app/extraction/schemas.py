"""Pydantic schemas for everything Phase 4 produces.

Every extracted value carries its confidence, page and the exact text it came from
(`evidence`), so a person can verify it and later phases can cite it.
"""
from __future__ import annotations

from pydantic import BaseModel, Field


class ExtractedField(BaseModel):
    value: str | float | int | bool | None = None
    confidence: float = Field(ge=0.0, le=1.0)
    page: int | None = None
    evidence: str | None = None
    method: str = "rule"                       # "label", "pattern", "heuristic", "table"
    attributes: dict = Field(default_factory=dict)


class Entity(BaseModel):
    text: str
    label: str                                  # PERSON, ORG, LOCATION, DATE, MONEY, EMAIL, PHONE, INVOICE_ID, CONTRACT_ID
    page: int
    start: int                                  # character offsets inside that page's text
    end: int
    normalized: str | float | None = None       # ISO date, numeric amount, lower-cased email...
    currency: str | None = None
    confidence: float = Field(ge=0.0, le=1.0)
    method: str = "regex"


class LineItem(BaseModel):
    description: str
    quantity: float | None = None
    unit_price: float | None = None
    amount: float | None = None
    page: int | None = None
    confidence: float = 0.8


class InvoiceExtraction(BaseModel):
    invoice_number: ExtractedField | None = None
    vendor: ExtractedField | None = None
    customer: ExtractedField | None = None
    invoice_date: ExtractedField | None = None
    due_date: ExtractedField | None = None
    subtotal: ExtractedField | None = None
    tax_amount: ExtractedField | None = None
    total_amount: ExtractedField | None = None
    currency: ExtractedField | None = None
    payment_status: ExtractedField | None = None
    line_items: list[LineItem] = Field(default_factory=list)
    missing_fields: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class ContractExtraction(BaseModel):
    parties: list[ExtractedField] = Field(default_factory=list)
    effective_date: ExtractedField | None = None
    expiration_date: ExtractedField | None = None
    term: ExtractedField | None = None
    payment_terms: list[ExtractedField] = Field(default_factory=list)      # attributes["days"] when stated
    termination_clauses: list[ExtractedField] = Field(default_factory=list)
    renewal_clauses: list[ExtractedField] = Field(default_factory=list)
    obligations: list[ExtractedField] = Field(default_factory=list)
    missing_fields: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class Classification(BaseModel):
    label: str
    confidence: float
    scores: dict[str, float]


class DocumentAnalysis(BaseModel):
    classification: Classification
    keywords: list[tuple[str, float]]
    entities: list[Entity]
    invoice: InvoiceExtraction | None = None
    contract: ContractExtraction | None = None
