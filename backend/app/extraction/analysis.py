"""One call that runs the whole Phase 4 toolbox on an extracted document."""
from __future__ import annotations

from functools import lru_cache

from app.document_processing.models import ExtractedDocument
from app.extraction.classifier import DocumentClassifier
from app.extraction.contract import extract_contract
from app.extraction.entities import extract_entities
from app.extraction.invoice import extract_invoice
from app.extraction.keywords import document_keywords
from app.extraction.schemas import DocumentAnalysis


@lru_cache(maxsize=1)
def get_classifier() -> DocumentClassifier:
    return DocumentClassifier()


def analyze_document(doc: ExtractedDocument, *, use_hf_ner: bool = False, dayfirst: bool = True) -> DocumentAnalysis:
    classification = get_classifier().predict(doc.full_text)
    entities = extract_entities(doc.pages, dayfirst=dayfirst)
    if use_hf_ner:
        from app.extraction.hf_ner import hf_entities

        entities += hf_entities(doc.pages)
    return DocumentAnalysis(
        classification=classification,
        keywords=document_keywords([p.text for p in doc.pages]),
        entities=entities,
        invoice=extract_invoice(doc.pages) if classification.label == "invoice" else None,
        contract=extract_contract(doc.pages) if classification.label == "contract" else None,
    )
