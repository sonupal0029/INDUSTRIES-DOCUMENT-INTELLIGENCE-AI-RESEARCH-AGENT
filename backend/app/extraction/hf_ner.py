"""OPTIONAL neural NER with a Hugging Face model (PERSON, ORG, LOCATION).

Off by default. Needs `pip install transformers torch` and downloads the model on first use.
NOTE: this module was not executed in the development sandbox (no transformers there), so
treat it as untested until you run it yourself (see the Phase 4 assignment).
"""
from __future__ import annotations

from app.document_processing.models import PageContent
from app.extraction.schemas import Entity

_LABELS = {"PER": "PERSON", "ORG": "ORG", "LOC": "LOCATION"}


def hf_entities(pages: list[PageContent], model: str = "dslim/bert-base-NER", window_chars: int = 1200) -> list[Entity]:
    from transformers import pipeline  # imported lazily so the app runs without it

    ner = pipeline("token-classification", model=model, aggregation_strategy="simple")
    out: list[Entity] = []
    for page in pages:
        for offset in range(0, len(page.text), window_chars):
            chunk = page.text[offset:offset + window_chars]
            for r in ner(chunk):
                label = _LABELS.get(r["entity_group"])
                if label:
                    out.append(Entity(text=chunk[r["start"]:r["end"]], label=label, page=page.page_number,
                                      start=offset + r["start"], end=offset + r["end"],
                                      confidence=round(float(r["score"]), 3), method="hf:" + model))
    return out
