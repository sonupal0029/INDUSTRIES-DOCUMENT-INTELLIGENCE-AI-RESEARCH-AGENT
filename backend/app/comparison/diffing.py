"""What exactly changed between two versions of a clause: words, numbers/dates, negation, obligation strength; plus topic and priority."""
from __future__ import annotations

import difflib
import re
from collections import defaultdict

from app.agents.verifier import is_negated
from app.comparison.models import DiffOp, ValueChange
from app.document_processing.models import PageContent
from app.extraction.entities import extract_entities
from app.rag.text_utils import stem, terms

# ---------------------------------------------------------------- words
def words(text: str) -> list[str]:
    return [w for w in (t.strip(".,;:()[]\"'") for t in text.split()) if w]


def normalize(text: str) -> str:
    return " ".join(words(text.lower().lstrip("# ")))


def word_diff(a: str, b: str, max_ops: int = 8) -> list[DiffOp]:
    wa, wb = words(a), words(b)
    ops = []
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, wa, wb, autojunk=False).get_opcodes():
        if tag == "equal":
            continue
        ops.append(DiffOp(op={"replace": "replace", "delete": "delete", "insert": "insert"}[tag],
                          old=" ".join(wa[i1:i2]), new=" ".join(wb[j1:j2])))
    return ops[:max_ops]


# ---------------------------------------------------------------- numbers and dates
_NUM = re.compile(r"(?<![\w.])(\d[\d,]*(?:\.\d+)?)\s*(%|percent|business days?|days?|weeks?|months?|years?|hours?)?", re.I)
_UNIT = {"percent": "%", "day": "days", "days": "days", "week": "weeks", "weeks": "weeks", "month": "months", "months": "months",
         "year": "years", "years": "years", "hour": "hours", "hours": "hours"}


def _unit(u: str | None) -> str | None:
    if not u:
        return None
    u = re.sub(r"\s+", " ", u.lower())
    return _UNIT.get(u, u)


def _dates_and_rest(text: str) -> tuple[list[str], str]:
    """Dates (as ISO strings) and the text with the dates blanked out, so '1 January 2025' is not also read as the numbers 1 and 2025."""
    ents = [e for e in extract_entities([PageContent(page_number=1, text=text)]) if e.label == "DATE"]
    rest = text
    for e in sorted(ents, key=lambda e: -e.start):
        rest = rest[:e.start] + " " * (e.end - e.start) + rest[e.end:]
    return [str(e.normalized or e.text) for e in sorted(ents, key=lambda e: e.start)], rest


def _numbers(text: str) -> dict[str | None, list[str]]:
    out: dict[str | None, list[str]] = defaultdict(list)
    for m in _NUM.finditer(text):
        out[_unit(m.group(2))].append(m.group(1).replace(",", ""))
    return out


def value_changes(a: str, b: str) -> list[ValueChange]:
    da, ra = _dates_and_rest(a)
    db, rb = _dates_and_rest(b)
    changes: list[ValueChange] = []
    if da != db:
        changes.append(ValueChange(kind="date", before=", ".join(da) or "-", after=", ".join(db) or "-"))
    na, nb = _numbers(ra), _numbers(rb)
    for unit in sorted(set(na) | set(nb), key=lambda u: (u is None, u or "")):
        if na.get(unit, []) != nb.get(unit, []):
            changes.append(ValueChange(kind="number", unit=unit, before=", ".join(na.get(unit, [])) or "-", after=", ".join(nb.get(unit, [])) or "-"))
    return changes


# ---------------------------------------------------------------- meaning flags
_MANDATORY = re.compile(r"\b(shall|must|will|required to|is required|are required)\b", re.I)
_PERMISSIVE = re.compile(r"\b(may|can|is entitled to|are entitled to|is permitted to)\b", re.I)


def strength(text: str) -> str | None:
    if _MANDATORY.search(text):
        return "mandatory"
    if _PERMISSIVE.search(text):
        return "permissive"
    return None


def meaning_flags(a: str, b: str) -> list[str]:
    flags = []
    if is_negated(a) != is_negated(b):
        flags.append("negation_changed")
    sa, sb = strength(a), strength(b)
    if sa and sb and sa != sb:
        flags.append("obligation_strength_changed")
    return flags


# ---------------------------------------------------------------- topics and priority
TOPICS: dict[str, set[str]] = {
    "payment": {"pay", "payment", "invoice", "fee", "price", "charge", "interest", "late", "penalty", "refund"},
    "termination": {"terminate", "termination", "cancel", "cancellation", "notice", "breach"},
    "renewal": {"renew", "renewal", "automatically", "extend", "extension"},
    "term": {"effective", "expiration", "expire", "expiry", "term", "commencement"},
    "liability": {"liability", "liable", "indemnify", "indemnification", "damages", "warranty", "insurance"},
    "confidentiality": {"confidential", "confidentiality", "disclose", "disclosure", "nda"},
    "governing_law": {"law", "jurisdiction", "arbitration", "governed", "dispute"},
    "ip": {"intellectual", "copyright", "patent", "license", "ownership"},
    "obligations": {"deliver", "service", "obligation", "responsible", "perform", "schedule"},
}
_STEMMED = {topic: {stem(w) for w in ws} for topic, ws in TOPICS.items()}


def topic_of(text: str) -> str:
    stems = set(terms(text))
    best, best_n = "other", 0
    for topic, ws in _STEMMED.items():
        n = len(stems & ws)
        if n > best_n:
            best, best_n = topic, n
    return best


def priority(kind: str, topic: str, similarity: float | None, values: list, flags: list[str]) -> str:
    """How urgently a person should review this change. Rule-based and transparent; it says nothing about whether a change is good or bad."""
    if values or flags:
        return "high"
    if kind in ("added", "removed"):
        return "high" if topic != "other" else "medium"
    # Wording changed but no number/date/negation/strength signal. We cannot tell a harmless rephrase from 'perform' -> 'avoid',
    # so anything beyond typo-level stays 'medium' (a reviewer should glance at it).
    return "low" if (similarity is not None and similarity >= 0.9) else "medium"


def headline(kind: str, topic: str, a: str | None, b: str | None, values: list[ValueChange], flags: list[str]) -> str:
    label = topic.replace("_", " ").capitalize()
    if kind == "added":
        return f"Added ({topic.replace('_', ' ')}): {(b or '')[:110]}"
    if kind == "removed":
        return f"Removed ({topic.replace('_', ' ')}): {(a or '')[:110]}"
    parts = [f"{v.unit or v.kind} {v.before} → {v.after}" if v.kind == "number" else f"date {v.before} → {v.after}" for v in values]
    if "negation_changed" in flags:
        parts.append("meaning may be reversed (negation added or removed)")
    if "obligation_strength_changed" in flags:
        parts.append("obligation strength changed (shall/must vs may)")
    return f"{label}: " + ("; ".join(parts) if parts else "wording changed")
