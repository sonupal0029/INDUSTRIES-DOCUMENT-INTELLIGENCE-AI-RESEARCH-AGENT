"""Rule-based Named Entity Recognition (regular expressions + validation).

Strong at: EMAIL, PHONE, MONEY, DATE, INVOICE_ID, CONTRACT_ID (fixed formats).
Weak at:   ORG and PERSON (we only catch company suffixes and titles such as "Dr.").
LOCATION is not covered by rules; use the optional Hugging Face model (hf_ner.py).
"""
from __future__ import annotations

import re
from datetime import date

from app.document_processing.models import PageContent
from app.extraction.schemas import Entity

MONTHS = {m: i for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], start=1)}
_MONTH = r"(Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"

CURRENCY_CODES = {"₹": "INR", "rs": "INR", "rs.": "INR", "inr": "INR", "$": "USD", "usd": "USD",
                  "€": "EUR", "eur": "EUR", "£": "GBP", "gbp": "GBP"}
_CUR = r"(?:INR|USD|EUR|GBP|Rs\.?|₹|\$|€|£)"
_NUM = r"\d[\d,]*(?:\.\d+)?"

EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b")
PHONE = re.compile(r"(?<![\w.,/])\+?\d[\d\s().-]{7,}\d(?![\w,/])")
MONEY_PREFIX = re.compile(rf"(?<!\w)({_CUR})\s?({_NUM})", re.IGNORECASE)
MONEY_SUFFIX = re.compile(rf"(?<![\w.,])({_NUM})\s?(INR|USD|EUR|GBP)\b", re.IGNORECASE)
DATE_DMY_TEXT = re.compile(rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+{_MONTH}\.?,?\s+(\d{{4}})\b", re.IGNORECASE)
DATE_MDY_TEXT = re.compile(rf"\b{_MONTH}\.?\s+(\d{{1,2}})(?:st|nd|rd|th)?,?\s+(\d{{4}})\b", re.IGNORECASE)
DATE_ISO = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b")
DATE_NUMERIC = re.compile(r"\b(\d{1,2})[/.-](\d{1,2})[/.-](\d{4})\b")
INVOICE_ID = re.compile(r"\bINV[-/]?[A-Z0-9]*\d[A-Z0-9-]*\b")
CONTRACT_ID = re.compile(r"\b(?:CNT|CTR|AGR|MSA|SOW|CON)[-/]\d[\w-]*\b")
_ORG_SUFFIX = (r"(?:Inc\.?|LLC|Ltd\.?|Limited|Corp\.?|Corporation|GmbH|Pvt\.?\s?Ltd\.?|Private Limited|LLP|PLC|"
               r"Technologies|Systems|Solutions|Industries|Holdings|Group|Partners|Associates|Services|Bank|University)")
ORG = re.compile(rf"\b(?:[A-Z][\w&'-]*[ \t]){{0,3}}[A-Z][\w&'-]*[ \t]{_ORG_SUFFIX}(?=[\s,.;:)]|$)")  # [ \t]: never cross a line break
PERSON_TITLE = re.compile(r"\b(?:Mr|Mrs|Ms|Dr|Prof)\.?[ \t]+[A-Z][a-z]+(?:[ \t]+[A-Z][a-z]+){0,2}")

_PRIORITY = {"MONEY": 0, "DATE": 1, "EMAIL": 2, "INVOICE_ID": 3, "CONTRACT_ID": 4, "ORG": 5, "PERSON": 6, "PHONE": 7,
             "LOCATION": 8}


def parse_amount(text: str) -> float | None:
    """'1,18,000.50' -> 118000.5 (handles Indian and Western digit grouping)."""
    m = re.search(_NUM, text)
    if not m:
        return None
    try:
        return round(float(m.group(0).replace(",", "")), 2)
    except ValueError:
        return None


def _safe_date(y: int, m: int, d: int) -> str | None:
    try:
        return date(y, m, d).isoformat()
    except ValueError:
        return None


def find_dates(text: str, dayfirst: bool = True) -> list[tuple[int, int, str]]:
    """Return (start, end, ISO date) for every valid date in text.
    Numeric dates like 04/05/2026 are ambiguous; dayfirst=True reads them as 4 May."""
    found: list[tuple[int, int, str]] = []
    for m in DATE_DMY_TEXT.finditer(text):
        iso = _safe_date(int(m.group(3)), MONTHS[m.group(2)[:3].lower()], int(m.group(1)))
        if iso:
            found.append((m.start(), m.end(), iso))
    for m in DATE_MDY_TEXT.finditer(text):
        iso = _safe_date(int(m.group(3)), MONTHS[m.group(1)[:3].lower()], int(m.group(2)))
        if iso:
            found.append((m.start(), m.end(), iso))
    for m in DATE_ISO.finditer(text):
        iso = _safe_date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        if iso:
            found.append((m.start(), m.end(), iso))
    for m in DATE_NUMERIC.finditer(text):
        a, b, y = int(m.group(1)), int(m.group(2)), int(m.group(3))
        iso = _safe_date(y, b, a) if dayfirst else _safe_date(y, a, b)
        if iso is None:
            iso = _safe_date(y, a, b) if dayfirst else _safe_date(y, b, a)  # only one reading is valid
        if iso:
            found.append((m.start(), m.end(), iso))
    return sorted(set(found))


def find_money(text: str) -> list[tuple[int, int, float, str | None]]:
    """Return (start, end, amount, currency_code)."""
    out = []
    for m in MONEY_PREFIX.finditer(text):
        amount = parse_amount(m.group(2))
        if amount is not None:
            out.append((m.start(), m.end(), amount, CURRENCY_CODES.get(m.group(1).lower())))
    for m in MONEY_SUFFIX.finditer(text):
        amount = parse_amount(m.group(1))
        if amount is not None:
            out.append((m.start(), m.end(), amount, CURRENCY_CODES.get(m.group(2).lower())))
    return out


def _candidates(page: PageContent, dayfirst: bool) -> list[Entity]:
    t, n, out = page.text, page.page_number, []

    def add(m_start, m_end, label, conf, normalized=None, currency=None):
        out.append(Entity(text=t[m_start:m_end], label=label, page=n, start=m_start, end=m_end,
                          normalized=normalized, currency=currency, confidence=conf))

    for s, e, amount, cur in find_money(t):
        add(s, e, "MONEY", 0.95 if cur else 0.7, amount, cur)
    for s, e, iso in find_dates(t, dayfirst):
        add(s, e, "DATE", 0.95, iso)
    for m in EMAIL.finditer(t):
        add(m.start(), m.end(), "EMAIL", 0.98, m.group(0).lower())
    for m in INVOICE_ID.finditer(t):
        add(m.start(), m.end(), "INVOICE_ID", 0.9, m.group(0))
    for m in CONTRACT_ID.finditer(t):
        add(m.start(), m.end(), "CONTRACT_ID", 0.9, m.group(0))
    for m in PHONE.finditer(t):
        digits = re.sub(r"\D", "", m.group(0))
        if 9 <= len(digits) <= 15 and not re.fullmatch(r"\d{4}-\d{2}-\d{2}", m.group(0).strip()):
            add(m.start(), m.end(), "PHONE", 0.75, ("+" if m.group(0).strip().startswith("+") else "") + digits)
    for m in ORG.finditer(t):
        add(m.start(), m.end(), "ORG", 0.6, m.group(0).strip())
    for m in PERSON_TITLE.finditer(t):
        add(m.start(), m.end(), "PERSON", 0.65, m.group(0).strip())
    return out


def extract_entities(pages: list[PageContent], dayfirst: bool = True) -> list[Entity]:
    """All entities, with overlaps resolved (e.g. a phone-like number inside an amount is dropped)."""
    result: list[Entity] = []
    for page in pages:
        cands = sorted(_candidates(page, dayfirst), key=lambda e: (_PRIORITY[e.label], -(e.end - e.start), e.start))
        taken: list[Entity] = []
        for c in cands:
            if not any(c.start < k.end and k.start < c.end for k in taken):
                taken.append(c)
        result.extend(sorted(taken, key=lambda e: e.start))
    return result
