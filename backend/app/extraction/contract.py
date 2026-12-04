"""Rule-based contract information extraction with page-level evidence.

Preserves conditional and ambiguous wording. Never invents expiry dates.
"""
from __future__ import annotations

import re
from datetime import date

from app.document_processing.models import PageContent
from app.extraction.entities import find_dates
from app.extraction.schemas import ContractExtraction, ExtractedField


_PARTIES = re.compile(
    r"\bbetween\s+(?P<a>.+?)\s+and\s+(?P<b>.+?)"
    r"(?=\s*(?:,|;|\.\s|$|\s+(?:effective|dated|as of)\b))",
    re.IGNORECASE,
)

_PARTIES_HEADING = re.compile(
    r"\bParties\b\s*\n\s*\(1\)\s*(?P<a>.*?)"
    r"\n\s*\(2\)\s*(?P<b>.*?)"
    r"(?=\n\s*(?:Background|Agreed terms|1[.)]))",
    re.IGNORECASE | re.DOTALL,
)

_EFFECTIVE = re.compile(
    r"(?:effective\s+date|effective\s+as\s+of|effective\s+from|"
    r"dated\s+as\s+of|made\s+as\s+of|made\s+on)\s*[:\-]?\s*",
    re.IGNORECASE,
)

_AGREEMENT_DATE = re.compile(
    r"\b(?:this\s+agreement\s+is\s+dated|agreement\s+dated|dated)\s*"
    r"[:\-]?\s*",
    re.IGNORECASE,
)

_EXPIRY = re.compile(
    r"(?:expiration\s+date|expiry\s+date|expires?\s+on|"
    r"shall\s+expire\s+on|end\s+date|terminates?\s+on)\s*[:\-]?\s*",
    re.IGNORECASE,
)

_TERM_LAUNCH = re.compile(
    r"\bterm\b.{0,180}?\b(?:continue|continues|remain|remains)\b"
    r".{0,180}?\b(?:one|1)\s*(?:\(\s*1\s*\)\s*)?years?\b"
    r".{0,180}?\bfollowing\s+the\s+Launch\s+Date\b",
    re.IGNORECASE,
)

_TERM_ROYALTY = re.compile(
    r"\b(?:agreement|term)\b.{0,300}?\buntil\b"
    r".{0,250}?\bRoyalty\s+Term\b",
    re.IGNORECASE | re.DOTALL,
)

_TERM_INDEFINITE = re.compile(
    r"\binitial\s+term\b.{0,250}?\bindefinitely\b",
    re.IGNORECASE | re.DOTALL,
)

_TERM_DURATION = re.compile(
    r"(?:initial\s+)?term\s+of\s+"
    r"(?P<t>(?:\w+\s*(?:\(\d+\)\s*)?)?(?:year|month|day)s?)"
    r"|for\s+a\s+period\s+of\s+"
    r"(?P<p>(?:\w+\s*(?:\(\d+\)\s*)?)?(?:year|month|day)s?)",
    re.IGNORECASE,
)

_DAYS = re.compile(
    r"(?P<first>\d+)\s*(?:\(\s*(?P<second>\d+)\s*\)\s*)?"
    r"(?P<kind>calendar\s+|business\s+|working\s+)?days\b",
    re.IGNORECASE,
)

_WORD_DAYS = re.compile(
    r"(?P<word>one|two|three|four|five|six|seven|eight|nine|ten|"
    r"eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|"
    r"eighteen|nineteen|twenty|thirty|forty|fifty|sixty|ninety)"
    r"\s*\(\s*(?P<number>\d+)\s*\)\s*"
    r"(?P<kind>calendar\s+|business\s+|working\s+)?days\b",
    re.IGNORECASE,
)

_WORD_NUMBERS = {
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "fifty": 50,
    "sixty": 60,
    "ninety": 90,
}

_REDACTED_DAYS = re.compile(
    r"\[\*+\]\s*(?:\(\s*\[\*+\]\s*\)\s*)?"
    r"(?:business\s+|calendar\s+)?days\b",
    re.IGNORECASE,
)

_DAYS = re.compile(
    r"\b(?P<first>\d+)"
    r"(?:\s*\(\s*(?P<second>\d+)\s*\))?"
    r"\s*(?P<kind>business\s+|calendar\s+)?days\b",
    re.IGNORECASE,
)

_NET = re.compile(r"\bnet\s*(\d+)\b", re.IGNORECASE)

_NOTICE = re.compile(
    r"(\d+)\s*(?:\(\d+\)\s*)?(?:calendar\s+|business\s+)?"
    r"days['’]?\s*(?:prior\s+)?(?:written\s+)?notice",
    re.IGNORECASE,
)

_OBLIGATION = re.compile(
    r"\b(shall|must|agrees? to|is required to|are required to|"
    r"will be responsible for)\b",
    re.IGNORECASE,
)

_PAYMENT_ACTION = re.compile(
    r"\b(pay|paid|payable|payment|payments|invoiced|"
    r"royalt(?:y|ies)|remit|remitted)\b",
    re.IGNORECASE,
)


_PAYMENT_VERB = re.compile(
    r"\b(?:"
    r"(?:shall|must|will|agrees? to|is required to)\s+"
    r"(?:(?:promptly|timely|duly|immediately|directly)\s+)*"
    r"(?:pay|remit|make payment|issue payment|issue)"
    r"|"
    r"(?:shall|must|will|is required to)\s+be\s+"
    r"(?:paid|payable|remitted)"
    r"|"
    r"(?:shall|must|will)\s+be\s+"
    r"(?:calculated|reported|due|made|transferred|remitted)"
    r"(?:\s*,?\s*(?:and\s+)?"
    r"(?:calculated|reported|due|made|transferred|remitted|paid)){0,3}"
    r"\s*,?\s*(?:and\s+)?(?:paid|payable|remitted)"
    r")\b",
    re.IGNORECASE,
)

# Require language indicating a right or permission to terminate.
# This excludes many descriptions of the term or consequences of termination.
_TERMINATION_CLAUSE = re.compile(
    r"\b(?:may|can|shall\s+have\s+the\s+right\s+to|"
    r"has\s+the\s+right\s+to|have\s+the\s+right\s+to|"
    r"is\s+entitled\s+to|are\s+entitled\s+to|"
    r"will\s+be\s+entitled\s+to|is\s+permitted\s+to|"
    r"will\s+be\s+permitted\s+to)\b"
    r".{0,140}?\bterminat\w*\b"
    r".{0,100}?\b(?:this|the)\s+(?:agreement|contract)\b"
    r"|"
    r"\buntil\s+terminat\w*\b.{0,100}\b(?:either|any)\s+party\b",
    re.IGNORECASE,
)

# Renewal must refer to this agreement, the contract, or its term.
_RENEWAL_CLAUSE = re.compile(
    r"\b(?:this|the)\s+(?:agreement|contract)\b"
    r".{0,180}?\brenew\w*\b"
    r"|"
    r"\brenew\w*\b.{0,180}?"
    r"\b(?:this|the)\s+(?:agreement|contract)\b"
    r"|"
    r"\bterm\b.{0,120}?\b(?:automatically\s+)?renew\w*\b",
    re.IGNORECASE,
)

_CURE_WORDS = re.compile(
    r"\b(cure|remedy|remediable|breach|default|terminat\w*|"
    r"after being notified|after written notice|fails?\s+to\s+pay)\b",
    re.IGNORECASE,
)


def _normalise(text: str) -> str:
    """Join wrapped PDF lines while preserving paragraph boundaries."""
    text = text.replace("\r", "\n")
    text = re.sub(r"[ \t]*\n[ \t]*", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _page_segments(page: PageContent):
    """Split clauses while joining PDF lines that continue a sentence."""
    raw = page.text.replace("\r", "\n")
    lines = [line.strip() for line in raw.split("\n") if line.strip()]

    heading = re.compile(
        r"^(?:"
        r"payment terms?|payments?|termination|renewal|obligations|"
        r"parties|definitions|background|"
        r"(?:article\s+)?\d+(?:\.\d+)*[.)]?\s+"
        r")$",
        re.IGNORECASE,
    )

    current = []

    for line in lines:
        if heading.match(line):
            if current:
                segment = _normalise(" ".join(current))
                if len(segment.split()) >= 4:
                    yield segment
                current = []
            continue

        if current and re.search(r'[.!?;:]["\')\]]*$', current[-1]):
            segment = _normalise(" ".join(current))
            if len(segment.split()) >= 4:
                yield segment
            current = []

        current.append(line)

    if current:
        segment = _normalise(" ".join(current))
        if len(segment.split()) >= 4:
            yield segment


def _clean_party(name: str) -> str:
    name = re.sub(r"\s+", " ", name).strip(" ,.;:'\"")
    name = re.split(
        r"\s+(?:with its principal place|having its principal place|"
        r"of\s+\d|with an address|whose address)\b",
        name,
        maxsplit=1,
        flags=re.IGNORECASE,
    )[0]
    name = re.sub(
        r"\s*\((?:ACN|ABN|Company No\.?).*",
        "",
        name,
        flags=re.IGNORECASE,
    )
    return name.strip(" ,.;:'\"")


def _parse_date_after(text: str, start: int):
    window = text[start:start + 100]

    numeric = re.search(
        r"(?<!\d)(\d{1,2})/(\d{1,2})/(\d{2}|\d{4})(?!\d)",
        window,
    )
    if numeric:
        day, month, year = map(int, numeric.groups())
        if year < 100:
            year += 2000 if year < 70 else 1900
        try:
            return date(year, month, day).isoformat(), start + numeric.end()
        except ValueError:
            pass

    dates = find_dates(window, dayfirst=True)
    if dates and dates[0][0] <= 12:
        return dates[0][2], start + dates[0][1]

    return None


def _date_after(pattern, text: str):
    for match in pattern.finditer(text):
        parsed = _parse_date_after(text, match.end())
        if parsed:
            value, end = parsed
            return value, text[match.start():end].strip()

    return None


def _extract_parties(pages):
    for page in pages:
        flat = _normalise(page.text)
        match = _PARTIES.search(flat)

        if match:
            first = _clean_party(match.group("a"))
            second = _clean_party(match.group("b"))

            if first and second and len(first) <= 160 and len(second) <= 160:
                evidence = flat[match.start():match.end()][:300]

                return [
                    ExtractedField(
                        value=first,
                        confidence=0.82,
                        page=page.page_number,
                        evidence=evidence,
                        method="pattern",
                    ),
                    ExtractedField(
                        value=second,
                        confidence=0.82,
                        page=page.page_number,
                        evidence=evidence,
                        method="pattern",
                    ),
                ]

        match = _PARTIES_HEADING.search(page.text)

        if match:
            first = _clean_party(match.group("a"))
            second = _clean_party(match.group("b"))

            if first and second:
                evidence = match.group(0)[:300]

                return [
                    ExtractedField(
                        value=first,
                        confidence=0.85,
                        page=page.page_number,
                        evidence=evidence,
                        method="numbered_parties",
                    ),
                    ExtractedField(
                        value=second,
                        confidence=0.85,
                        page=page.page_number,
                        evidence=evidence,
                        method="numbered_parties",
                    ),
                ]

    return []


def _extract_agreement_date(pages):
    for page in pages:
        hit = _date_after(_AGREEMENT_DATE, _normalise(page.text))

        if hit:
            return hit[0], page.page_number, hit[1]

    return None


def _has_commencement_date_definition(pages):
    combined = _normalise(" ".join(page.text for page in pages))

    return bool(
        re.search(
            r"Commencement\s+Date\s*:\s*means\s+the\s+date\s+of\s+"
            r"(?:this\s+)?agreement",
            combined,
            re.IGNORECASE,
        )
    )


def _extract_term(pages):
    patterns = (
        (_TERM_LAUNCH, "launch_date"),
        (_TERM_ROYALTY, "royalty_term"),
        (_TERM_INDEFINITE, "indefinite_extension"),
    )

    for page in pages:
        flat = _normalise(page.text)

        for pattern, kind in patterns:
            match = pattern.search(flat)

            if match:
                evidence = flat[
                    max(0, match.start() - 40):
                    match.end() + 120
                ]

                return ExtractedField(
                    value=evidence.strip(),
                    confidence=0.82,
                    page=page.page_number,
                    evidence=evidence.strip()[:500],
                    method="conditional_term",
                    attributes={
                        "conditional": True,
                        "term_kind": kind,
                        "expiry_calculable": False,
                    },
                )

    for page in pages:
        flat = _normalise(page.text)
        match = _TERM_DURATION.search(flat)

        if match:
            value = (match.group("t") or match.group("p") or "").strip()
            evidence = flat[
                max(0, match.start() - 20):
                match.end() + 30
            ]

            return ExtractedField(
                value=value,
                confidence=0.78,
                page=page.page_number,
                evidence=evidence,
                method="pattern",
                attributes={"conditional": False},
            )

    return None


def _payment_days(sentence: str):
    attributes = {
        "days": None,
        "day_type": "unspecified",
        "ambiguous": False,
    }

    word_match = _WORD_DAYS.search(sentence)
    days_match = _DAYS.search(sentence)
    net_match = _NET.search(sentence)
    redacted = _REDACTED_DAYS.search(sentence)

    if word_match:
        word_value = _WORD_NUMBERS[word_match.group("word").lower()]
        numeric_value = int(word_match.group("number"))

        attributes["day_type"] = (
            word_match.group("kind") or ""
        ).strip().lower() or "unspecified"

        if word_value != numeric_value:
            attributes.update({
                "ambiguous": True,
                "candidate_days": [word_value, numeric_value],
            })
        else:
            attributes["days"] = numeric_value

    elif days_match:
        first = int(days_match.group("first"))
        second = days_match.group("second")

        attributes["day_type"] = (
            days_match.group("kind") or ""
        ).strip().lower() or "unspecified"

        if second and int(second) != first:
            attributes.update({
                "ambiguous": True,
                "candidate_days": [first, int(second)],
            })
        else:
            attributes["days"] = first

    elif net_match:
        attributes["days"] = int(net_match.group(1))

    elif redacted:
        attributes["redacted"] = True

    else:
        return None

    return attributes


def _extract_payment_term(page, sentence, section_payment=False):
    if not _PAYMENT_ACTION.search(sentence):
        return None

    if _CURE_WORDS.search(sentence):
        return None

    if not _PAYMENT_VERB.search(sentence):
        return None

    if re.search(r"\(\s*$", sentence):
        return None

    attributes = _payment_days(sentence)

    if attributes is None:
        if not re.search(
            r"\b(amount|fee|fees|royalt(?:y|ies)|invoice|"
            r"consideration|share|milestone)\b",
            sentence,
            re.IGNORECASE,
        ):
            return None

        attributes = {
            "days": None,
            "day_type": "unspecified",
            "ambiguous": False,
        }

    confidence = (
        0.65
        if attributes.get("ambiguous") or attributes.get("redacted")
        else 0.84
    )

    return ExtractedField(
        value=sentence,
        confidence=confidence,
        page=page,
        evidence=sentence,
        method="pattern",
        attributes=attributes,
    )

def _payment_obligation_segments(sentence: str) -> list[str]:
    """Separate payment obligations and their associated deadlines."""
    segments = []

    # Split the text into individual sentences first.
    sentence_parts = re.split(
        r"(?<=[.!?])\s+(?=[A-Z0-9])",
        sentence.strip(),
    )

    for sentence_part in sentence_parts:
        # Split common legal list markers.
        list_parts = re.split(
            r"(?<!\w)\(\s*(?:[ivxlcdm]+|[a-h])\s*\)",
            sentence_part,
            flags=re.IGNORECASE,
        )

        for part in list_parts:
            matches = list(_PAYMENT_VERB.finditer(part))

            if not matches:
                continue

            for index, match in enumerate(matches):
                start = 0

                separators_before = list(
                    re.finditer(
                        r";|,\s*\band\s+|\band\s+",
                        part[:match.start()],
                        re.IGNORECASE,
                    )
                )

                if separators_before:
                    start = separators_before[-1].end()

                end = (
                    matches[index + 1].start()
                    if index + 1 < len(matches)
                    else len(part)
                )

                segment = part[start:end].strip(" ,;")

                if segment:
                    segments.append(segment)

    return segments

def _dedupe_key(sentence: str):
    return re.sub(
        r"[^a-z0-9]+",
        " ",
        sentence.lower(),
    ).strip()


def extract_contract(pages: list[PageContent]) -> ContractExtraction:
    result = ContractExtraction()
    result.parties = _extract_parties(pages)

    # Effective and expiration dates.
    for page in pages:
        flat = _normalise(page.text)

        if result.effective_date is None:
            hit = _date_after(_EFFECTIVE, flat)

            if hit:
                result.effective_date = ExtractedField(
                    value=hit[0],
                    confidence=0.92,
                    page=page.page_number,
                    evidence=hit[1],
                    method="label",
                )

        if result.expiration_date is None:
            hit = _date_after(_EXPIRY, flat)

            if hit:
                result.expiration_date = ExtractedField(
                    value=hit[0],
                    confidence=0.88,
                    page=page.page_number,
                    evidence=hit[1],
                    method="label",
                )

    # Some contracts define the Commencement Date as the agreement date.
    if (
        result.effective_date is None
        and _has_commencement_date_definition(pages)
    ):
        agreement_date = _extract_agreement_date(pages)

        if agreement_date:
            value, page, evidence = agreement_date

            result.effective_date = ExtractedField(
                value=value,
                confidence=0.82,
                page=page,
                evidence=(
                    f"{evidence}; Commencement Date is defined as "
                    "the date of this agreement"
                ),
                method="defined_agreement_date",
            )

    result.term = _extract_term(pages)

    seen_payment = set()
    seen_termination = set()
    seen_renewal = set()
    seen_obligations = set()

    for page in pages:
        for sentence in _page_segments(page):
            key = (
                page.page_number,
                _dedupe_key(sentence),
            )
            low = sentence.lower()

            # Payment obligations.
            for payment_sentence in _payment_obligation_segments(sentence):
                payment_key = (
                    page.page_number,
                    _dedupe_key(payment_sentence),
                )

                payment = _extract_payment_term(
                    page.page_number,
                    payment_sentence,
                )

                if payment and payment_key not in seen_payment:
                    result.payment_terms.append(payment)
                    seen_payment.add(payment_key)

            # Actual rights or permissions to terminate.
            if (
                _TERMINATION_CLAUSE.search(sentence)
                and key not in seen_termination
            ):
                notice = _NOTICE.search(sentence)

                result.termination_clauses.append(
                    ExtractedField(
                        value=sentence,
                        confidence=0.82,
                        page=page.page_number,
                        evidence=sentence,
                        method="pattern",
                        attributes=(
                            {"notice_days": int(notice.group(1))}
                            if notice
                            else {}
                        ),
                    )
                )

                seen_termination.add(key)

            # Renewal clauses connected to the agreement or its term.
            if (
                _RENEWAL_CLAUSE.search(sentence)
                and key not in seen_renewal
            ):
                result.renewal_clauses.append(
                    ExtractedField(
                        value=sentence,
                        confidence=0.82,
                        page=page.page_number,
                        evidence=sentence,
                        method="pattern",
                        attributes={
                            "automatic": bool(
                                re.search(r"automatic(ally)?", low)
                            )
                        },
                    )
                )

                seen_renewal.add(key)

            # General obligations.
            if (
                key not in seen_obligations
                and _OBLIGATION.search(sentence)
                and len(result.obligations) < 25
            ):
                result.obligations.append(
                    ExtractedField(
                        value=sentence,
                        confidence=0.6,
                        page=page.page_number,
                        evidence=sentence,
                        method="pattern",
                    )
                )

                seen_obligations.add(key)

    # Conditional term warnings.
    if result.term and result.term.attributes.get("conditional"):
        kind = result.term.attributes.get("term_kind")

        messages = {
            "launch_date": (
                "Term depends on the Launch Date; no fixed expiration "
                "date was inferred."
            ),
            "royalty_term": (
                "Term depends on the applicable Royalty Term; no fixed "
                "expiration date was inferred."
            ),
            "indefinite_extension": (
                "Agreement continues indefinitely after its initial term "
                "until terminated; no fixed expiration date was inferred."
            ),
        }

        if kind in messages:
            result.warnings.append(messages[kind])

    # Payment warnings.
    for payment in result.payment_terms:
        if payment.attributes.get("ambiguous"):
            result.warnings.append(
                f"Ambiguous payment duration on page {payment.page}: "
                f"conflicting values "
                f"{payment.attributes.get('candidate_days')}."
            )

        if payment.attributes.get("redacted"):
            result.warnings.append(
                f"Payment duration is redacted on page {payment.page}."
            )

    # Missing-field reporting.
    if len(result.parties) < 2:
        result.missing_fields.append("parties")

    for field_name in (
        "effective_date",
        "expiration_date",
        "term",
    ):
        if getattr(result, field_name) is None:
            result.missing_fields.append(field_name)

    for field_name in (
        "payment_terms",
        "termination_clauses",
        "renewal_clauses",
    ):
        if not getattr(result, field_name):
            result.missing_fields.append(field_name)

    # Date consistency check.
    if (
        result.effective_date
        and result.expiration_date
        and str(result.expiration_date.value)
        < str(result.effective_date.value)
    ):
        result.warnings.append(
            "Expiration date is earlier than effective date."
        )

    return result