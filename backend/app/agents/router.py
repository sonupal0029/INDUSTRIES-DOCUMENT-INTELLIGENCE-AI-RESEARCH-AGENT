
"""Router agent: decide WHAT the user wants and WHICH documents they mean."""
from __future__ import annotations

import re

_REPORT = re.compile(
    r"\b(generate|create|write|make|prepare|produce)\b.*\breport\b"
    r"|\breport (on|about)\b",
    re.I,
)
_COMPARE = re.compile(
    r"\b(compare|comparison|differ\w*|versus|vs\.?|what changed|"
    r"changes? between|changed between)\b",
    re.I,
)
_SUMMARY = re.compile(
    r"\b(summari[sz]e|summary|overview|tl;?dr|key points|main points|gist)\b",
    re.I,
)
_EXTRACT = re.compile(
    r"\bextract\b|\bkey (terms|details|fields|information)\b|"
    r"\b(list|give|show)( me)?( all)?( the)? "
    r"(parties|dates|amounts|obligations|line items|clauses)\b|"
    r"\bwho are the parties\b",
    re.I,
)

INVOICE_FIELDS = {
    "invoice_number": r"invoice (number|no\.?|id|#)",
    "total_amount": r"\btotal\b(?! number)|amount (due|payable)|grand total",
    "subtotal": r"\bsub-?total\b",
    "tax_amount": r"\b(tax|gst|vat)\b",
    "due_date": r"\bdue date\b|\bdue on\b|\bwhen is .* due\b",
    "invoice_date": r"invoice date|date of (the )?invoice|\bissued\b",
    "vendor": r"\bvendor\b|\bsupplier\b|issued by|\bwho (issued|sent)\b",
    "customer": r"\bbill(ed)? to\b|\bcustomer\b|\bclient\b",
    "payment_status": r"payment status|\bis (it|the invoice) (paid|unpaid)\b|\bpaid or unpaid\b",
    "currency": r"\bcurrency\b",
}

CONTRACT_FIELDS = {
    "parties": r"\bparties\b|\bwho (is|are) (party|the parties)\b",
    "effective_date": r"effective date|start date|commenc\w+",
    "expiration_date": r"expir\w+|end date",
    "term": r"\b(contract|agreement) term\b|\bterm of (the )?(contract|agreement)\b|how long is the (contract|agreement)",
    "payment_terms": r"payment terms",
    "termination_clauses": r"termination clauses?",
    "renewal_clauses": r"renewal clauses?|auto-?renew\w*",
    "obligations": r"\bobligations\b",
}

_COMPARE_WORDS = {
    "compare", "comparison", "difference", "differences",
    "between", "versus", "vs", "changed", "changes",
    "document", "documents", "agreement", "agreements",
    "contract", "contracts", "what", "the",
}


def field_hits(question: str, table: dict[str, str]) -> list[str]:
    return [
        name for name, pattern in table.items()
        if re.search(pattern, question, re.I)
    ]


def classify_intent(question: str) -> str:
    q = question.strip()

    if _REPORT.search(q):
        return "report"
    if _COMPARE.search(q):
        return "compare"

    mentions_invoice = bool(
        re.search(r"\binvoice\b|\binv-?\d+", q, re.I)
    )

    if _EXTRACT.search(q) or (
        mentions_invoice and field_hits(q, INVOICE_FIELDS)
    ):
        return "extract"

    if _SUMMARY.search(q):
        return "summarize"

    return "qa"


def _norm(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", value.lower()).strip()


def strip_document_names(
    question: str,
    known: dict[str, str],
    targets: list[str],
) -> str:
    """Remove selected filenames from a question before retrieval."""
    out = question

    for target in targets:
        stem = re.sub(
            r"\.[A-Za-z0-9]{2,4}$",
            "",
            known.get(target, ""),
        )

        if len(stem) >= 4:
            loose = r"[\s_\-]+".join(
                re.escape(part)
                for part in re.split(r"[\s_\-]+", stem)
                if part
            )
            out = re.sub(loose, " ", out, flags=re.I)

    out = re.sub(r"\s+", " ", out).strip(" ?.,")
    return (
        out + "?"
        if out and question.rstrip().endswith("?")
        else out or question
    )


def resolve_documents(
    question: str,
    known: dict[str, str],
) -> list[str]:
    """Find filenames or identifiers explicitly mentioned in a question."""
    normalized_question = _norm(question)
    lower_question = question.lower()
    found = []

    for doc_id, filename in known.items():
        stem = re.sub(r"\.[A-Za-z0-9]{2,4}$", "", filename)
        identifiers = [
            item.lower()
            for item in re.findall(r"[A-Za-z]{2,}-\d+", stem)
        ]

        if (
            len(stem) >= 4
            and _norm(stem) in normalized_question
        ) or any(
            identifier in lower_question
            for identifier in identifiers
        ):
            found.append(doc_id)

    return found


def _document_mention_position(
    question: str,
    filename: str,
) -> int | None:
    """Return the earliest position of a filename identifier in the question."""
    normalized_question = _norm(question)
    stem = re.sub(r"\.[A-Za-z0-9]{2,4}$", "", filename)
    normalized_stem = _norm(stem)

    positions = []

    if normalized_stem:
        position = normalized_question.find(normalized_stem)
        if position >= 0:
            positions.append(position)

    # Match years as whole tokens in the ORIGINAL question.
    years = re.findall(r"(?<!\d)(?:19|20)\d{2}(?!\d)", stem)
    for year in years:
        match = re.search(rf"\b{year}\b", question)
        if match:
            positions.append(match.start())

    # Match identifiers such as INV-1001 in the original question.
    identifiers = re.findall(r"[A-Za-z]{2,}-\d+", stem)
    for identifier in identifiers:
        match = re.search(re.escape(identifier), question, re.I)
        if match:
            positions.append(match.start())

    return min(positions) if positions else None


def resolve_compare_targets(
    question: str,
    known: dict[str, str],
) -> tuple[list[str], str | None]:
    """Resolve two comparison documents in the order named by the user."""

    explicit = resolve_documents(question, known)

    # Also identify years used as shorthand for dated filenames.
    if len(explicit) < 2:
        for doc_id, filename in known.items():
            if doc_id in explicit:
                continue

            stem = re.sub(
                r"\.[A-Za-z0-9]{2,4}$",
                "",
                filename,
            )
            years = re.findall(r"(?<!\d)(?:19|20)\d{2}(?!\d)", stem)

            if any(re.search(rf"\b{year}\b", question) for year in years):
                explicit.append(doc_id)

    if len(explicit) > 2:
        return [], "Please specify exactly two documents to compare."

    if len(explicit) == 2:
        explicit.sort(
            key=lambda doc_id: (
                _document_mention_position(question, known[doc_id])
                if _document_mention_position(question, known[doc_id]) is not None
                else float("inf")
            )
        )
        return explicit, None

    # A generic request can be resolved when exactly two agreements exist.
    q = _norm(question)
    agreement_request = bool(
        re.search(r"\b(agreement|agreements|contract|contracts)\b", q)
    )

    if agreement_request:
        candidates = [
            doc_id
            for doc_id, filename in known.items()
            if re.search(r"agreement|contract", filename, re.I)
        ]

        if len(candidates) == 2:
            return candidates, None

        if len(candidates) > 2:
            return (
                [],
                "Multiple agreement documents match equally well. "
                "Please specify the two filenames.",
            )

    if len(explicit) == 1:
        selected = explicit[0]
        selected_name = known[selected]
        available = [
            filename
            for doc_id, filename in known.items()
            if doc_id != selected
        ]

        return (
            [],
            f"I need two documents to compare. "
            f"I found {selected_name}. Please specify the other document. "
            f"Other available documents: {', '.join(available) or 'none'}",
        )

    return (
        [],
        "I need two documents to compare. Please specify both filenames.",
    )
