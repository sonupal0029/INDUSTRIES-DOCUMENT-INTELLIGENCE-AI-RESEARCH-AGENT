"""Query understanding: normalize questions, identify business/legal concepts,
and detect references to specific documents.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from app.rag.text_utils import STOPWORDS, stem, terms, tokens


# Words in a group are treated as equivalent concepts during matching.
SYNONYM_GROUPS: list[set[str]] = [
    {
        "cancel", "cancels", "cancelled", "canceled", "cancelling",
        "canceling", "cancellation", "terminate", "terminated",
        "terminating", "termination",
    },
    {"contract", "agreement"},
    {"pay", "paid", "paying", "payment", "payments", "payable"},
    {"vendor", "supplier", "seller", "contractor"},
    {"customer", "client", "buyer"},
    {"cost", "price", "fee", "fees", "charge", "charges"},
    {"due", "deadline"},
    {"renew", "renews", "renewed", "renewing", "renewal"},
    {"expire", "expires", "expired", "expiry", "expiration"},
    {"liability", "liable", "indemnify", "indemnification", "indemnity"},
    {"staff", "employee", "employees", "personnel"},
    {"leave", "vacation", "holiday"},
    {"invoice", "invoices", "bill", "billing"},
    {
        "obligation", "obligations", "duty", "duties",
        "responsibility", "responsibilities",
    },
    {"notice", "notification"},

    # Legal competition / non-compete terminology.
    {
        "non-compete", "noncompete", "noncompetition",
        "noncompetitive", "compete", "competing", "competitor",
        "competitors", "competitive", "competition",
        "competitive-product", "competitive-products",
    },

    # Transfer restrictions and sublicensing.
    {
        "non-transferable", "nontransferable", "non-transfer",
        "transfer", "transferred", "transferring", "transferable",
        "transferrable", "transferrable", "assignment",
        "assign", "assigned", "sublicense", "sublicensing",
        "sublicensable",
    },

    # Covenant not to sue / challenges to legal rights.
    {
        "covenant", "covenants", "challenge", "challenges",
        "challenged", "challenging", "contest", "contests",
        "contested", "dispute", "disputes", "disputed",
        "validity", "valid", "enforceability", "enforceable",
        "patentability",
    },

    # Exclusive dealing and exclusivity.
    {
        "exclusive", "exclusively", "exclusivity",
        "exclusiveness", "sole", "solely",
    },

        # License terminology: keep the legal roles distinct.
    {
        "license", "licenses", "licence", "licences",
    },
    {
        "licensor", "licensors",
    },
    {
        "licensee", "licensees",
    },
    {
        "grant", "grants", "granted", "granting",
    },
]

# Generic words are removed from the concept groups used for reranking.
# They remain available to the dense and BM25 retrieval stages through
# the original rewritten query where applicable.
GENERIC_QUERY_TERMS = frozenset({
    "party", "parties", "other", "another",
    "required", "require", "requires", "requiring",
    "deal", "does", "make", "made", "way",
    "thing", "things", "information",
})

# Negation must remain searchable because it changes contractual meaning.
NEGATION_TERMS = frozenset({
    "not", "no", "never", "neither", "without",
})


_STEM_TO_GROUP: dict[str, frozenset[str]] = {}

for _group in SYNONYM_GROUPS:
    # Keep legal compound phrases intact. Splitting "non-compete"
    # would incorrectly make "non" a synonym for "compete".
    _stems = frozenset(stem(word) for word in _group)

    for _value in _stems:
        _STEM_TO_GROUP[_value] = _stems


@dataclass
class QueryPlan:
    original: str
    rewritten: str
    groups: list[frozenset[str]] = field(default_factory=list)
    document_hints: list[str] = field(default_factory=list)

    @property
    def search_terms(self) -> list[str]:
        """All stems and synonyms to search for in the keyword index."""
        return sorted({value for group in self.groups for value in group})


def _norm_name(name: str) -> str:
    base = re.sub(r"\.[A-Za-z0-9]{2,4}$", "", name)
    return re.sub(r"[\s_\-]+", " ", base).strip().lower()


def build_plan(
    question: str,
    rewritten: str | None = None,
    known_documents: dict[str, str] | None = None,
) -> QueryPlan:
    original = re.sub(r"\s+", " ", question).strip()
    text = (rewritten or original).strip()

    groups: list[frozenset[str]] = []
    seen: set[frozenset[str]] = set()

    for term in terms(text):
        # Preserve negation as its own concept.
        if term in NEGATION_TERMS:
            group = frozenset({term})

        # Avoid allowing generic words to dominate reranking.
        elif term in GENERIC_QUERY_TERMS:
            continue

        else:
            group = _STEM_TO_GROUP.get(term, frozenset({term}))

        if group not in seen:
            seen.add(group)
            groups.append(group)

    hints: list[str] = []
    low = re.sub(r"[\s_\-]+", " ", original.lower())

    for doc_id, name in (known_documents or {}).items():
        normalized_name = _norm_name(name)
        if len(normalized_name) >= 4 and normalized_name in low:
            hints.append(doc_id)

    return QueryPlan(
        original=original,
        rewritten=text,
        groups=groups,
        document_hints=hints,
    )


def coverage(groups: list[frozenset[str]], chunk_stems: set[str]) -> float:
    """Share of query concepts, including synonyms, present in the chunk."""
    if not groups:
        return 0.0

    return sum(
        1 for group in groups if group & chunk_stems
    ) / len(groups)


REWRITE_PROMPT = """Rewrite the user's latest question as ONE standalone search query for a document search engine.
Use the conversation only to resolve references like "it", "that one", "the other contract".
Keep every number, name, date and identifier exactly as written. Do not answer the question.
Return only the query text."""


def valid_rewrite(original: str, rewritten: str) -> bool:
    """Reject empty, oversized, multiline rewrites and rewrites losing numbers/IDs."""
    if (
        not rewritten.strip()
        or len(rewritten) > max(300, 4 * len(original))
        or "\n" in rewritten.strip()
    ):
        return False

    keep = {
        term
        for term in tokens(original)
        if any(char.isdigit() for char in term)
    }

    return keep <= set(tokens(rewritten))
