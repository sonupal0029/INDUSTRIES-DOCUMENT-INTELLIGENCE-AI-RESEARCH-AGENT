"""Turning a CUAD category into a search query.

CUAD's own prompt is: Highlight the parts (if any) of this contract related to "<Category>" that should be reviewed by a lawyer. Details: <description>
Three query styles can be compared:
  category : just the category name, e.g. "Governing Law"
  plain    : a short plain-language question written for this project (PLAIN below); falls back to category + CUAD's description
  cuad     : category + CUAD's own description text
The PLAIN wordings are OURS, not part of CUAD, and they influence the results: report which style you used."""
from __future__ import annotations

import re

PLAIN: dict[str, str] = {
    "document name": "what is the name or title of this agreement",
    "parties": "who are the parties to this agreement",
    "agreement date": "on what date was this agreement signed or made",
    "effective date": "what is the effective date when this agreement takes effect",
    "expiration date": "when does this agreement expire or end",
    "renewal term": "does the agreement renew automatically and for how long",
    "notice period to terminate renewal": "how much notice is needed to stop the agreement from renewing",
    "governing law": "which law governs this agreement and which courts have jurisdiction",
    "most favored nation": "most favored nation clause giving a party the best prices or terms offered to others",
    "non-compete": "is a party restricted from competing or doing business with competitors",
    "exclusivity": "is a party required to deal exclusively with the other party",
    "no-solicit of customers": "is a party prohibited from soliciting or selling to the other party's customers",
    "competitive restriction exception": "exceptions to the restriction on competing",
    "no-solicit of employees": "is a party prohibited from soliciting or hiring the other party's employees",
    "non-disparagement": "is a party prohibited from disparaging or criticising the other party",
    "termination for convenience": "can a party terminate this agreement without cause by giving notice",
    "rofr/rofo/rofn": "right of first refusal, first offer or first negotiation",
    "change of control": "what happens if a party is acquired, merges or undergoes a change of control",
    "anti-assignment": "may this agreement be assigned or transferred to another party, and is consent required",
    "revenue/profit sharing": "revenue or profit sharing, royalties or fees shared between the parties",
    "price restrictions": "restrictions on raising prices or limits on pricing",
    "minimum commitment": "minimum purchase or minimum volume commitment",
    "volume restriction": "limits or caps on volume or quantity",
    "ip ownership assignment": "who owns intellectual property created under this agreement and is it assigned",
    "joint ip ownership": "is intellectual property jointly owned by the parties",
    "license grant": "what licence is granted and to whom",
    "non-transferable license": "is the licence non-transferable or non-assignable",
    "affiliate license-licensor": "licence granted by the licensor's affiliates",
    "affiliate license-licensee": "licence extending to the licensee's affiliates",
    "unlimited/all-you-can-eat-license": "unlimited licence or enterprise-wide licence without usage limits",
    "irrevocable or perpetual license": "is the licence irrevocable or perpetual",
    "source code escrow": "source code escrow or release of source code",
    "post-termination services": "services or support the parties must provide after termination",
    "audit rights": "does a party have the right to audit or inspect the other party's records",
    "uncapped liability": "is liability unlimited or uncapped for some losses",
    "cap on liability": "what is the maximum cap or limit on liability",
    "liquidated damages": "liquidated damages or penalties payable on breach",
    "warranty duration": "how long does the warranty last",
    "insurance": "which insurance must a party maintain",
    "covenant not to sue": "does a party promise not to sue or bring claims",
    "third party beneficiary": "can anyone who is not a party enforce this agreement",
}


def norm_category(category: str) -> str:
    return re.sub(r"\s+", " ", category.strip().lower())


def build_query(category: str, details: str = "", style: str = "plain") -> str:
    if style == "category":
        return category
    if style == "cuad":
        return f"{category}: {details}".strip(": ").strip()
    if style == "plain":
        return PLAIN.get(norm_category(category)) or f"{category}: {details}".strip(": ").strip()
    raise ValueError(f"unknown query style {style!r} (use category, plain or cuad)")
