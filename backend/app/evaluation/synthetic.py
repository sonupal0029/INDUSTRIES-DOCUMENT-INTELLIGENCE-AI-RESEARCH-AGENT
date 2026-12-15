"""A SYNTHETIC contract benchmark with known answers. It is NOT CUAD and says nothing about real contracts.

Why it exists: (1) it lets the whole evaluation machinery run anywhere, without the CUAD download; (2) it is a regression alarm - if a code change
makes retrieval worse on this controlled set, a test fails; (3) every clause comes in three wordings, so weaknesses (for example, relying on
exact words) become visible. The gold answer is the clause paragraph itself, so correctness is known by construction."""
from __future__ import annotations

import random

from app.evaluation.dataset import Contract, EvalItem

STATES = ["Delaware", "New York", "California", "Texas", "Ohio", "Georgia", "Illinois", "Washington"]
COMPANIES = ["Apex Dynamics", "Bluewater Logistics", "Cobalt Systems", "Delta Foods", "Evergreen Labs", "Fulcrum Energy", "Granite Partners", "Harbor Analytics",
             "Ironwood Media", "Juniper Health", "Keystone Supply", "Lumen Robotics"]

# category -> three wordings: direct (uses the words a query would use), paraphrase, indirect (almost no shared words)
CLAUSES: dict[str, tuple[str, str, str]] = {
    "Governing Law": (
        "This Agreement shall be governed by and construed in accordance with the laws of the State of {state}.",
        "The courts located in {state} will have exclusive jurisdiction over any dispute, and {state} law applies to its interpretation.",
        "Any lawsuit about this contract must be filed in a {state} court, and nowhere else.",
    ),
    "Termination For Convenience": (
        "Either party may terminate this Agreement for convenience, without cause, upon {n} days prior written notice to the other party.",
        "Each party is entitled to end this Agreement at any time without giving a reason, provided it gives {n} days of advance notice.",
        "This contract can be ended early by either side with no fault needed, as long as {n} days of warning is given.",
    ),
    "Cap On Liability": (
        "In no event shall either party's aggregate liability under this Agreement exceed the total fees paid in the twelve (12) months preceding the claim.",
        "The maximum amount either party can be required to pay in damages is limited to {amount} dollars.",
        "Neither side will owe more for losses than the money actually paid by the customer during the prior year.",
    ),
    "Non-Compete": (
        "During the term and for {years} years thereafter, Supplier shall not compete with Customer or engage in any competing business in the Territory.",
        "Supplier agrees that it will not operate, own or work for a business that sells competing products during the term and {years} years afterwards.",
        "For {years} years after this contract ends, the Supplier may not go into business against the Customer in the Territory.",
    ),
    "Exclusivity": (
        "Customer shall purchase the Products exclusively from Supplier, and Supplier grants Customer exclusive rights in the Territory.",
        "Customer will not buy the Products from anyone else, and Supplier will not sell them to any other buyer in the Territory.",
        "Throughout the term, Supplier is the one and only source of the Products for Customer.",
    ),
    "Audit Rights": (
        "Customer shall have the right to audit and inspect Supplier's books and records related to this Agreement upon {n} days notice.",
        "On reasonable notice, Customer may examine Supplier's financial records and accounts to verify the amounts invoiced.",
        "Supplier must let Customer's accountants look through its ledgers to check that charges are correct.",
    ),
    "Insurance": (
        "Supplier shall maintain commercial general liability insurance of not less than {amount} dollars per occurrence throughout the term.",
        "Throughout the term, Supplier must carry insurance coverage, including liability cover of at least {amount} dollars.",
        "Supplier is required to keep a policy in force that protects against claims of at least {amount} dollars each.",
    ),
    "Anti-Assignment": (
        "Neither party may assign this Agreement or any rights hereunder without the prior written consent of the other party.",
        "This Agreement may not be transferred to a third party by either side unless the other side agrees in writing.",
        "Rights under this contract stay with the original signatories; handing them over to someone else requires permission.",
    ),
    "Renewal Term": (
        "This Agreement shall automatically renew for successive renewal terms of one (1) year unless either party gives notice of non-renewal.",
        "After the initial term the Agreement continues from year to year unless one party tells the other it does not wish to extend.",
        "Unless someone objects before the end of the first period, this deal rolls over for another twelve months.",
    ),
    "Warranty Duration": (
        "Supplier warrants that the Products will be free from defects for a period of {n} months from the date of delivery.",
        "The warranty on the Products lasts {n} months, starting on delivery.",
        "Defective goods will be repaired or replaced if the problem shows up within {n} months after they arrive.",
    ),
    "Ip Ownership Assignment": (
        "All intellectual property created by Supplier in performing the services shall be owned by Customer, and Supplier hereby assigns all such rights to Customer.",
        "Any inventions or work product developed under this Agreement belong to Customer, and Supplier transfers its ownership of them.",
        "Whatever Supplier creates for Customer under this contract becomes Customer's property from the moment it exists.",
    ),
    "Expiration Date": (
        "This Agreement shall expire on {date}, unless earlier terminated in accordance with its terms.",
        "The Agreement ends on {date}.",
        "Nothing under this contract continues past {date}.",
    ),
}
CATEGORIES = list(CLAUSES)
VARIANTS = ("direct", "paraphrase", "indirect")

FILLER = [
    "The headings in this Agreement are for convenience of reference only and do not affect its interpretation.",
    "All notices under this Agreement shall be in writing and delivered by hand, by registered mail or by courier to the addresses set out above.",
    "The parties are independent contractors, and nothing in this Agreement creates a partnership, joint venture or employment relationship.",
    "Supplier shall deliver the Products to the location specified in the applicable order and shall bear the cost of packaging.",
    "Invoices are payable within thirty (30) days of receipt, and late amounts accrue interest at the rate permitted by law.",
    "Each party shall keep the other party's confidential information secret and use it only for the purposes of this Agreement.",
    "If any provision of this Agreement is held to be unenforceable, the remaining provisions continue in full force.",
    "This Agreement, together with its schedules, is the entire understanding between the parties and replaces all earlier discussions.",
    "No failure or delay in exercising a right under this Agreement operates as a waiver of that right.",
    "Neither party is liable for delay caused by events beyond its reasonable control, including fire, flood, strike or government action.",
    "Supplier shall comply with all laws that apply to the performance of its obligations under this Agreement.",
    "Customer shall give Supplier timely access to the information and personnel reasonably needed to perform the services.",
    "Amendments to this Agreement are only effective if made in writing and signed by both parties.",
    "The services shall be performed in a professional manner by suitably qualified personnel.",
    "Each party shall bear its own costs in connection with the negotiation and signing of this Agreement.",
    "The word 'Affiliate' means any entity that controls, is controlled by, or is under common control with a party.",
    "The Territory means the United States and Canada unless the parties agree otherwise in writing.",
    "This Agreement may be signed in counterparts, each of which is an original, and all of which together form one document.",
    "Supplier shall provide monthly reports describing the work done and the Products delivered during the previous month.",
    "Customer may request changes to the scope of the services, and any resulting change in price shall be agreed in writing before work begins.",
    "Supplier's personnel shall observe Customer's reasonable site rules and safety procedures while on Customer premises.",
    "The parties shall cooperate in good faith to resolve any problem arising during performance of this Agreement.",
    "Product specifications are set out in Schedule A and may be updated only by written agreement of both parties.",
    "Each party represents that it has the authority to enter into this Agreement and that doing so breaches no other agreement.",
]
HEADINGS = ["Definitions", "Scope of Services", "Delivery", "Payment", "Term", "Relationship of the Parties", "Confidentiality", "General", "Compliance", "Changes"]


def _fill(template: str, rng: random.Random) -> str:
    return template.format(state=rng.choice(STATES), n=rng.choice([30, 45, 60, 90]), amount=f"{rng.choice([250, 500, 750, 1000])},000",
                           years=rng.choice([1, 2, 3]), date=f"{rng.randint(1, 28)} {rng.choice(['March', 'June', 'September', 'December'])} {rng.randint(2026, 2030)}")


def make_synthetic(n_contracts: int = 20, seed: int = 7, presence: float = 0.6) -> tuple[list[Contract], list[EvalItem]]:
    """Deterministic: the same arguments always give the same contracts. `presence` = chance that a contract contains a given clause.
    For items with a gold answer, EvalItem.details holds the wording used: direct, paraphrase or indirect."""
    rng = random.Random(seed)
    contracts, items = [], []
    for n in range(1, n_contracts + 1):
        a, b = rng.sample(COMPANIES, 2)
        title = f"SYN_{n:04d}"
        present = {c: (rng.choice(VARIANTS), rng.random() < presence) for c in CATEGORIES}
        paragraphs: list[tuple[str, str | None]] = []                     # (text, category if this paragraph is the clause)
        for cat, (variant, there) in present.items():
            if there:
                paragraphs.append((_fill(CLAUSES[cat][VARIANTS.index(variant)], rng), cat))
        paragraphs += [(f, None) for f in rng.sample(FILLER, rng.randint(14, 20))]
        rng.shuffle(paragraphs)
        parts = [f"SERVICES AND SUPPLY AGREEMENT\n\nThis Agreement is made between {a} (\"Supplier\") and {b} (\"Customer\")."]
        golds: dict[str, str] = {}
        for i, (text, cat) in enumerate(paragraphs):
            if i % 3 == 0:
                parts.append(f"{i // 3 + 1}. {rng.choice(HEADINGS)}")
            parts.append(text)
            if cat:
                golds[cat] = text
        full = "\n\n".join(parts)
        contracts.append(Contract(title, full))
        for cat in CATEGORIES:
            items.append(EvalItem(f"{title}__{cat}", title, cat, present[cat][0] if cat in golds else "", (golds[cat],) if cat in golds else ()))
    return contracts, items
