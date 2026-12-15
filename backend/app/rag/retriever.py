"""Hybrid retrieval: dense (meaning) + BM25 (keywords) -> fusion -> rerank -> de-duplicate -> confidence."""
from __future__ import annotations

import logging
import time
import re
from dataclasses import dataclass, field

from app.document_processing.models import Chunk
from app.embeddings.providers import Embedder
from app.rag.bm25 import BM25Index
from app.rag.query import QueryPlan, build_plan, coverage
from app.rag.text_utils import jaccard, numbers_in, shingles, terms
from app.vectorstore.base import SearchFilter, VectorStore

log = logging.getLogger(__name__)


@dataclass
class Retrieved:
    chunk: Chunk
    score: float                       # final ranking score
    dense: float | None = None         # cosine similarity from the vector store
    bm25: float | None = None
    coverage: float = 0.0              # share of the question's concepts found in this chunk


@dataclass
class RetrievalResult:
    plan: QueryPlan
    hits: list[Retrieved]
    confidence: float                  # best coverage among the top 3 hits (0..1)
    sufficient: bool                   # is the evidence good enough to answer from?
    timings_ms: dict[str, float] = field(default_factory=dict)


def rrf_fuse(rankings: list[list[Chunk]], k: int = 60) -> dict[str, float]:
    """Reciprocal Rank Fusion: score = sum over lists of 1/(k + rank). Only ranks matter, so
    cosine scores and BM25 scores (different scales) can be combined safely."""
    fused: dict[str, float] = {}
    for ranking in rankings:
        for rank, chunk in enumerate(ranking, start=1):
            fused[chunk.chunk_id] = fused.get(chunk.chunk_id, 0.0) + 1.0 / (k + rank)
    return fused


def _license_grant_adjustment(plan: QueryPlan, text: str) -> float:
    """Prefer operative license grants over clauses describing license status."""
    query_terms = set(terms(plan.rewritten))
    asks_about_grant = (
        "license" in query_terms
        and bool(query_terms & {"grant", "granted", "granting"})
    )
    if not asks_about_grant:
        return 0.0

    text_lower = text.lower()
    mentions_license = "license" in text_lower or "licence" in text_lower
    if not mentions_license:
        return 0.0

    operative_grant = any(phrase in text_lower for phrase in (
        "grants to",
        "grant to",
        "hereby grants",
        "hereby grant",
    ))

    status_only = any(phrase in text_lower for phrase in (
        "shall terminate",
        "will terminate",
        "may terminate",
        "shall expire",
        "will expire",
        "shall survive",
        "will survive",
    ))

    # An operative grant takes priority even if the same chunk also
    # discusses what happens to the license later.
    if operative_grant:
        return 0.15
    if status_only:
        return -0.15
    return 0.0
def _evidence_matches_intent(question: str, text: str) -> bool:
    """Reject lexical matches that do not answer specific legal-intent questions."""
    q = question.lower()
    t = text.lower()

    # Agreement assignment is different from intellectual-property assignment.
    asks_assignment = bool(re.search(
        r"\b(assign|assignment|assigned|transferred|transfer|transferable)\b", q
    )) and bool(re.search(r"\b(agreement|contract)\b", q))

    if asks_assignment:
        agreement_assignment = (
            bool(re.search(
                r"\b(?:assign|assignment|transfer|transferred|transferring)"
                r"\s+(?:this|the)\s+(?:agreement|contract)\b", t
            ))
            or bool(re.search(
                r"\b(?:agreement|contract)\b.{0,100}"
                r"\b(?:be\s+)?(?:assigned|transferred)\b", t
            ))
            or bool(re.search(
                r"\b(?:rights|obligations)\s+under\s+(?:this|the)\s+"
                r"(?:agreement|contract)\b.{0,120}"
                r"\b(?:transfer|transferred|hand(?:ing)?\s+over|assign)\b", t
            ))
        )

        if not agreement_assignment:
            return False

    # Commercial exclusivity is different from exclusive court jurisdiction.
    asks_commercial_exclusivity = (
        "exclusiv" in q
        and bool(re.search(
            r"\b(deal|supply|purchase|sell|distribute|market)\b", q
        ))
    )

    if asks_commercial_exclusivity:
        commercial_exclusivity = (
            bool(re.search(
                r"\b(?:purchase|buy|supply|sell|distribute|market)\b"
                r".{0,100}\bexclusiv\w*\b", t
            ))
            or bool(re.search(
                r"\bexclusiv\w*\b.{0,100}"
                r"\b(?:purchase|buy|supply|sell|distribute|market|rights)\b", t
            ))
            or bool(re.search(
                r"\b(?:one and only|only)\s+source\b", t
            ))
            or bool(re.search(
                r"\bnot\s+buy\b.{0,100}\banyone else\b", t
            ))
            or bool(re.search(
                r"\bnot\s+sell\b.{0,100}\bany other buyer\b", t
            ))
        )

        if not commercial_exclusivity:
            return False

    # A contractual license grant must identify a grant to a recipient.
    # Merely obtaining, maintaining, terminating, or surviving licenses
    # does not establish what license is granted and to whom.
    asks_license_grant = (
        bool(re.search(r"\blicen[cs]e\b", q))
        and bool(re.search(r"\b(grant|granted|granting)\b", q))
    )

    if asks_license_grant:
        operative_license_grant = (
            bool(re.search(
                r"\b(?:grant|grants|granted)\s+to\s+"
                r"[a-z][\w&.'-]*(?:\s+[a-z][\w&.'-]*){0,3}"
                r".{0,120}\blicen[cs]es?\b", t
            ))
            or bool(re.search(
                r"\blicen[cs]es?\b.{0,100}"
                r"\bgranted\s+to\s+[a-z]", t
            ))
            or bool(re.search(
                r"\bgrant\w*\b.{0,100}\blicen[cs]es?\b"
                r".{0,100}\bto\s+[a-z]", t
            ))
        )

        if not operative_license_grant:
            return False

    # An agreement's expiration is different from obligations continuing
    # after expiration or termination.
    asks_expiration = (
        bool(re.search(
            r"\b(expire|expires|expired|expiration|expiry)\b", q
        ))
        or (
            bool(re.search(r"\b(when|date)\b", q))
            and bool(re.search(r"\b(end|ends)\b", q))
        )
    )

    if asks_expiration:
        expiration_word = (
            r"(?:expir(?:e|es|ed|ation)|expiry)"
        )
        agreement_reference = r"\b(?:agreement|contract|term)\b"

        actual_expiration = (
            bool(re.search(
                agreement_reference + r".{0,120}\b" +
                expiration_word + r"\b", t
            ))
            or bool(re.search(
                r"\b" + expiration_word + r"\b.{0,120}" +
                agreement_reference, t
            ))
            or bool(re.search(
                r"\b(?:agreement|contract)\b.{0,100}"
                r"\b(?:shall|will)\s+(?:end|terminate)\b"
                r".{0,100}\b(?:on|upon)\b", t
            ))
            or bool(re.search(
                r"\b(?:term|agreement|contract)\b.{0,80}"
                r"\b(ends?|ending)\s+on\b", t
            ))
        )

        if not actual_expiration:
            return False

    # Renewal questions require an automatic renewal mechanism.
    asks_automatic_renewal = (
        bool(re.search(r"\brenew\w*\b", q))
        and bool(re.search(r"\bautomatically\b", q))
    )

    if asks_automatic_renewal:
        automatic_renewal_mechanism = (
            bool(re.search(
                r"\bautomatically\s+(?:renew|renewed|renews)\b"
                r".{0,120}\b(?:successive|additional|one|two|three|\d+)\b"
                r".{0,40}\b(?:years?|months?|terms?|periods?)\b",
                t
            ))
            or bool(re.search(
                r"\b(?:renew|renewed|renews)\b.{0,80}\bautomatically\b"
                r".{0,100}\b(?:successive|additional)\b.{0,40}\b(?:terms?|periods?)\b",
                t
            ))
        )

        if not automatic_renewal_mechanism:
            return False

    # Post-termination services require an express surviving service obligation.
    asks_post_termination_services = (
        bool(re.search(r"\b(after|following|upon|post)\b", q))
        and bool(re.search(r"\btermination\b", q))
        and bool(re.search(r"\b(services?|support|assistance|transition)\b", q))
    )

    if asks_post_termination_services:
        post_termination_duty = (
            bool(re.search(r"\b(?:after|following|upon)\s+(?:the\s+)?termination\b", t))
            and bool(re.search(
                r"\b(?:services?|support|assistance|transition|cooperation)\b", t
            ))
        )

        if not post_termination_duty:
            return False

    # Termination for convenience is distinct from termination for breach.
    asks_termination_for_convenience = (
        bool(re.search(r"\bterminat\w*\b", q))
        and bool(re.search(r"\b(without cause|for convenience|any reason|no cause)\b", q))
    )

    if asks_termination_for_convenience:
        convenience_right = bool(re.search(
            r"\b(?:without cause|for convenience|for any reason|at any time without cause|without needing to establish cause)\b",
            t
        ))

        if not convenience_right:
            return False

    # Warranty duration requires an actual period tied to the warranty.
    asks_warranty_duration = (
        bool(re.search(r"\bwarrant\w*\b", q))
        and bool(re.search(r"\b(how long|duration|period|last|length)\b", q))
    )

    if asks_warranty_duration:
        has_warranty_period = bool(re.search(
            r"(?:\bwarrant\w*\b.{0,120}\b(?:for\s+(?:a\s+)?period\s+of\s+)?(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten|twelve|twenty-four)\s+(?:days?|months?|years?)\b|"
            r"\bwarranty\b.{0,60}\b(?:period|term|duration)\b.{0,60}\b(?:\d+|one|two|three|six|twelve)\s+(?:days?|months?|years?)\b)",
            t
        ))

        if not has_warranty_period:
            return False

    # Third-party enforcement is different from merely mentioning a third party.
    asks_third_party_enforcement = (
        bool(re.search(r"\b(enforce|enforceable|enforcement)\b", q))
        and bool(re.search(r"\b(party|person|agreement|contract)\b", q))
    )

    if asks_third_party_enforcement:
        explicit_enforcement = bool(re.search(
            r"(?:\benforc\w*.{0,100}\b(?:third[- ]party|other persons?|nonpart(?:y|ies))\b|"
            r"\b(?:third[- ]party|other persons?|nonpart(?:y|ies))\b.{0,100}\benforc\w*)",
            t
        ))

        if not explicit_enforcement:
            return False

    # Effective date questions must refer to the agreement becoming effective.
    asks_effective_date = (
        bool(re.search(r"\beffective\b", q))
        and bool(re.search(r"\b(date|when|takes effect)\b", q))
    )

    if asks_effective_date:
        agreement_effective_date = (
            bool(re.search(
                r"\b(?:this|the)\s+(?:agreement|contract)\b.{0,100}"
                r"\b(?:become|becomes|became|is|shall be|will be)\s+effective\b",
                t
            ))
            or bool(re.search(
                r"\beffective\s+date\b.{0,100}"
                r"\b(?:agreement|contract)\b",
                t
            ))
        )

        if not agreement_effective_date:
            return False
    return True

def lexical_rerank(plan: QueryPlan, candidates: list[Retrieved], fused: dict[str, float]) -> list[Retrieved]:
    """Re-score candidates by reading query and chunk together:
    0.50 concept coverage + 0.20 phrase (bigram) overlap + 0.15 exact numbers/IDs + 0.15 fused rank.
    The weights are a starting point; Phase 14 evaluates and tunes them."""
    q_terms = terms(plan.rewritten)
    q_bigrams = set(zip(q_terms, q_terms[1:]))
    q_numbers = numbers_in(plan.rewritten)
    top_fused = max(fused.values(), default=1.0) or 1.0
    out = []
    for c in candidates:
        c_terms = terms(c.chunk.text + " " + (c.chunk.section or ""))
        c_set = set(c_terms)
        cov = coverage(plan.groups, c_set)
        bi = len(q_bigrams & set(zip(c_terms, c_terms[1:]))) / len(q_bigrams) if q_bigrams else 0.0
        num = len(q_numbers & numbers_in(c.chunk.text)) / len(q_numbers) if q_numbers else 0.0
        score = 0.50 * cov + 0.20 * bi + 0.15 * num + 0.15 * (fused.get(c.chunk.chunk_id, 0.0) / top_fused)
        score += _license_grant_adjustment(plan, c.chunk.text)
        out.append(Retrieved(c.chunk, score, c.dense, c.bm25, cov))
    return sorted(out, key=lambda r: (-r.score, r.chunk.document_id, r.chunk.chunk_index))


def deduplicate(hits: list[Retrieved], threshold: float = 0.8) -> list[Retrieved]:
    """Drop chunks that are near-copies of a better-ranked chunk (overlap, repeated boilerplate)."""
    kept: list[tuple[Retrieved, set]] = []
    for h in hits:
        sh = shingles(h.chunk.text)
        if not any(jaccard(sh, k) >= threshold for _, k in kept):
            kept.append((h, sh))
    return [h for h, _ in kept]


class HybridRetriever:
    def __init__(self, store: VectorStore, embedder: Embedder, keyword: BM25Index, *,
                 min_coverage: float = 0.5, min_dense: float | None = None):
        self.store, self.embedder, self.keyword = store, embedder, keyword
        self.min_coverage, self.min_dense = min_coverage, min_dense

    def retrieve(self, question: str, workspace_id: str, *, top_k: int = 6, flt: SearchFilter | None = None,
                 rewritten: str | None = None, known_documents: dict[str, str] | None = None,
                 per_document_cap: int | None = None, mode: str = "hybrid") -> RetrievalResult:
        """mode="hybrid": full pipeline. mode="dense": basic RAG (vector search only, no threshold)."""
        if not workspace_id:
            raise ValueError("workspace_id is required")
        t0 = time.perf_counter()
        plan = build_plan(question, rewritten, known_documents)
        if plan.document_hints and not (flt and flt.document_ids):
            flt = SearchFilter(tuple(plan.document_hints), flt.doc_types if flt else None,
                               flt.page_min if flt else None, flt.page_max if flt else None)
        pool = max(top_k * 4, 20)
        dense_hits = self.store.search(self.embedder.embed_query(plan.rewritten), workspace_id, pool, flt)
        t1 = time.perf_counter()
        dense = {h.chunk.chunk_id: h.score for h in dense_hits}

        if mode == "dense":
            hits = [Retrieved(h.chunk, h.score, dense=h.score) for h in dense_hits[:top_k]]
            conf = round(max((h.score for h in hits), default=0.0), 4)
            return RetrievalResult(plan, hits, conf, bool(hits), {"dense_ms": (t1 - t0) * 1000})

        sparse = self.keyword.search(plan.search_terms, workspace_id, pool,
                                     document_ids=flt.document_ids if flt else None, doc_types=flt.doc_types if flt else None,
                                     page_min=flt.page_min if flt else None, page_max=flt.page_max if flt else None)
        t2 = time.perf_counter()
        bm25 = {c.chunk_id: s for c, s in sparse}
        by_id = {h.chunk.chunk_id: h.chunk for h in dense_hits} | {c.chunk_id: c for c, _ in sparse}
        fused = rrf_fuse([[h.chunk for h in dense_hits], [c for c, _ in sparse]])
        pool_hits = [Retrieved(by_id[cid], s, dense.get(cid), bm25.get(cid)) for cid, s in fused.items()]
        ranked = deduplicate(lexical_rerank(plan, pool_hits, fused))
        if per_document_cap:        # multi-document questions: don't let one document fill every slot
            seen: dict[str, int] = {}
            balanced = []
            for h in ranked:
                seen[h.chunk.document_id] = seen.get(h.chunk.document_id, 0) + 1
                if seen[h.chunk.document_id] <= per_document_cap:
                    balanced.append(h)
            ranked = balanced
        hits = ranked[:top_k]
        confidence = round(max((h.coverage for h in hits[:3]), default=0.0), 4)
        eligible_hits = [
             h for h in hits[:3]
             if _evidence_matches_intent(
             question,
             h.chunk.text + " " + (h.chunk.section or "")
            )
        ]

        evidence_confidence = max(
            (h.coverage for h in eligible_hits),
            default=0.0
         )

        dense_ok = (
           self.min_dense is not None
           and any((h.dense or 0.0) >= self.min_dense for h in eligible_hits)
         )

        sufficient = bool(eligible_hits) and (
            evidence_confidence >= self.min_coverage or dense_ok
         )
        t3 = time.perf_counter()
        timings = {"dense_ms": (t1 - t0) * 1000, "keyword_ms": (t2 - t1) * 1000, "fuse_rerank_ms": (t3 - t2) * 1000}
        log.info("retrieval workspace=%s hits=%d confidence=%.2f sufficient=%s", workspace_id, len(hits), confidence, sufficient)
        return RetrievalResult(plan, hits, confidence, sufficient, timings)

            # ---------------- legal evidence intent regression ----------------

    def test_assignment_rejects_intellectual_property_assignment():
        question = "may this agreement be assigned or transferred to another party, and is consent required"
        text = (
            "All intellectual property created by Supplier shall be owned "
            "by Customer, and Supplier hereby assigns all such rights to Customer."
        )
        assert not _evidence_matches_intent(question, text)


    def test_assignment_accepts_agreement_transfer_restriction():
        question = "may this agreement be assigned or transferred to another party, and is consent required"
        text = (
            "Neither party may assign or transfer this Agreement without "
            "the prior written consent of the other party."
        )
        assert _evidence_matches_intent(question, text)


    def test_commercial_exclusivity_rejects_exclusive_jurisdiction():
        question = "is a party required to deal exclusively with the other party"
        text = (
            "The courts located in Georgia will have exclusive jurisdiction "
            "over any dispute, and Georgia law applies."
        )
        assert not _evidence_matches_intent(question, text)


    def test_commercial_exclusivity_accepts_exclusive_supply_clause():
        question = "is a party required to deal exclusively with the other party"
        text = (
            "Supplier shall deal exclusively with Customer and shall not "
            "supply competing customers during the term."
        )
        assert _evidence_matches_intent(question, text)


    def test_expiration_rejects_post_termination_restriction():
        question = "when does this agreement expire or end"
        text = (
            "For 3 years after this contract ends, the Supplier may not "
            "go into business against the Customer in the Territory."
        )
        assert not _evidence_matches_intent(question, text)


    def test_expiration_accepts_explicit_expiry_date():
        question = "when does this agreement expire or end"
        text = "This Agreement shall expire on December 31, 2027."
        assert _evidence_matches_intent(question, text)
