
"""The RAG pipeline.

Advanced (default): rewrite -> hybrid retrieval -> sufficiency check -> context -> LLM -> verify citations
Basic (advanced=False): vector search only -> context -> LLM, no rewrite/rerank/threshold/verification.
  (Basic exists so you can SEE what the advanced steps add.)

Modes of the answer:
  "llm"        a configured model wrote the answer from the retrieved sources
  "extractive" no model configured: the best-matching source sentences are returned verbatim
               with citations. It is labelled as such and is never presented as an AI answer.
"""
from __future__ import annotations

import logging
import re
from typing import AsyncIterator

from pydantic import BaseModel, Field

from app.llm.providers import LLMProvider
from app.rag.citations import Citation, Verification, build_citations, verify_answer
from app.rag.context import NOT_FOUND, PROMPT_VERSION, SYSTEM_PROMPT, Context, assemble_context
from app.rag.query import REWRITE_PROMPT, coverage, valid_rewrite
from app.rag.retriever import HybridRetriever, Retrieved
from app.rag.text_utils import sentences, terms
from app.vectorstore.base import SearchFilter

log = logging.getLogger(__name__)


class RagAnswer(BaseModel):
    question: str
    answer: str
    found: bool
    mode: str
    pipeline: str
    confidence: float
    citations: list[Citation] = Field(default_factory=list)
    verification: Verification | None = None
    warnings: list[str] = Field(default_factory=list)
    injection_flags: list[str] = Field(default_factory=list)
    rewritten_query: str = ""
    prompt_version: str = PROMPT_VERSION
    model: str | None = None


def extractive_answer(
    question_groups,
    used: list[Retrieved],
    max_sentences: int = 3,
) -> str:
    """Select source sentences that answer the main intent of the question."""
    if not question_groups:
        return NOT_FOUND

    has_identifier = any(
        any(any(ch.isdigit() for ch in term) for term in group)
        for group in question_groups
    )

    asks_for_amount = any(
        group & {"total", "amount"} for group in question_groups
    )
    asks_for_payment = any(
        group & {"pay", "paid", "payment", "payable"}
        for group in question_groups
    )
    asks_for_cancellation = any(
        group & {"cancel", "cancellation", "terminate", "termination"}
        for group in question_groups
    )

    weights = []
    for group in question_groups:
        if any(any(ch.isdigit() for ch in term) for term in group):
            weights.append(0.15)
        elif has_identifier and group & {"inv", "invoiceid"}:
            weights.append(0.15)
        elif group & {"total", "amount"}:
            weights.append(4.0)
        elif group & {"pay", "paid", "payment", "payable"} and asks_for_payment:
            weights.append(3.0)
        elif group & {"cancel", "cancellation", "terminate", "termination"} and asks_for_cancellation:
            weights.append(3.0)
        elif group & {"notice", "notification"} and asks_for_cancellation:
            weights.append(2.0)
        elif group & {"invoice", "invoices", "bill", "billing"} and asks_for_payment:
            weights.append(2.0)
        else:
            weights.append(0.5)

    total_weight = sum(weights)
    scored: list[tuple[float, int, int, str]] = []

    for i, hit in enumerate(used, start=1):
        for j, sent in enumerate(sentences(hit.chunk.text)):
            sent_terms = set(terms(sent))

            if len(sent.split()) < 4 and not any(ch.isdigit() for ch in sent):
                continue

            if (
                sent_terms & {"leave", "vacation", "holiday"}
                and not any(
                    group & {"leave", "vacation", "holiday"}
                    for group in question_groups
                )
            ):
                continue

            if asks_for_amount and (
                sent_terms & {"invoice", "inv", "date", "dated", "bill"}
                and not sent_terms & {"total", "amount", "subtotal", "tax"}
            ):
                continue

            # Payment answers must contain an actual payment-related term.
            if asks_for_payment and not (
                sent_terms & {"pay", "paid", "payment", "payable"}
            ):
                continue

            # Cancellation answers must contain termination-related evidence.
            if asks_for_cancellation and not (
                sent_terms
                & {
                    "cancel",
                    "cancellation",
                    "terminate",
                    "termination",
                    "terminated",
                }
            ):
                continue

            score = sum(
                weight
                for group, weight in zip(question_groups, weights)
                if group & sent_terms
            ) / total_weight

            if score > 0:
                scored.append((score, -i, -j, sent))

    scored.sort(reverse=True)

    picked = []
    seen = set()

    for score, neg_i, _, sent in scored:
        if sent not in seen:
            seen.add(sent)
            picked.append(f"{sent.strip().rstrip('.')} [S{-neg_i}].")

        if len(picked) >= max_sentences:
            break

    return " ".join(picked) if picked else NOT_FOUND


class RagPipeline:
    def __init__(
        self,
        retriever: HybridRetriever,
        llm: LLMProvider | None = None,
        *,
        top_k: int = 6,
        token_budget: int = 3000,
        advanced: bool = True,
        per_document_cap: int | None = 3,
    ):
        self.retriever = retriever
        self.llm = llm
        self.top_k = top_k
        self.token_budget = token_budget
        self.advanced = advanced
        self.per_document_cap = per_document_cap

    # ------------------------------------------------------------------ steps

    async def _rewrite(
        self,
        question: str,
        history: list[dict] | None,
    ) -> str | None:
        """Turn a follow-up into a standalone query. Needs an LLM."""
        if not (self.llm and history):
            return None

        convo = "\n".join(
            f"{message['role']}: {message['content']}"
            for message in history[-6:]
        )

        try:
            out = (
                await self.llm.complete(
                    [
                        {"role": "system", "content": REWRITE_PROMPT},
                        {
                            "role": "user",
                            "content": (
                                f"Conversation:\n{convo}\n\n"
                                f"Latest question: {question}"
                            ),
                        },
                    ]
                )
            ).strip()
        except Exception as exc:
            log.warning("query rewrite failed: %s", exc)
            return None

        return out if valid_rewrite(question, out) else None

    def _retrieve(
        self,
        question,
        workspace_id,
        flt,
        known_documents,
        rewritten,
    ):
        return self.retriever.retrieve(
            question,
            workspace_id,
            top_k=self.top_k,
            flt=flt,
            rewritten=rewritten,
            known_documents=known_documents,
            per_document_cap=(
                self.per_document_cap if self.advanced else None
            ),
            mode="hybrid" if self.advanced else "dense",
        )

    def _messages(
        self,
        question: str,
        ctx: Context,
        history: list[dict] | None,
    ) -> list[dict]:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT}
        ]

        messages += [
            {"role": message["role"], "content": message["content"]}
            for message in (history or [])[-6:]
        ]

        messages.append(
            {
                "role": "user",
                "content": f"{ctx.text}\n\nQuestion: {question}",
            }
        )

        return messages

    def _result(
        self,
        question,
        res,
        ctx: Context | None,
        raw: str,
        mode: str,
    ) -> RagAnswer:
        name = (
            self.llm.model
            if self.llm and mode == "llm"
            else None
        )

        base = dict(
            question=question,
            mode=mode,
            pipeline="advanced" if self.advanced else "basic",
            confidence=res.confidence,
            rewritten_query=res.plan.rewritten,
            model=name,
            injection_flags=ctx.flagged if ctx else [],
        )

        if ctx is None:
            return RagAnswer(
                answer=NOT_FOUND,
                found=False,
                **base,
            )

        warnings = (
            [f"{ctx.dropped} chunk(s) left out because of the context budget"]
            if ctx.dropped
            else []
        )

        if not self.advanced:
            cites = build_citations(ctx.used)
            return RagAnswer(
                answer=raw,
                found=raw.strip() != NOT_FOUND,
                citations=cites,
                warnings=warnings,
                **base,
            )

        verification = verify_answer(raw, ctx.used)

        if (
            verification.unsupported_sentences
            or verification.uncited_sentences
            or verification.invalid_labels
        ):
            warnings.append(
                f"removed {len(verification.unsupported_sentences)} unsupported, "
                f"{len(verification.uncited_sentences)} uncited sentence(s); "
                f"invalid labels: {verification.invalid_labels or 'none'}"
            )

        # Allow a verified extractive fallback for:
        # 1. Responses containing only uncited claims, with no unsupported claims
        #    or invented citation labels.
        # 2. Invoice-total questions, where the LLM's answer may be unsupported.
        #
        # The fallback is independently checked by verify_answer().
        question_terms = set(terms(question))

        is_invoice_total_question = (
            "invoice" in question_terms
            and bool({"total", "amount"} & question_terms)
        )

        can_use_uncited_fallback = (
            bool(verification.uncited_sentences)
            and not verification.unsupported_sentences
            and not verification.invalid_labels
        )

        if (
            mode == "llm"
            and verification.cleaned_answer == NOT_FOUND
            and (
                can_use_uncited_fallback
                or is_invoice_total_question
            )
        ):
            fallback = extractive_answer(
                res.plan.groups,
                ctx.used,
            )

            fallback_verification = verify_answer(
                fallback,
                ctx.used,
            )

            if fallback_verification.cleaned_answer != NOT_FOUND:
                verification = fallback_verification
                warnings.append(
                    "LLM answer rejected; used verified extractive fallback."
                )

        found = verification.cleaned_answer != NOT_FOUND

        used_labels = set(
            re.findall(
                r"\[(S\d+)\]",
                verification.cleaned_answer,
            )
        )

        citations = (
            [
                citation
                for citation in build_citations(ctx.used)
                if citation.label in used_labels
            ]
            if found
            else []
        )

        return RagAnswer(
            answer=verification.cleaned_answer,
            found=found,
            citations=citations,
            verification=verification,
            warnings=warnings,
            **base,
        )

    # ----------------------------------------------------------------- public

    async def answer(
        self,
        question: str,
        workspace_id: str,
        *,
        flt: SearchFilter | None = None,
        known_documents: dict[str, str] | None = None,
        history: list[dict] | None = None,
    ) -> RagAnswer:
        rewritten = (
            await self._rewrite(question, history)
            if self.advanced
            else None
        )

        res = self._retrieve(
            question,
            workspace_id,
            flt,
            known_documents,
            rewritten,
        )

        if not res.sufficient:
            return self._result(
                question,
                res,
                None,
                NOT_FOUND,
                "llm" if self.llm else "extractive",
            )

        ctx = assemble_context(
            res.hits,
            self.token_budget,
        )

        if self.llm is None:
            return self._result(
                question,
                res,
                ctx,
                extractive_answer(res.plan.groups, ctx.used),
                "extractive",
            )

        raw = await self.llm.complete(
            self._messages(question, ctx, history)
        )

        return self._result(
            question,
            res,
            ctx,
            raw,
            "llm",
        )

    async def stream(
        self,
        question: str,
        workspace_id: str,
        *,
        flt=None,
        known_documents=None,
        history=None,
    ) -> AsyncIterator[dict]:
        """Yield status, provisional tokens, and a verified final answer."""
        rewritten = (
            await self._rewrite(question, history)
            if self.advanced
            else None
        )

        res = self._retrieve(
            question,
            workspace_id,
            flt,
            known_documents,
            rewritten,
        )

        yield {
            "type": "status",
            "stage": "retrieved",
            "hits": len(res.hits),
            "confidence": res.confidence,
        }

        if not res.sufficient:
            result = self._result(
                question,
                res,
                None,
                NOT_FOUND,
                "llm" if self.llm else "extractive",
            )

            yield {
                "type": "final",
                "data": result.model_dump(),
            }
            return

        ctx = assemble_context(
            res.hits,
            self.token_budget,
        )

        if self.llm is None:
            answer = self._result(
                question,
                res,
                ctx,
                extractive_answer(res.plan.groups, ctx.used),
                "extractive",
            )

            yield {
                "type": "token",
                "text": answer.answer,
            }

            yield {
                "type": "final",
                "data": answer.model_dump(),
            }
            return

        buffer = []

        async for piece in self.llm.stream(
            self._messages(question, ctx, history)
        ):
            buffer.append(piece)

            yield {
                "type": "token",
                "text": piece,
            }

        yield {
            "type": "final",
            "data": self._result(
                question,
                res,
                ctx,
                "".join(buffer),
                "llm",
            ).model_dump(),
        }
