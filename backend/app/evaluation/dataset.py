"""Reading CUAD (and anything shaped like it) into contracts and evaluation items.

Supported inputs:
  * CUAD_v1.json              - SQuAD 2.0 layout: {"data":[{"title", "paragraphs":[{"context", "qas":[{"id","question","answers":[{"text","answer_start"}],"is_impossible"}]}]}]}
  * flat rows (JSON list or JSONL, e.g. the Hugging Face export): {"id","title","context","question","answers":{"text":[...],"answer_start":[...]}}
A question with no answers means 'this contract has no such clause' - the system should then NOT claim to have found one."""
from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.evaluation.queries import build_query

_CATEGORY = re.compile(r'related to\s+"(.+?)"\s+that should be reviewed', re.S)
_DETAILS = re.compile(r"Details:\s*(.*)$", re.S)


@dataclass(frozen=True)
class Contract:
    title: str
    text: str


@dataclass(frozen=True)
class EvalItem:
    item_id: str
    title: str
    category: str
    details: str
    golds: tuple[str, ...]           # empty = the contract has no such clause

    def query(self, style: str = "plain") -> str:
        return build_query(self.category, self.details, style)


class DatasetError(ValueError):
    pass


def parse_question(question: str, item_id: str = "") -> tuple[str, str]:
    """(category, details) from CUAD's question text; falls back to the id suffix ('<title>__<Category>')."""
    m = _CATEGORY.search(question)
    category = m.group(1).strip() if m else (item_id.rsplit("__", 1)[-1].strip() if "__" in item_id else question.strip())
    d = _DETAILS.search(question)
    return category, (d.group(1).strip() if d else "")


def _golds(answers: Any) -> tuple[str, ...]:
    """answers may be a list of {"text":..} or {"text":[...], "answer_start":[...]}; blanks are dropped, duplicates kept once."""
    if isinstance(answers, dict):
        texts = answers.get("text", [])
        texts = [texts] if isinstance(texts, str) else list(texts)
    else:
        texts = [a.get("text", "") if isinstance(a, dict) else str(a) for a in (answers or [])]
    seen, out = set(), []
    for t in texts:
        t = (t or "").strip()
        if t and t not in seen:
            seen.add(t)
            out.append(t)
    return tuple(out)


def _rows(raw: Any):
    """Yield (title, context, id, question, answers) from either layout."""
    if isinstance(raw, dict) and "data" in raw:
        for doc in raw["data"]:
            title = (doc.get("title") or "").strip()
            for par in doc.get("paragraphs", []):
                for qa in par.get("qas", []):
                    yield title, par.get("context", ""), qa.get("id", ""), qa.get("question", ""), qa.get("answers", [])
    else:
        rows = raw if isinstance(raw, list) else [raw]
        for r in rows:
            yield (r.get("title") or "").strip(), r.get("context", ""), r.get("id", ""), r.get("question", ""), r.get("answers", [])


def load_cuad(path: str | Path) -> tuple[list[Contract], list[EvalItem]]:
    p = Path(path)
    if not p.is_file():
        raise DatasetError(f"{p} does not exist. Download CUAD_v1.zip from https://www.atticusprojectai.org/cuad and point to CUAD_v1.json inside it.")
    text = p.read_text(encoding="utf-8")
    try:
        raw = json.loads(text)
    except json.JSONDecodeError:
        raw = [json.loads(line) for line in text.splitlines() if line.strip()]          # JSON lines
    contexts: dict[str, str] = {}
    items: list[EvalItem] = []
    for title, context, item_id, question, answers in _rows(raw):
        if not title or not context or not question:
            raise DatasetError("A row is missing title, context or question - is this really a CUAD file?")
        if title in contexts and contexts[title] != context:
            raise DatasetError(f"Two different texts share the title {title!r}.")
        contexts[title] = context
        category, details = parse_question(question, item_id)
        items.append(EvalItem(item_id or f"{title}__{category}", title, category, details, _golds(answers)))
    if not items:
        raise DatasetError("No questions found in the file.")
    return [Contract(t, c) for t, c in sorted(contexts.items())], items


def select_subset(contracts: list[Contract], items: list[EvalItem], n_contracts: int | None = None, seed: int = 0,
                  categories: list[str] | None = None) -> tuple[list[Contract], list[EvalItem]]:
    """A reproducible random subset of contracts (same seed = same contracts), optionally limited to some categories."""
    chosen = list(contracts)
    if n_contracts is not None and n_contracts < len(chosen):
        chosen = sorted(random.Random(seed).sample(chosen, n_contracts), key=lambda c: c.title)
    titles = {c.title for c in chosen}
    wanted = {re.sub(r"\s+", " ", c.strip().lower()) for c in categories} if categories else None
    kept = [i for i in items if i.title in titles and (wanted is None or re.sub(r"\s+", " ", i.category.lower()) in wanted)]
    if wanted and not kept:
        known = sorted({i.category for i in items})
        raise DatasetError(f"None of the categories {sorted(wanted)} exist. Known categories: {known}")
    return chosen, kept


def dataset_stats(contracts: list[Contract], items: list[EvalItem]) -> dict:
    with_gold = [i for i in items if i.golds]
    return {"contracts": len(contracts), "questions": len(items), "with_answer": len(with_gold), "no_answer": len(items) - len(with_gold),
            "categories": len({i.category for i in items}), "gold_spans": sum(len(i.golds) for i in items),
            "avg_contract_chars": round(sum(len(c.text) for c in contracts) / max(1, len(contracts)))}
