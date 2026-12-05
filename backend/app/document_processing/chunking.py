"""Chunking: split each page into passages that fit an embedding model.

All splitters work with SPANS (start, end positions) into the page text instead of
copying strings. That way every chunk is an exact slice of the page, its offsets are
known for free, and overlap can never alter the text.

Chunks never cross a page boundary, so every chunk has exactly one page number
(trade-off: a clause that continues onto the next page is split in two).

Sizes: "recursive" and "structure" count CHARACTERS, "token" counts WORDS.
"""
from __future__ import annotations

import hashlib
import re
import uuid
from dataclasses import dataclass

from app.core.config import Settings
from app.document_processing.models import Chunk, ExtractedDocument

SEPARATORS = ["\n\n", "\n", ". ", "; ", ", ", " "]      # coarsest to finest
_WORD = re.compile(r"\S+")
Span = tuple[int, int]


@dataclass(frozen=True)
class ChunkingConfig:
    strategy: str = "structure"          # recursive | token | structure
    size: int = 900
    overlap: int = 120

    def __post_init__(self) -> None:
        if self.strategy not in {"recursive", "token", "structure"}:
            raise ValueError(f"Unknown chunking strategy: {self.strategy}")
        if self.size < 1 or not 0 <= self.overlap < self.size:
            raise ValueError("size must be >= 1 and 0 <= overlap < size")

    @property
    def fingerprint(self) -> str:
        return f"{self.strategy}:{self.size}:{self.overlap}"

    @classmethod
    def from_settings(cls, s: Settings) -> "ChunkingConfig":
        if s.chunk_strategy == "token":
            return cls("token", s.chunk_tokens, s.chunk_token_overlap)
        return cls(s.chunk_strategy, s.chunk_size, s.chunk_overlap)


def count_tokens(text: str) -> int:
    """Word-token count. It is an approximation: model tokenizers split words into
    pieces, so real token counts are higher (see embeddings.service.chunks_exceeding)."""
    return len(_WORD.findall(text))


# ---------------------------------------------------------------- recursive
def _segments(text: str, s: int, e: int, sep: str) -> list[Span]:
    """Cut text[s:e] after every occurrence of sep (the separator stays on the left piece)."""
    out, pos = [], s
    for m in re.finditer(re.escape(sep), text[s:e]):
        cut = s + m.end()
        if cut > pos:
            out.append((pos, cut))
            pos = cut
    if pos < e:
        out.append((pos, e))
    return out


def _hard_cut(s: int, e: int, size: int, overlap: int) -> list[Span]:
    step = max(1, size - overlap)
    return [(i, min(i + size, e)) for i in range(s, e, step)]


def _pieces(text: str, s: int, e: int, size: int, seps: list[str]) -> list[Span]:
    """Break text[s:e] into pieces that are each <= size, using the coarsest separator possible."""
    if e - s <= size:
        return [(s, e)]
    for k, sep in enumerate(seps):
        segs = _segments(text, s, e, sep)
        if len(segs) > 1:
            out: list[Span] = []
            for a, b in segs:
                out.extend(_pieces(text, a, b, size, seps[k + 1:]) if b - a > size else [(a, b)])
            return out
    return _hard_cut(s, e, size, 0)       # one giant word/string with no separators


def recursive_spans(text: str, s: int, e: int, size: int, overlap: int) -> list[Span]:
    """Greedily merge small pieces up to `size` characters; each new chunk starts with the
    last few pieces of the previous one (up to `overlap` characters)."""
    chunks: list[Span] = []
    cur: list[Span] = []
    fresh = False                          # does cur contain anything not already in a chunk?
    for piece in _pieces(text, s, e, size, SEPARATORS):
        if cur and piece[1] - cur[0][0] > size:
            chunks.append((cur[0][0], cur[-1][1]))
            keep: list[Span] = []
            for p in reversed(cur):
                if cur[-1][1] - p[0] <= overlap:
                    keep.insert(0, p)
                else:
                    break
            if keep and piece[1] - keep[0][0] > size:
                keep = []
            cur, fresh = keep, False
        cur.append(piece)
        fresh = True
    if cur and fresh:
        chunks.append((cur[0][0], cur[-1][1]))
    return chunks


# -------------------------------------------------------------------- token
def token_spans(text: str, s: int, e: int, size: int, overlap: int) -> list[Span]:
    toks = [(s + m.start(), s + m.end()) for m in _WORD.finditer(text[s:e])]
    out: list[Span] = []
    step = max(1, size - overlap)
    for i in range(0, len(toks), step):
        j = min(i + size, len(toks))
        out.append((toks[i][0], toks[j - 1][1]))
        if j == len(toks):
            break
    return out


# ---------------------------------------------------------------- structure
def is_heading(line: str) -> bool:
    """Heuristic: does this single line look like a heading?"""
    t = line.strip()
    if not t or len(t) > 90:
        return False
    if t.startswith("# "):                                              # DOCX Heading styles (Phase 3)
        return True
    if re.match(r"^(article|section|clause)\s+[\dIVX]+\b", t, re.I):
        return True
    if re.match(r"^\d+(\.\d+)*[.)]?\s+[A-Z]", t) and not t.endswith((".", ";", ",")):
        return True
    letters = [c for c in t if c.isalpha()]
    if len(letters) >= 3 and t == t.upper() and len(t) <= 80:             # ALL CAPS
        return True
    words = t.split()
    return (len(words) <= 6 and t[0].isupper() and ":" not in t and not re.search(r"\d", t)
            and not t.endswith((".", ",", ";", "?", "!")))


def sections(text: str) -> list[tuple[str | None, Span]]:
    """Split a page into (heading, span) sections. A section starts AT its heading line."""
    starts: list[tuple[int, str | None]] = [(0, None)]
    pos = 0
    for line in text.split("\n"):
        if is_heading(line):
            starts.append((pos, line.strip().lstrip("# ").strip()))
        pos += len(line) + 1
    out = []
    for i, (st, title) in enumerate(starts):
        en = starts[i + 1][0] if i + 1 < len(starts) else len(text)
        if text[st:en].strip():
            out.append((title, (st, en)))
    return out


# ------------------------------------------------------------------ driver
def _trim(text: str, s: int, e: int) -> Span | None:
    while s < e and text[s].isspace():
        s += 1
    while e > s and text[e - 1].isspace():
        e -= 1
    return (s, e) if e > s else None


def chunk_document(doc: ExtractedDocument, *, document_id: str, workspace_id: str, document_name: str,
                   config: ChunkingConfig, doc_type: str | None = None) -> list[Chunk]:
    chunks: list[Chunk] = []
    index = 0
    for page in doc.pages:
        text = page.text
        if not text.strip():
            continue
        if config.strategy == "structure":
            work = [(title, span) for title, span in sections(text)]
            spans = [(title, sp) for title, (a, b) in work for sp in recursive_spans(text, a, b, config.size, config.overlap)]
        elif config.strategy == "recursive":
            spans = [(None, sp) for sp in recursive_spans(text, 0, len(text), config.size, config.overlap)]
        else:
            spans = [(None, sp) for sp in token_spans(text, 0, len(text), config.size, config.overlap)]
        for title, (a, b) in spans:
            trimmed = _trim(text, a, b)
            if not trimmed:
                continue
            a, b = trimmed
            # Deterministic id: re-running with the same config gives the same ids (idempotent upserts).
            cid = str(uuid.uuid5(uuid.NAMESPACE_URL, f"{document_id}:{config.fingerprint}:{index}"))
            chunks.append(Chunk(chunk_id=cid, document_id=document_id, workspace_id=workspace_id,
                                document_name=document_name, chunk_index=index, page_number=page.page_number,
                                char_start=a, char_end=b, text=text[a:b], section=title, doc_type=doc_type,
                                token_count=count_tokens(text[a:b]), strategy=config.strategy,
                                config_fingerprint=config.fingerprint))
            index += 1
    return chunks


def text_fingerprint(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:12]
