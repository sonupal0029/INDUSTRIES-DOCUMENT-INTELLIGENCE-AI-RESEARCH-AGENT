"""Compare two documents clause by clause (and key term by key term). Deterministic: the same inputs always give the same result."""
from __future__ import annotations

from app.comparison.aligner import align
from app.comparison.diffing import headline, meaning_flags, priority, topic_of, value_changes, word_diff
from app.comparison.fields import compare_fields
from app.comparison.models import ClauseChange, ClauseRef, ComparisonResult, ComparisonSummary, DocInfo
from app.comparison.segmenter import MAX_CLAUSES, segment
from app.document_processing.models import ExtractedDocument
from app.extraction.schemas import DocumentAnalysis

_PRIORITY = {"high": 0, "medium": 1, "low": 2}
_KIND = {"modified": 0, "removed": 1, "added": 2, "unchanged": 3}


def _ref(c) -> ClauseRef:
    return ClauseRef(page=c.page, section=c.section, text=c.text)


def compare_documents(a_doc: ExtractedDocument, b_doc: ExtractedDocument, a_info: tuple[str, str], b_info: tuple[str, str],
                      a_analysis: DocumentAnalysis, b_analysis: DocumentAnalysis, *, include_unchanged: bool = False,
                      max_clauses: int = MAX_CLAUSES) -> ComparisonResult:
    a, trunc_a = segment(a_doc, max_clauses)
    b, trunc_b = segment(b_doc, max_clauses)
    warnings: list[str] = []
    for name, trunc in ((a_info[1], trunc_a), (b_info[1], trunc_b)):
        if trunc:
            warnings.append(f"{name} has more than {max_clauses} clauses; only the first {max_clauses} were compared.")
    for name, n in ((a_info[1], len(a)), (b_info[1], len(b))):
        if n == 0:
            warnings.append(f"No comparable text was found in {name}.")
    if any(getattr(p, "logical", False) for d in (a_doc, b_doc) for p in d.pages):
        warnings.append("Page numbers of DOCX/TXT/CSV/XLSX files are our own grouping of the text, not printed pages.")
    if a_analysis.classification.label != b_analysis.classification.label:
        warnings.append(f"The documents look different in kind ({a_analysis.classification.label} vs {b_analysis.classification.label}).")

    pairs = align(a, b)
    sections_a = {c.section.lower() for c in a if c.section}
    sections_b = {c.section.lower() for c in b if c.section}
    shared_sections = sections_a & sections_b          # a clause only counts as 'moved' if both documents use these section names
    matched_a, matched_b = {i for i, _, _ in pairs}, {j for _, j, _ in pairs}
    changes: list[ClauseChange] = []
    unchanged = moved = 0
    for i, j, sim in pairs:
        ca, cb = a[i], b[j]
        section_changed = bool(ca.section and cb.section and ca.section.lower() != cb.section.lower()
                               and (ca.section.lower() in shared_sections or cb.section.lower() in shared_sections))
        if sim == 1.0:
            unchanged += 1
            moved += section_changed
            if include_unchanged:
                changes.append(ClauseChange(kind="unchanged", topic=topic_of(ca.text), priority="low", headline="Unchanged", a=_ref(ca), b=_ref(cb),
                                            similarity=1.0, flags=["section_changed"] if section_changed else []))
            continue
        values, flags = value_changes(ca.text, cb.text), meaning_flags(ca.text, cb.text)
        if section_changed:
            flags.append("section_changed")
        topic = topic_of(ca.text + " " + cb.text)
        sig = [f for f in flags if f != "section_changed"]
        changes.append(ClauseChange(kind="modified", topic=topic, priority=priority("modified", topic, sim, values, sig),
                                    headline=headline("modified", topic, ca.text, cb.text, values, sig), a=_ref(ca), b=_ref(cb),
                                    similarity=sim, diff=word_diff(ca.text, cb.text), value_changes=values, flags=flags))
    for i, c in enumerate(a):
        if i not in matched_a:
            t = topic_of(c.text)
            changes.append(ClauseChange(kind="removed", topic=t, priority=priority("removed", t, None, [], []), headline=headline("removed", t, c.text, None, [], []), a=_ref(c)))
    for j, c in enumerate(b):
        if j not in matched_b:
            t = topic_of(c.text)
            changes.append(ClauseChange(kind="added", topic=t, priority=priority("added", t, None, [], []), headline=headline("added", t, None, c.text, [], []), b=_ref(c)))

    def position(ch: ClauseChange) -> int:
        """Reading order: by page of A (or of B for added clauses, placed after A's clauses of that page)."""
        return ch.a.page * 10_000 if ch.a else ch.b.page * 10_000 + 5_000
    changes.sort(key=lambda ch: (_PRIORITY[ch.priority], _KIND[ch.kind], position(ch), ch.headline))

    field_changes, field_warning = compare_fields(a_analysis, b_analysis)
    if field_warning:
        warnings.append(field_warning)
    shown_fields = field_changes if include_unchanged else [f for f in field_changes if f.status != "unchanged"]
    real = [c for c in changes if c.kind != "unchanged"]
    summary = ComparisonSummary(unchanged=unchanged, modified=sum(c.kind == "modified" for c in real), added=len(b) - len(matched_b),
                                removed=len(a) - len(matched_a), high_priority=sum(c.priority == "high" for c in real),
                                unchanged_share_of_a=round(unchanged / len(a), 4) if a else 0.0)
    summary_moved = moved
    if summary_moved:
        warnings.append(f"{summary_moved} identical clause(s) now sit under a different section heading (not listed as changes).")
    return ComparisonResult(a=DocInfo(document_id=a_info[0], filename=a_info[1], clauses=len(a), doc_type=a_analysis.classification.label),
                            b=DocInfo(document_id=b_info[0], filename=b_info[1], clauses=len(b), doc_type=b_analysis.classification.label),
                            summary=summary, changes=changes, field_changes=shown_fields, warnings=warnings)
