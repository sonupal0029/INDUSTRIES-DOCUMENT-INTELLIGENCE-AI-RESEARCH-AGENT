"""In-memory report and history stores (the in-memory document registry lives in document_processing/registry.py)."""
from __future__ import annotations

import threading
import uuid
from datetime import datetime, timezone

from app.db.ports import HistoryEntry, ReportSummary
from app.reports.models import Report


class InMemoryReportStore:
    def __init__(self) -> None:
        self._items: dict[str, tuple[str, Report]] = {}          # report_id -> (workspace_id, report)
        self._lock = threading.Lock()

    def save(self, workspace_id: str, report: Report) -> str:
        report_id = str(uuid.uuid4())
        with self._lock:
            self._items[report_id] = (workspace_id, report.model_copy(deep=True))
        return report_id

    def get(self, workspace_id: str, report_id: str) -> Report | None:
        item = self._items.get(report_id)
        return item[1].model_copy(deep=True) if item and item[0] == workspace_id else None       # never leak across workspaces

    def list(self, workspace_id: str, limit: int = 50) -> list[ReportSummary]:
        with self._lock:
            rows = [(rid, r) for rid, (ws, r) in self._items.items() if ws == workspace_id]
        rows.sort(key=lambda x: x[1].generated_at, reverse=True)
        return [ReportSummary(report_id=rid, kind=r.kind, title=r.title, created_at=r.generated_at, sources=len(r.sources)) for rid, r in rows[:limit]]

    def delete(self, workspace_id: str, report_id: str) -> bool:
        with self._lock:
            item = self._items.get(report_id)
            if not item or item[0] != workspace_id:
                return False
            del self._items[report_id]
            return True


class InMemoryHistoryStore:
    def __init__(self, max_per_workspace: int = 1000) -> None:
        self._items: dict[str, list[HistoryEntry]] = {}
        self._max = max_per_workspace
        self._lock = threading.Lock()

    def add(self, workspace_id: str, entry: HistoryEntry) -> str:
        entry = entry.model_copy(update={"entry_id": str(uuid.uuid4()), "workspace_id": workspace_id, "created_at": datetime.now(timezone.utc)}, deep=True)
        with self._lock:
            items = self._items.setdefault(workspace_id, [])
            items.append(entry)
            del items[:-self._max]                               # bounded: oldest entries fall off
        return entry.entry_id

    def list(self, workspace_id: str, limit: int = 50, offset: int = 0) -> list[HistoryEntry]:
        with self._lock:
            items = list(reversed(self._items.get(workspace_id, [])))      # newest first
        return [e.model_copy(deep=True) for e in items[offset:offset + limit]]

    def clear(self, workspace_id: str) -> int:
        with self._lock:
            return len(self._items.pop(workspace_id, []))
