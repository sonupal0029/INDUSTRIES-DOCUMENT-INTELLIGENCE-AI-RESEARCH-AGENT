import asyncio
import json
import re
import logging

from fastapi import APIRouter, Depends, Response
from fastapi.responses import StreamingResponse

from app.api.deps import get_services, get_workspace
from app.api.schemas import (
    AskRequest, HistoryEntryOut, ReportRequest, ReportSummaryOut,
    SearchRequest, SearchResponse,
)
from app.core.errors import AppError
from app.rag.pipeline import RagAnswer
from app.reports.render import render, safe_filename
from app.services.container import AppServices
from app.agents.state import AgentResult

log = logging.getLogger(__name__)
router = APIRouter(prefix="/api/v1", tags=["question answering"])


def _history(req: AskRequest) -> list[dict]:
    return [m.model_dump() for m in req.history]


@router.post("/search", response_model=SearchResponse)
def search(req: SearchRequest, workspace: str = Depends(get_workspace), services: AppServices = Depends(get_services)):
    """Retrieval only (no answer): shows exactly which passages the system finds. Useful for debugging."""
    r = services.search(workspace, req.query, req.top_k, req.document_ids, req.page_min, req.page_max)
    return SearchResponse(query=r.query, confidence=r.confidence, sufficient=r.sufficient, hits=r.hits)


@router.post("/ask", response_model=RagAnswer)
async def ask(req: AskRequest, workspace: str = Depends(get_workspace), services: AppServices = Depends(get_services)):
    return await services.ask(workspace, req.question, req.document_ids, _history(req))

@router.post("/agent", response_model=AgentResult)
async def agent(
    req: AskRequest,
    workspace: str = Depends(get_workspace),
    services: AppServices = Depends(get_services),
):
    """Run the multi-agent workflow with routing, verification and citations."""
    return await services.run_agent(
        workspace, req.question, req.document_ids, _history(req)
    )


@router.post("/ask/stream")
async def ask_stream(req: AskRequest, workspace: str = Depends(get_workspace), services: AppServices = Depends(get_services)):
    """Server-Sent Events: `status`, then `token` events (provisional text), then one `final` event with the verified answer."""
    services.check_question(req.question)          # validate BEFORE the stream starts so the client gets a normal 4xx

    async def events():
        try:
            async for event in services.ask_stream(workspace, req.question, req.document_ids, _history(req)):
                yield f"data: {json.dumps(event, default=str)}\n\n"
        except AppError as exc:
            yield f"data: {json.dumps({'type': 'error', 'detail': exc.message})}\n\n"
        except Exception:
            log.exception("stream failed")
            yield f"data: {json.dumps({'type': 'error', 'detail': 'Something went wrong on the server.'})}\n\n"

    return StreamingResponse(events(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

@router.post("/reports")
async def create_report(
    req: ReportRequest,
    workspace: str = Depends(get_workspace),
    services: AppServices = Depends(get_services),
):
    """Build a document or comparison report and return it as a file download."""
    report = await services.build_report(workspace, req.kind, req.document_ids)
    report_id = services.save_report(workspace, report) if req.save else None
    out = await asyncio.to_thread(render, report, req.format)

    headers = {
        "Content-Disposition": (
            f'attachment; filename="{safe_filename(report.title, out.extension)}"'
        )
    }

    if out.warnings:
        headers["X-Report-Warning"] = re.sub(
            r"[^\x20-\x7e]", "?", out.warnings[0]
        )[:200]

    if report_id:
        headers["X-Report-Id"] = report_id

    return Response(
        content=out.content,
        media_type=out.media_type,
        headers=headers,
    )


@router.get("/reports", response_model=list[ReportSummaryOut])
def list_reports(limit: int = 50, workspace: str = Depends(get_workspace),
                 services: AppServices = Depends(get_services)):
    return services.list_reports(workspace, limit=max(1, min(limit, 200)))


@router.get("/reports/{report_id}")
async def get_report(report_id: str, format: str = "pdf",
                     workspace: str = Depends(get_workspace),
                     services: AppServices = Depends(get_services)):
    if format not in {"pdf", "html", "md", "json"}:
        from app.core.errors import ValidationFailure
        raise ValidationFailure("Report format must be pdf, html, md, or json.")
    report = services.get_report(workspace, report_id)
    out = await asyncio.to_thread(render, report, format)
    return Response(content=out.content, media_type=out.media_type,
                    headers={"Content-Disposition":
                             f'attachment; filename="{safe_filename(report.title, out.extension)}"'})


@router.delete("/reports/{report_id}")
def delete_report(report_id: str, workspace: str = Depends(get_workspace),
                  services: AppServices = Depends(get_services)):
    if not services.delete_report(workspace, report_id):
        from app.core.errors import NotFoundError
        raise NotFoundError("Report not found.")
    return {"deleted": True, "report_id": report_id}


@router.get("/history", response_model=list[HistoryEntryOut])
def list_history(limit: int = 50, offset: int = 0,
                 workspace: str = Depends(get_workspace),
                 services: AppServices = Depends(get_services)):
    return services.list_history(workspace, limit=max(1, min(limit, 200)),
                                 offset=max(0, offset))


@router.delete("/history")
def clear_history(workspace: str = Depends(get_workspace),
                  services: AppServices = Depends(get_services)):
    return {"deleted": services.clear_history(workspace)}
