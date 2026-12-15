import asyncio

from fastapi import APIRouter, Depends, File, Response, UploadFile

from app.api.deps import get_services, get_workspace
from app.api.schemas import DocumentList, DocumentOut
from app.api.uploads import read_limited
from app.core.errors import ValidationFailure
from app.services.container import AppServices

router = APIRouter(prefix="/api/v1/documents", tags=["documents"])


@router.post("", response_model=DocumentOut, status_code=201)
async def upload_document(file: UploadFile = File(...), workspace: str = Depends(get_workspace),
                          services: AppServices = Depends(get_services)):
    """Upload and index one document. A document that could not be read comes back with status=failed and an error text."""
    if not file.filename:
        raise ValidationFailure("The upload has no filename.")
    data = await read_limited(file, services.settings.max_upload_bytes)
    record = await asyncio.to_thread(services.upload, workspace, file.filename, data)   # CPU/IO heavy: keep it off the event loop
    return DocumentOut.from_record(record)


@router.get("", response_model=DocumentList)
def list_documents(workspace: str = Depends(get_workspace), services: AppServices = Depends(get_services)):
    return DocumentList(documents=[DocumentOut.from_record(r) for r in services.list_documents(workspace)])


@router.get("/{document_id}", response_model=DocumentOut)
def get_document(document_id: str, workspace: str = Depends(get_workspace), services: AppServices = Depends(get_services)):
    return DocumentOut.from_record(services.get_document(workspace, document_id))


@router.delete("/{document_id}", status_code=204)
def delete_document(document_id: str, workspace: str = Depends(get_workspace), services: AppServices = Depends(get_services)):
    services.delete_document(workspace, document_id)
    return Response(status_code=204)
