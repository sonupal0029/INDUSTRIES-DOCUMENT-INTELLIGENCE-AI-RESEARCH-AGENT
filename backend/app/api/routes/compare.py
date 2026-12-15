from fastapi import APIRouter, Depends

from app.api.deps import get_services, get_workspace
from app.api.schemas import CompareRequest
from app.comparison.models import ComparisonResult
from app.services.container import AppServices

router = APIRouter(prefix="/api/v1", tags=["comparison"])


@router.post("/compare", response_model=ComparisonResult)
def compare_documents(
    request: CompareRequest,
    workspace: str = Depends(get_workspace),
    services: AppServices = Depends(get_services),
):
    """Compare two indexed documents. A is earlier; B is later."""
    return services.compare(
        workspace,
        request.document_a,
        request.document_b,
        include_unchanged=request.include_unchanged,
    )
