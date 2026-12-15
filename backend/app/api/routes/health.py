from fastapi import APIRouter, Depends

from app.api.deps import get_services, get_workspace
from app.api.schemas import StatusOut
from app.services.container import AppServices

router = APIRouter()


@router.get("/health", tags=["system"])
def health() -> dict:
    """Liveness probe for Docker/Kubernetes. Public, reveals nothing about the system."""
    return {"status": "ok"}


@router.get("/api/v1/status", response_model=StatusOut, tags=["system"])
def status(workspace: str = Depends(get_workspace), services: AppServices = Depends(get_services)):
    return services.status(workspace)
