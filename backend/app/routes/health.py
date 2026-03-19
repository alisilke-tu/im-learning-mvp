"""
health.py – /health endpoint
"""

from fastapi import APIRouter
from pydantic import BaseModel

from backend.rag.retrieval import index_is_available

router = APIRouter()


class HealthResponse(BaseModel):
    status: str
    index_ready: bool


@router.get("/health", response_model=HealthResponse, tags=["health"])
def health_check() -> HealthResponse:
    """
    Returns the API status and whether the knowledge index is ready.
    A 200 response with ``index_ready: false`` means the ingestion pipeline
    has not been run yet (or the index files are missing).
    """
    return HealthResponse(
        status="ok",
        index_ready=index_is_available(),
    )
