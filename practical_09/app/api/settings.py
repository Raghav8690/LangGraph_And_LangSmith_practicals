"""Runtime LLM model selection endpoints."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

from app.api.schemas import LlmModelItem, LlmPreferenceRequest, LlmStatus
from app.services.llm_service import llm_service

router = APIRouter(prefix="/settings", tags=["settings"])


def _status() -> LlmStatus:
    raw = llm_service.status()
    return LlmStatus(
        configured_count=raw["configured_count"],
        providers=raw["providers"],
        active_provider=raw["active_provider"],
        preferred_provider=raw["preferred_provider"],
        models=[LlmModelItem(**item) for item in raw["models"]],
    )


@router.get("/llm", response_model=LlmStatus)
def get_llm_status():
    """List configured models plus the current preferred/active selection."""
    return _status()


@router.put("/llm", response_model=LlmStatus)
def set_llm_preference(payload: LlmPreferenceRequest):
    """Pin a configured provider/model as the first choice for future calls."""
    if not llm_service.set_preferred(payload.label):
        raise HTTPException(status_code=400, detail=f"Unknown model label: {payload.label}")
    return _status()


@router.delete("/llm", response_model=LlmStatus)
def clear_llm_preference():
    """Clear the pinned model and fall back to the configured fallback order."""
    llm_service.clear_preferred()
    return _status()
