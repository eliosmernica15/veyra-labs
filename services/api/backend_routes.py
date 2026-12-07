from __future__ import annotations

from typing import Callable

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, ConfigDict, Field

from services.api.backends import (
    BackendError,
    backend_catalog,
    configured_openai_compatible_backend,
)


class BackendCompletionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    prompt: str = Field(min_length=1, max_length=32_000)
    max_tokens: int = Field(default=128, ge=1, le=2_048)
    temperature: float = Field(default=1.0, ge=0.0, le=2.0)
    confirm_remote_data_transfer: bool = False


def build_backend_router(auth_dependency: Callable) -> APIRouter:
    router = APIRouter(prefix="/v1/backends", tags=["model-backends"])

    @router.get("")
    def list_backends(_request_id: str = Depends(auth_dependency)):
        try:
            return {"object": "list", "data": backend_catalog()}
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Configured inference backend is invalid",
            ) from exc

    @router.post("/{backend_id}/completions")
    def generate_with_backend(
        backend_id: str,
        payload: BackendCompletionRequest,
        _request_id: str = Depends(auth_dependency),
    ):
        try:
            backend = configured_openai_compatible_backend()
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Configured inference backend is invalid",
            ) from exc
        if backend is None or backend.identity.backend_id != backend_id:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Inference backend not found",
            )
        if not backend.identity.is_local and not payload.confirm_remote_data_transfer:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=(
                    "This backend sends prompt data to a remote provider; "
                    "set confirm_remote_data_transfer=true to continue"
                ),
            )
        try:
            result = backend.generate(
                payload.prompt,
                max_tokens=payload.max_tokens,
                temperature=payload.temperature,
            )
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=str(exc),
            ) from exc
        except BackendError as exc:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=str(exc),
            ) from exc
        return {
            "object": "text_completion",
            "model": result["model"],
            "backend": {
                "id": result["backend_id"],
                "provider": result["provider"],
                "is_local": result["is_local"],
                "privacy_disclosure": result["privacy_disclosure"],
            },
            "choices": [{"text": result["output"], "finish_reason": "provider"}],
            "usage": None,
            "usage_status": "not_reported_by_adapter",
        }

    return router
