from __future__ import annotations

from functools import lru_cache
import hashlib
import os
from pathlib import Path
from typing import Callable, Literal

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from pydantic import BaseModel, ConfigDict, Field

from ml.retrieval import LocalDocumentIndex, RetrievedChunk
from ml.security.untrusted_content import detect_injection, wrap_untrusted

_REPO_ROOT = Path(__file__).resolve().parents[2]
_INDEX_PATH = Path(
    os.getenv("VEYRA_RETRIEVAL_DB", str(_REPO_ROOT / "runs" / "retrieval.sqlite3"))
)


@lru_cache(maxsize=32)
def _tenant_index(tenant_id: str) -> LocalDocumentIndex:
    if not tenant_id:
        raise ValueError("tenant_id must not be empty")
    tenant_fingerprint = hashlib.sha256(tenant_id.encode("utf-8")).hexdigest()
    return LocalDocumentIndex(
        _INDEX_PATH.parent / "tenants" / f"{tenant_fingerprint}.sqlite3"
    )


def search_approved_documents(
    query: str,
    *,
    limit: int = 5,
    tenant_id: str = "local",
) -> list[RetrievedChunk]:
    return _tenant_index(tenant_id).search(query, limit=limit)


class DocumentIngestRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source_id: str = Field(min_length=1, max_length=200)
    title: str = Field(min_length=1, max_length=500)
    source_uri: str = Field(min_length=1, max_length=2000)
    license: str = Field(min_length=1, max_length=200)
    source_version: str = Field(min_length=1, max_length=200)
    category: str = Field(min_length=1, max_length=100)
    text: str = Field(min_length=1, max_length=5_000_000)
    review_status: Literal["pending", "approved", "rejected"] = "pending"


class DocumentReviewRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    review_status: Literal["approved", "rejected"]


def build_knowledge_router(
    auth_dependency: Callable,
    *,
    index: LocalDocumentIndex | None = None,
) -> APIRouter:
    router = APIRouter(prefix="/api/knowledge", tags=["knowledge"])
    auth = Depends(auth_dependency)

    def request_index(request: Request) -> LocalDocumentIndex:
        return index or _tenant_index(request.state.principal.tenant_id)

    @router.get("/documents")
    def list_documents(request: Request, _request_id: str = auth):
        return {"documents": request_index(request).list_documents()}

    @router.post("/documents", status_code=201)
    def add_document(
        payload: DocumentIngestRequest,
        request: Request,
        _request_id: str = auth,
    ):
        try:
            result = request_index(request).add_document(**payload.model_dump())
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return result

    @router.post("/documents/{source_id}/review")
    def review_document(
        source_id: str,
        payload: DocumentReviewRequest,
        request: Request,
        _request_id: str = auth,
    ):
        try:
            result = request_index(request).set_review_status(source_id, payload.review_status)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="Document not found") from exc
        return {"source_id": source_id, "review_status": result}

    @router.delete("/documents/{source_id}", status_code=204)
    def delete_document(source_id: str, request: Request, _request_id: str = auth):
        if not request_index(request).delete_document(source_id):
            raise HTTPException(status_code=404, detail="Document not found")
        return None

    @router.get("/search")
    def search_documents(
        request: Request,
        q: str = Query(min_length=1, max_length=1000),
        limit: int = Query(default=5, ge=1, le=50),
        _request_id: str = auth,
    ):
        try:
            results = request_index(request).search(q, limit=limit)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return {
            "results": [
                {
                    "source_id": item.source_id,
                    "title": item.title,
                    "source_uri": item.source_uri,
                    "license": item.license,
                    "source_version": item.source_version,
                    "content_sha256": item.content_sha256,
                    "chunk_index": item.chunk_index,
                    "text": item.text,
                    "score": item.score,
                    "trust": "untrusted_data",
                    "injection_flagged": bool(detect_injection(item.text)),
                    "untrusted_context": wrap_untrusted(
                        item.text,
                        f"retrieval:{item.source_id}/{item.title} (sha256={item.content_sha256[:12]})",
                    ),
                }
                for item in results
            ],
            "retrieval_used": bool(results),
            "verification_status": "retrieved_unverified",
        }

    return router
