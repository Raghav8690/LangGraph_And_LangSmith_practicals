"""Document upload, listing, deletion, and RAG index management endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from sqlalchemy.orm import Session

from app.api.schemas import DocumentItem
from app.core.config import settings
from app.database import repository as repo
from app.database.connection import get_db
from app.rag.pipeline import rag_pipeline

router = APIRouter(prefix="/documents", tags=["documents"])


@router.post("/upload", response_model=list[DocumentItem])
async def upload_documents_endpoint(
    files: list[UploadFile] = File(...),
    db: Session = Depends(get_db),
):
    """Upload one or more .pdf / .docx files and trigger the RAG ingestion pipeline."""
    if not files:
        raise HTTPException(status_code=400, detail="No files provided.")

    ingested: list[DocumentItem] = []
    for upload in files:
        filename = upload.filename or "document"
        raw_bytes = await upload.read()
        try:
            doc = rag_pipeline.ingest_bytes(
                db,
                user_id=settings.default_user_id,
                filename=filename,
                content_bytes=raw_bytes,
            )
            ingested.append(
                DocumentItem(
                    id=doc.id,
                    filename=doc.filename,
                    file_type=doc.file_type,
                    chunk_count=doc.chunk_count,
                    created_at=doc.created_at,
                )
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
    return ingested


@router.get("", response_model=list[DocumentItem])
def list_documents_endpoint(db: Session = Depends(get_db)):
    """List all uploaded documents."""
    docs = repo.list_documents(db, settings.default_user_id)
    return [
        DocumentItem(
            id=d.id,
            filename=d.filename,
            file_type=d.file_type,
            chunk_count=d.chunk_count,
            created_at=d.created_at,
        )
        for d in docs
    ]


@router.delete("/{document_id}")
def delete_document_endpoint(document_id: str, db: Session = Depends(get_db)):
    """Delete a document and rebuild rag.index."""
    deleted = rag_pipeline.delete_document(
        db,
        user_id=settings.default_user_id,
        document_id=document_id,
    )
    if not deleted:
        raise HTTPException(status_code=404, detail="Document not found")
    return {"deleted": True, "id": document_id}


@router.post("/rebuild-index")
def rebuild_rag_index_endpoint(db: Session = Depends(get_db)):
    """Rebuild rag.index from all document chunks in SQLite."""
    total = rag_pipeline.rebuild_index(db)
    return {"rebuilt": True, "indexed_vectors": total}
