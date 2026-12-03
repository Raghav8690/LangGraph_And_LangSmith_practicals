"""FastAPI application entrypoint."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.api import chat, documents, images, memories
from app.api import settings as settings_api
from app.core.config import settings
from app.database import repository as repo
from app.database.connection import session_scope
from app.memory.manager import memory_manager
from app.memory.vector_store import memory_vector_store
from app.rag.pipeline import rag_pipeline
from app.rag.vector_store import rag_vector_store
from app.services.llm_service import llm_service
from app.services.ocr_service import ocr_service

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Initialize SQLite schema, default user, and verify both FAISS indexes."""
    repo.init_db()
    with session_scope() as db:
        repo.ensure_default_user(db, settings.default_user_id)
        memory_manager.ensure_index_consistency(db)
        rag_pipeline.ensure_index_consistency(db)
    llm_service.load_preference()
    yield


app = FastAPI(
    title="ChittiRobo",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(chat.router)
app.include_router(memories.router)
app.include_router(documents.router)
app.include_router(images.router)
app.include_router(settings_api.router)


@app.get("/health")
def health_check():
    """Return service status, LLM fallback chain, and dual FAISS vector counts."""
    return {
        "status": "ok",
        "llm": llm_service.status(),
        "indexes": {
            "memory_vectors": memory_vector_store.total_vectors,
            "rag_vectors": rag_vector_store.total_vectors,
        },
        "embedding_model": settings.embedding_model_name,
        "ocr": ocr_service.check_available(),
    }


frontend_dist = Path(__file__).resolve().parents[1] / "frontend" / "dist"
if frontend_dist.is_dir():
    app.mount("/", StaticFiles(directory=str(frontend_dist), html=True), name="frontend")
