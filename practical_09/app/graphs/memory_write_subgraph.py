"""Compiled Subgraph 3: Memory Extractor & Manager Agent (SQLite + memory.index)."""

from __future__ import annotations

import operator
from typing import Annotated, TypedDict

from langgraph.graph import END, START, StateGraph

from app.database import repository as repo
from app.database.connection import session_scope
from app.memory.extractor import extract_memories_from_turn
from app.memory.manager import memory_manager
from app.memory.validator import ExtractedMemoryCandidate

_EXISTING_MEMORY_LIMIT = 40


class MemoryWriteState(TypedDict):
    """State contract for the post-response Memory Write subgraph."""

    user_id: str
    user_message: str
    recent_context: list[dict[str, str]]
    source_message_id: str | None
    candidates: list[ExtractedMemoryCandidate]
    saved_memories: list[dict]
    updated_memories: list[dict]
    agent_trace: Annotated[list[dict], operator.add]


def _load_existing_memory_lines(user_id: str) -> list[str]:
    """Return a compact snapshot of active memories so the extractor reuses identity."""
    with session_scope() as db:
        rows = repo.list_memories(db, user_id, status="active")
        lines: list[str] = []
        for mem in rows[:_EXISTING_MEMORY_LIMIT]:
            entity = mem.entity or "null"
            value = " ".join((mem.memory_value or "").split())[:120]
            lines.append(
                f"- [{mem.category}] entity={entity} key={mem.memory_key} value={value}"
            )
        return lines


async def extract_candidates_node(state: MemoryWriteState) -> dict:
    """Extract and Pydantic-validate memory candidates using 4-LLM fallback."""
    existing_memories = _load_existing_memory_lines(state["user_id"])
    candidates, provider = await extract_memories_from_turn(
        user_message=state["user_message"],
        recent_context=state.get("recent_context") or state.get("history"),
        existing_memories=existing_memories,
    )
    return {
        "candidates": candidates,
        "agent_trace": [
            {
                "agent": "memory_extractor_agent",
                "status": "completed",
                "candidates": len(candidates),
                "provider": provider,
            }
        ],
    }


def _should_persist(state: MemoryWriteState) -> str:
    return "persist_memories" if state.get("candidates") else END


async def persist_memories_node(state: MemoryWriteState) -> dict:
    """Deduplicate, conservatively resolve conflicts, save to SQLite, and update FAISS."""
    with session_scope() as db:
        summary = await memory_manager.process_candidates(
            db,
            user_id=state["user_id"],
            candidates=state["candidates"],
            source_message_id=state.get("source_message_id"),
            user_message=state["user_message"],
        )
        saved = [
            {
                "id": m.id,
                "category": m.category,
                "entity": m.entity,
                "memory_key": m.memory_key,
                "memory_value": m.memory_value,
                "memory_text": m.memory_text,
                "confidence": m.confidence,
            }
            for m in summary.inserted
        ]
        updated = [
            {
                "id": m.id,
                "category": m.category,
                "entity": m.entity,
                "memory_key": m.memory_key,
                "memory_value": m.memory_value,
                "memory_text": m.memory_text,
                "confidence": m.confidence,
            }
            for m in summary.updated
        ]
    return {
        "saved_memories": saved,
        "updated_memories": updated,
        "agent_trace": [
            {
                "agent": "memory_manager_agent",
                "status": "completed",
                "inserted": len(saved),
                "updated": len(updated),
                "skipped": summary.skipped,
            }
        ],
    }


def build_memory_write_graph():
    """Compile the post-turn Memory Extraction & Manager LangGraph subgraph."""
    builder = StateGraph(MemoryWriteState)
    builder.add_node("extract_candidates", extract_candidates_node)
    builder.add_node("persist_memories", persist_memories_node)
    builder.add_edge(START, "extract_candidates")
    builder.add_conditional_edges(
        "extract_candidates",
        _should_persist,
        {"persist_memories": "persist_memories", END: END},
    )
    builder.add_edge("persist_memories", END)
    return builder.compile()


memory_write_graph = build_memory_write_graph()
