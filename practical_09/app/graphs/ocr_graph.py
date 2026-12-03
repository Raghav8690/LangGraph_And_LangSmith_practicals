"""Image OCR Q&A LangGraph: OCR context + memory retrieval -> prompt -> answer -> memory write."""

from __future__ import annotations

import logging
import operator
from typing import Annotated, TypedDict

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from app.core.config import settings
from app.core.prompts import OCR_MAP_SUMMARY_PROMPT, OCR_REDUCE_PROMPT
from app.graphs.memory_retrieval_subgraph import memory_retrieval_graph
from app.graphs.memory_write_subgraph import memory_write_graph
from app.memory.context_builder import build_chat_messages
from app.services.llm_service import llm_service
from app.services.ocr_store import ocr_store

logger = logging.getLogger(__name__)

_MAX_MAP_CHUNKS = 12
_EMPTY_MARKER = "(no relevant content)"


class OcrChatState(TypedDict):
    """Shared state for the OCR image Q&A graph."""

    user_id: str
    conversation_id: str
    query: str
    user_message: str
    history: list[dict[str, str]]
    source_message_id: str | None
    image_ids: list[str]

    ocr_images: list[dict]
    ocr_context: str
    ocr_chars: int
    ocr_summarized: bool

    retrieved_memories: list[dict]
    prompt_messages: list[BaseMessage]

    assistant_response: str
    provider_used: str | None
    fallback_events: Annotated[list[dict], operator.add]
    saved_memories: list[dict]
    updated_memories: list[dict]
    agent_trace: Annotated[list[dict], operator.add]


def _chunk_text(text: str, size: int, overlap: int) -> list[str]:
    """Split text into overlapping character windows, preferring line boundaries."""
    text = text.strip()
    if not text:
        return []
    if len(text) <= size:
        return [text]
    step = max(1, size - overlap)
    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(len(text), start + size)
        window = text[start:end]
        if end < len(text):
            newline = window.rfind("\n")
            if newline > size // 2:
                window = window[:newline]
        chunk = window.strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(text):
            break
        start += step
    return chunks


async def _summarize_ocr_text(query: str, combined: str) -> tuple[str, bool, list[dict]]:
    """Map-reduce long OCR text into a query-focused digest."""
    chunks = _chunk_text(
        combined,
        settings.ocr_summary_chunk_size,
        settings.ocr_summary_chunk_overlap,
    )[:_MAX_MAP_CHUNKS]
    fallback_events: list[dict] = []
    notes: list[str] = []
    for index, chunk in enumerate(chunks, start=1):
        messages = [
            SystemMessage(content=OCR_MAP_SUMMARY_PROMPT),
            HumanMessage(
                content=(
                    f"USER QUESTION:\n{query}\n\n"
                    f"OCR TEXT (part {index} of {len(chunks)}):\n{chunk}"
                )
            ),
        ]
        try:
            text, _provider, fb = await llm_service.agenerate(messages)
        except Exception as exc:  # pragma: no cover - provider dependent
            logger.warning("OCR map summarization failed on chunk %s: %s", index, exc)
            continue
        fallback_events.extend(fb)
        if text.strip() and text.strip() != _EMPTY_MARKER:
            notes.append(text.strip())

    if not notes:
        return combined[: settings.ocr_summary_threshold_chars], True, fallback_events

    reduce_messages = [
        SystemMessage(content=OCR_REDUCE_PROMPT),
        HumanMessage(
            content=(
                f"USER QUESTION:\n{query}\n\nPARTIAL NOTES:\n"
                + "\n\n".join(f"[Note {i}]\n{note}" for i, note in enumerate(notes, start=1))
            )
        ),
    ]
    try:
        digest, _provider, fb = await llm_service.agenerate(reduce_messages)
        fallback_events.extend(fb)
        if digest.strip():
            return digest.strip(), True, fallback_events
    except Exception as exc:  # pragma: no cover - provider dependent
        logger.warning("OCR reduce summarization failed: %s", exc)
    return "\n\n".join(notes), True, fallback_events


async def ocr_context_agent_node(state: dict) -> dict:
    """Collect OCR text for the attached images, summarizing long content on demand."""
    image_ids = state.get("image_ids") or []
    records, missing = ocr_store.get_many(image_ids)
    serialized = [record.to_dict() for record in records]
    combined = "\n\n".join(
        f"[Image {i}: {record.filename}]\n{record.text}"
        for i, record in enumerate(records, start=1)
        if record.text.strip()
    )
    total_chars = sum(len(record.text) for record in records)

    summarized = False
    fallback_events: list[dict] = []
    context = combined
    if combined and total_chars > settings.ocr_summary_threshold_chars:
        context, summarized, fallback_events = await _summarize_ocr_text(
            state.get("user_message") or state.get("query") or "",
            combined,
        )

    trace = {
        "agent": "ocr_context_agent",
        "status": "completed",
        "images": len(records),
        "missing_images": len(missing),
        "ocr_chars": total_chars,
        "summarized": summarized,
    }
    return {
        "ocr_images": serialized,
        "ocr_context": context if records else "",
        "ocr_chars": total_chars,
        "ocr_summarized": summarized,
        "fallback_events": fallback_events,
        "agent_trace": [trace],
    }


async def memory_retrieval_node(state: dict) -> dict:
    """Run the compiled Memory Retrieval subgraph for the OCR branch."""
    out = await memory_retrieval_graph.ainvoke(
        {
            "user_id": state["user_id"],
            "query": state.get("user_message") or state.get("query") or "",
            "retrieved_memories": [],
            "agent_trace": [],
        }
    )
    return {
        "retrieved_memories": out.get("retrieved_memories", []),
        "agent_trace": out.get("agent_trace", []),
    }


def build_ocr_prompt_node(state: OcrChatState) -> dict:
    """Assemble the OCR-aware prompt with memories, OCR text, and history."""
    memories = state.get("retrieved_memories") or []
    prompt_messages = build_chat_messages(
        user_message=state["user_message"],
        history=state.get("history") or [],
        memories=memories,
        ocr_context=state.get("ocr_context") or None,
        ocr_images=state.get("ocr_images") or [],
        use_ocr=True,
    )
    return {
        "prompt_messages": prompt_messages,
        "agent_trace": [
            {
                "agent": "ocr_context_builder",
                "memories_injected": len(memories),
                "ocr_images": len(state.get("ocr_images") or []),
                "ocr_summarized": bool(state.get("ocr_summarized")),
            }
        ],
    }


async def generate_answer_node(state: OcrChatState) -> dict:
    """Generate the OCR answer using the multi-provider fallback service."""
    answer, provider_used, fb = await llm_service.agenerate(state["prompt_messages"])
    return {
        "assistant_response": answer,
        "provider_used": provider_used,
        "fallback_events": fb,
        "agent_trace": [{"agent": "response_generator", "provider": provider_used}],
    }


async def memory_write_node(state: OcrChatState) -> dict:
    """Persist long-term memories extracted from the OCR turn."""
    out = await memory_write_graph.ainvoke(
        {
            "user_id": state["user_id"],
            "user_message": state["user_message"],
            "recent_context": state.get("history") or [],
            "source_message_id": state.get("source_message_id"),
            "candidates": [],
            "saved_memories": [],
            "updated_memories": [],
            "agent_trace": [],
        }
    )
    return {
        "saved_memories": out.get("saved_memories", []),
        "updated_memories": out.get("updated_memories", []),
        "agent_trace": out.get("agent_trace", []),
    }


def _fan_out(state: OcrChatState) -> list[Send]:
    """Run OCR context extraction and memory retrieval in parallel."""
    base = {
        "user_id": state["user_id"],
        "query": state.get("query") or state["user_message"],
        "user_message": state["user_message"],
    }
    return [
        Send("ocr_context_agent", {**base, "image_ids": state.get("image_ids") or []}),
        Send("memory_retrieval_agent", base),
    ]


def _add_core_nodes(builder: StateGraph) -> None:
    builder.add_node("ocr_context_agent", ocr_context_agent_node)
    builder.add_node("memory_retrieval_agent", memory_retrieval_node)
    builder.add_node("build_ocr_prompt", build_ocr_prompt_node)
    builder.add_conditional_edges(
        START,
        _fan_out,
        ["ocr_context_agent", "memory_retrieval_agent"],
    )
    builder.add_edge("ocr_context_agent", "build_ocr_prompt")
    builder.add_edge("memory_retrieval_agent", "build_ocr_prompt")


def build_ocr_context_prep_graph():
    """Compile the OCR context preparation graph (used by /chat/stream)."""
    builder = StateGraph(OcrChatState)
    _add_core_nodes(builder)
    builder.add_edge("build_ocr_prompt", END)
    return builder.compile()


def build_ocr_chat_graph():
    """Compile the full OCR Q&A graph (used by /chat)."""
    builder = StateGraph(OcrChatState)
    _add_core_nodes(builder)
    builder.add_node("response_generator", generate_answer_node)
    builder.add_node("memory_write_agent", memory_write_node)
    builder.add_edge("build_ocr_prompt", "response_generator")
    builder.add_edge("response_generator", "memory_write_agent")
    builder.add_edge("memory_write_agent", END)
    return builder.compile()


ocr_context_prep_graph = build_ocr_context_prep_graph()
ocr_chat_graph = build_ocr_chat_graph()
