"""Chat, streaming SSE, and conversation history endpoints."""

from __future__ import annotations

import json
import logging
from typing import AsyncGenerator
from uuid import uuid4

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import Session

from app.api.schemas import ChatRequest, ChatResponse, ConversationSummary, MessageItem
from app.core.config import settings
from app.core.prompts import RAG_NOT_GROUNDED_NOTE
from app.database import repository as repo
from app.database.connection import get_db, session_scope
from app.graphs.memory_write_subgraph import memory_write_graph
from app.graphs.ocr_graph import ocr_chat_graph, ocr_context_prep_graph
from app.graphs.supervisor import context_prep_graph, full_chat_graph
from app.services.llm_service import llm_service
from app.services.ocr_store import ocr_store
from app.services.stream_control import stream_control

logger = logging.getLogger(__name__)
router = APIRouter(tags=["chat"])


def _sse_event(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, default=str)}\n\n"


def _serialize_history(messages) -> list[dict[str, str]]:
    return [{"role": m.role, "content": m.content} for m in messages[-12:]]


def _has_rag_disclaimer(answer: str) -> bool:
    lowered = (answer or "").lower()
    return (
        "not from the uploaded documents" in lowered
        or "not based on the uploaded documents" in lowered
        or "couldn't find relevant information" in lowered
        or "could not find relevant information" in lowered
    )


def _ensure_rag_disclaimer(answer: str) -> str:
    """Append the guaranteed 'not from documents' note when missing."""
    if _has_rag_disclaimer(answer):
        return answer
    text = (answer or "").rstrip()
    return f"{text}\n\n{RAG_NOT_GROUNDED_NOTE}" if text else RAG_NOT_GROUNDED_NOTE


def _resolve_attached_images(image_ids: list[str]) -> tuple[list[dict], dict]:
    """Load OCR records for attached images and build user-message metadata."""
    if not image_ids:
        return [], {}
    records, missing = ocr_store.get_many(image_ids)
    if missing:
        raise HTTPException(
            status_code=400,
            detail="Some attached images expired before sending. Please re-attach them.",
        )
    attached = [
        {
            "id": record.id,
            "filename": record.filename,
            "text": record.text,
            "lang": record.lang,
            "line_count": record.line_count,
            "char_count": len(record.text),
            "duration_ms": record.duration_ms,
        }
        for record in records
    ]
    metadata = {
        "attached_images": attached,
        "ocr_chars": sum(item["char_count"] for item in attached),
        "ocr_lang": attached[0]["lang"] if attached else None,
    }
    return attached, metadata


def _ocr_answer_metadata(attached: list[dict], result: dict) -> dict:
    """Compact OCR metadata stored on the assistant message."""
    return {
        "ocr_images": [
            {
                "id": item["id"],
                "filename": item["filename"],
                "line_count": item["line_count"],
                "char_count": item["char_count"],
            }
            for item in attached
        ],
        "ocr_chars": sum(item["char_count"] for item in attached),
        "ocr_summarized": bool(result.get("ocr_summarized")),
    }


@router.post("/chat", response_model=ChatResponse)
async def chat_endpoint(payload: ChatRequest, db: Session = Depends(get_db)):
    """Synchronous multi-agent chat endpoint following the memory guide + RAG."""
    user_id = settings.default_user_id
    conv = repo.get_or_create_conversation(
        db,
        user_id=user_id,
        conversation_id=payload.conversation_id,
        first_question=payload.message,
    )
    prior_messages = repo.get_conversation_messages(db, user_id, conv.id, limit=12)
    history = _serialize_history(prior_messages)

    attached, user_meta = _resolve_attached_images(payload.image_ids)
    use_ocr = bool(payload.image_ids)

    user_msg = repo.add_message(
        db,
        conv,
        role="user",
        content=payload.message,
        metadata=user_meta or None,
    )
    db.commit()
    conv_id = conv.id
    conv_title = conv.title or repo.derive_chat_title(payload.message)
    user_msg_id = user_msg.id

    initial_state = {
        "user_id": user_id,
        "conversation_id": conv_id,
        "query": payload.message,
        "user_message": payload.message,
        "document_ids": payload.document_ids,
        "history": history,
        "available_docs": [],
        "source_message_id": user_msg_id,
        "use_rag": False,
        "retrieve_memories": True,
        "route_reason": "",
        "retrieved_memories": [],
        "retrieved_chunks": [],
        "prompt_messages": [],
        "rag_grounded": False,
        "assistant_response": "",
        "provider_used": None,
        "fallback_events": [],
        "saved_memories": [],
        "updated_memories": [],
        "agent_trace": [],
    }
    if use_ocr:
        initial_state.update(
            {
                "image_ids": payload.image_ids,
                "ocr_images": [],
                "ocr_context": "",
                "ocr_chars": 0,
                "ocr_summarized": False,
            }
        )

    graph = ocr_chat_graph if use_ocr else full_chat_graph
    try:
        result = await graph.ainvoke(initial_state)
    except Exception as exc:
        logger.exception("Chat graph failed")
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    answer = result.get("assistant_response", "")
    use_rag = bool(result.get("use_rag", False)) and not use_ocr
    retrieved_chunks = result.get("retrieved_chunks", [])
    rag_grounded = bool(result.get("rag_grounded", use_rag and bool(retrieved_chunks)))
    if use_rag and not rag_grounded:
        answer = _ensure_rag_disclaimer(answer)

    metadata = {
        "use_rag": use_rag,
        "rag_grounded": rag_grounded,
        "route_reason": result.get("route_reason", "") or ("Image OCR Q&A" if use_ocr else ""),
        "provider_used": result.get("provider_used"),
        "fallback_events": result.get("fallback_events", []),
        "retrieved_memories": result.get("retrieved_memories", []),
        "retrieved_chunks": retrieved_chunks,
        "saved_memories": result.get("saved_memories", []),
        "updated_memories": result.get("updated_memories", []),
        "agent_trace": result.get("agent_trace", []),
    }
    if use_ocr:
        metadata.update(_ocr_answer_metadata(attached, result))

    with session_scope() as write_db:
        conv_ref = repo.get_or_create_conversation(write_db, user_id=user_id, conversation_id=conv_id)
        assistant_msg = repo.add_message(write_db, conv_ref, role="assistant", content=answer, metadata=metadata)
        assistant_msg_id = assistant_msg.id

    return ChatResponse(
        conversation_id=conv_id,
        title=conv_title,
        user_message_id=user_msg_id,
        assistant_message_id=assistant_msg_id,
        answer=answer,
        use_rag=metadata["use_rag"],
        rag_grounded=metadata["rag_grounded"],
        route_reason=metadata["route_reason"],
        provider_used=metadata["provider_used"],
        fallback_events=metadata["fallback_events"],
        retrieved_memories=metadata["retrieved_memories"],
        retrieved_chunks=metadata["retrieved_chunks"],
        saved_memories=metadata["saved_memories"],
        updated_memories=metadata["updated_memories"],
        agent_trace=metadata["agent_trace"],
        ocr_images=metadata.get("ocr_images", []),
        ocr_chars=metadata.get("ocr_chars", 0),
    )


@router.post("/chat/stream")
async def chat_stream_endpoint(payload: ChatRequest):
    """SSE streaming endpoint with live LangGraph agent updates, token streaming, and 4-LLM fallback."""
    user_id = settings.default_user_id
    attached, user_meta = _resolve_attached_images(payload.image_ids)
    use_ocr = bool(payload.image_ids)
    prep_graph = ocr_context_prep_graph if use_ocr else context_prep_graph

    with session_scope() as db:
        conv = repo.get_or_create_conversation(
            db,
            user_id=user_id,
            conversation_id=payload.conversation_id,
            first_question=payload.message,
        )
        prior_messages = repo.get_conversation_messages(db, user_id, conv.id, limit=12)
        history = _serialize_history(prior_messages)
        user_msg = repo.add_message(
            db,
            conv,
            role="user",
            content=payload.message,
            metadata=user_meta or None,
        )
        conv_id = conv.id
        conv_title = conv.title or repo.derive_chat_title(payload.message)
        user_msg_id = user_msg.id

    async def event_generator() -> AsyncGenerator[str, None]:
        stream_id = uuid4().hex
        stop_event = stream_control.register(stream_id)
        try:
            yield _sse_event(
                "conversation",
                {
                    "conversation_id": conv_id,
                    "title": conv_title,
                    "user_message_id": user_msg_id,
                    "stream_id": stream_id,
                },
            )

            prep_state = {
                "user_id": user_id,
                "conversation_id": conv_id,
                "query": payload.message,
                "user_message": payload.message,
                "document_ids": payload.document_ids,
                "history": history,
                "available_docs": [],
                "source_message_id": user_msg_id,
                "use_rag": False,
                "retrieve_memories": True,
                "route_reason": "",
                "retrieved_memories": [],
                "retrieved_chunks": [],
                "prompt_messages": [],
                "rag_grounded": False,
                "assistant_response": "",
                "provider_used": None,
                "fallback_events": [],
                "saved_memories": [],
                "updated_memories": [],
                "agent_trace": [],
            }
            if use_ocr:
                prep_state.update(
                    {
                        "image_ids": payload.image_ids,
                        "ocr_images": [],
                        "ocr_context": "",
                        "ocr_chars": 0,
                        "ocr_summarized": False,
                    }
                )

            collected_state = dict(prep_state)
            agent_trace: list[dict] = []
            fallback_events: list[dict] = []

            try:
                async for update in prep_graph.astream(prep_state, stream_mode="updates"):
                    for node_name, node_payload in update.items():
                        if not isinstance(node_payload, dict):
                            continue
                        for k, v in node_payload.items():
                            if k == "agent_trace" and isinstance(v, list):
                                agent_trace.extend(v)
                            elif k == "fallback_events" and isinstance(v, list):
                                fallback_events.extend(v)
                            else:
                                collected_state[k] = v
                        yield _sse_event(
                            "agent_update",
                            {"node": node_name, "trace": node_payload.get("agent_trace", [])},
                        )
            except Exception as exc:
                logger.exception("Context preparation graph failed")
                yield _sse_event("error", {"detail": f"Context preparation error: {exc}"})
                return

            retrieved_memories = collected_state.get("retrieved_memories", [])
            retrieved_chunks = collected_state.get("retrieved_chunks", [])
            use_rag = bool(collected_state.get("use_rag", False)) and not use_ocr
            route_reason = collected_state.get("route_reason", "") or (
                "Image OCR Q&A" if use_ocr else ""
            )
            rag_grounded = bool(
                collected_state.get("rag_grounded", use_rag and bool(retrieved_chunks))
            )
            ocr_meta = _ocr_answer_metadata(attached, collected_state) if use_ocr else {}

            yield _sse_event(
                "context",
                {
                    "use_rag": use_rag,
                    "rag_grounded": rag_grounded,
                    "route_reason": route_reason,
                    "retrieved_memories": retrieved_memories,
                    "retrieved_chunks": retrieved_chunks if use_rag else [],
                    **ocr_meta,
                },
            )

            prompt_messages = collected_state.get("prompt_messages", [])
            token_parts: list[str] = []
            active_provider: str | None = None
            stopped = stop_event.is_set()

            if not stopped:
                try:
                    async for kind, data in llm_service.astream_tokens(
                        prompt_messages,
                        stop_event=stop_event,
                    ):
                        if kind == "provider":
                            active_provider = str(data)
                            yield _sse_event("provider", {"provider": active_provider})
                        elif kind == "fallback":
                            fallback_events.append(data)
                            yield _sse_event("fallback", data)
                        elif kind == "reset_stream":
                            token_parts.clear()
                            yield _sse_event("reset_stream", {})
                        elif kind == "token":
                            token_parts.append(str(data))
                            yield _sse_event("token", {"text": str(data)})
                except Exception as exc:
                    logger.exception("Streaming generation failed across all providers")
                    yield _sse_event("error", {"detail": str(exc)})
                    return
                stopped = stop_event.is_set()

            full_answer = "".join(token_parts).strip()
            if not stopped and use_rag and not rag_grounded and not _has_rag_disclaimer(full_answer):
                note = ("\n\n" + RAG_NOT_GROUNDED_NOTE) if full_answer else RAG_NOT_GROUNDED_NOTE
                token_parts.append(note)
                full_answer = "".join(token_parts).strip()
                yield _sse_event("token", {"text": note})
            agent_trace.append({"agent": "response_generator", "provider": active_provider})

            # Post-response Memory Extractor & Manager LangGraph subgraph
            saved_memories: list[dict] = []
            updated_memories: list[dict] = []
            if stopped:
                agent_trace.append(
                    {
                        "agent": "memory_write_agent",
                        "status": "skipped",
                        "reason": "generation stopped by user",
                    }
                )
            else:
                try:
                    mem_res = await memory_write_graph.ainvoke(
                        {
                            "user_id": user_id,
                            "user_message": payload.message,
                            "recent_context": history,
                            "source_message_id": user_msg_id,
                            "candidates": [],
                            "saved_memories": [],
                            "updated_memories": [],
                            "agent_trace": [],
                        }
                    )
                    saved_memories = mem_res.get("saved_memories", [])
                    updated_memories = mem_res.get("updated_memories", [])
                    agent_trace.extend(mem_res.get("agent_trace", []))
                except Exception as exc:
                    logger.warning("Post-stream memory write subgraph failed: %s", exc)

            if saved_memories or updated_memories:
                yield _sse_event(
                    "memory_saved",
                    {"saved_memories": saved_memories, "updated_memories": updated_memories},
                )

            metadata = {
                "use_rag": use_rag,
                "rag_grounded": rag_grounded,
                "route_reason": route_reason,
                "provider_used": active_provider,
                "fallback_events": fallback_events,
                "retrieved_memories": retrieved_memories,
                "retrieved_chunks": retrieved_chunks if use_rag else [],
                "saved_memories": saved_memories,
                "updated_memories": updated_memories,
                "agent_trace": agent_trace,
                "stopped": stopped,
            }
            if use_ocr:
                metadata.update(ocr_meta)

            with session_scope() as write_db:
                conv_ref = repo.get_or_create_conversation(write_db, user_id=user_id, conversation_id=conv_id)
                assistant_msg = repo.add_message(
                    write_db,
                    conv_ref,
                    role="assistant",
                    content=full_answer,
                    metadata=metadata,
                )
                assistant_msg_id = assistant_msg.id

            if stopped:
                yield _sse_event("stopped", {"stream_id": stream_id, "reason": "user"})

            yield _sse_event(
                "done",
                {
                    "conversation_id": conv_id,
                    "title": conv_title,
                    "assistant_message_id": assistant_msg_id,
                    "provider_used": active_provider,
                    "use_rag": use_rag,
                    "rag_grounded": rag_grounded,
                    "fallback_events": fallback_events,
                    "agent_trace": agent_trace,
                    "stopped": stopped,
                },
            )
        finally:
            stream_control.unregister(stream_id)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.post("/chat/stream/{stream_id}/stop")
async def stop_chat_stream(stream_id: str):
    """Request a graceful stop of an active SSE generation."""
    if not stream_control.request_stop(stream_id):
        raise HTTPException(status_code=404, detail="No active stream with that id")
    return {"stopped": True, "stream_id": stream_id}


@router.get("/conversations", response_model=list[ConversationSummary])
def get_conversations(db: Session = Depends(get_db)):
    """List conversations for the default user (titled by first user question)."""
    repo.ensure_default_user(db, settings.default_user_id)
    return repo.list_conversations(db, settings.default_user_id)


@router.get("/conversations/{conversation_id}/messages", response_model=list[MessageItem])
def get_conversation_history(conversation_id: str, db: Session = Depends(get_db)):
    """Return all messages for a conversation."""
    messages = repo.get_conversation_messages(db, settings.default_user_id, conversation_id)
    return [
        MessageItem(
            id=m.id,
            conversation_id=m.conversation_id,
            role=m.role,
            content=m.content,
            metadata=json.loads(m.metadata_json) if m.metadata_json else None,
            created_at=m.created_at,
        )
        for m in messages
    ]


@router.delete("/conversations/{conversation_id}")
def delete_conversation_endpoint(conversation_id: str, db: Session = Depends(get_db)):
    """Delete a conversation and its messages."""
    deleted = repo.delete_conversation(db, settings.default_user_id, conversation_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Conversation not found")
    db.commit()
    return {"deleted": True, "id": conversation_id}
