"""Supervisor multi-graph / multi-agent orchestrator using LangGraph."""

from __future__ import annotations

import logging
import operator
from typing import Annotated, TypedDict

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send
from pydantic import BaseModel, Field

from app.core.prompts import ROUTER_SYSTEM_PROMPT
from app.database import repository as repo
from app.database.connection import session_scope
from app.graphs.memory_retrieval_subgraph import memory_retrieval_graph
from app.graphs.memory_write_subgraph import memory_write_graph
from app.graphs.rag_retrieval_subgraph import rag_retrieval_graph
from app.memory.context_builder import build_chat_messages
from app.services.llm_service import llm_service

logger = logging.getLogger(__name__)


class RouteDecision(BaseModel):
    """Supervisor routing output."""

    use_rag: bool = Field(description="Whether to search uploaded PDF/Word documents.")
    retrieve_memories: bool = Field(default=True, description="Whether to search long-term conversational memories.")
    reason: str = Field(default="", max_length=240)


class ChatOrchestratorState(TypedDict):
    """Shared state for the Supervisor multi-agent orchestration graph."""

    user_id: str
    conversation_id: str
    query: str
    user_message: str
    document_ids: list[str]
    history: list[dict[str, str]]
    available_docs: list[str]
    source_message_id: str | None

    use_rag: bool
    retrieve_memories: bool
    route_reason: str

    retrieved_memories: list[dict]
    retrieved_chunks: list[dict]
    prompt_messages: list[BaseMessage]
    rag_grounded: bool

    assistant_response: str
    provider_used: str | None
    fallback_events: Annotated[list[dict], operator.add]
    saved_memories: list[dict]
    updated_memories: list[dict]
    agent_trace: Annotated[list[dict], operator.add]


async def supervisor_router_node(state: ChatOrchestratorState) -> dict:
    """Supervisor Agent: decides whether to fan out to Memory Agent and/or Document RAG Agent."""
    with session_scope() as db:
        docs = repo.list_documents(db, state["user_id"])
        doc_names = [f"{d.filename} ({d.file_type})" for d in docs]

    selected_doc_ids = state.get("document_ids") or []
    if not doc_names:
        return {
            "available_docs": [],
            "use_rag": False,
            "retrieve_memories": True,
            "route_reason": "No documents uploaded; using conversational memory chatbot mode.",
            "agent_trace": [
                {
                    "agent": "supervisor_router",
                    "use_rag": False,
                    "retrieve_memories": True,
                    "reason": "No uploaded documents",
                }
            ],
        }

    if selected_doc_ids:
        return {
            "available_docs": doc_names,
            "use_rag": True,
            "retrieve_memories": True,
            "route_reason": "Specific documents selected for RAG retrieval.",
            "agent_trace": [
                {
                    "agent": "supervisor_router",
                    "use_rag": True,
                    "retrieve_memories": True,
                    "reason": "Selected documents attached",
                }
            ],
        }

    # Ask the LLM router (with 4-provider fallback) whether document RAG is needed
    recent_lines = [
        f"{m['role'].upper()}: {m['content'][:200]}"
        for m in state.get("history", [])[-4:]
    ]
    router_prompt = (
        f"AVAILABLE UPLOADED DOCUMENTS:\n"
        + "\n".join(f"- {name}" for name in doc_names)
        + ("\n\nRECENT CONVERSATION:\n" + "\n".join(recent_lines) if recent_lines else "")
        + f"\n\nUSER MESSAGE:\n{state['user_message']}"
    )
    fallback_events: list[dict] = []
    try:
        decision, provider_used, fb = await llm_service.ainvoke_structured(
            [
                SystemMessage(content=ROUTER_SYSTEM_PROMPT),
                HumanMessage(content=router_prompt),
            ],
            RouteDecision,
        )
        fallback_events.extend(fb)
        use_rag = decision.use_rag
        retrieve_memories = decision.retrieve_memories
        reason = decision.reason or ("Document RAG enabled" if use_rag else "General chat mode")
        trace_provider = provider_used
    except Exception as exc:
        logger.warning("Supervisor router fallback to use_rag=True: %s", exc)
        use_rag = True
        retrieve_memories = True
        reason = "Router fallback enabled both document RAG and memory retrieval."
        trace_provider = None

    return {
        "available_docs": doc_names,
        "use_rag": use_rag,
        "retrieve_memories": retrieve_memories,
        "route_reason": reason,
        "fallback_events": fallback_events,
        "agent_trace": [
            {
                "agent": "supervisor_router",
                "use_rag": use_rag,
                "retrieve_memories": retrieve_memories,
                "reason": reason,
                "provider": trace_provider,
            }
        ],
    }


def _route_retrieval_agents(state: ChatOrchestratorState) -> list[Send] | str:
    """Fan out in parallel to compiled Memory Retrieval and/or Document RAG subgraphs."""
    sends: list[Send] = []
    if state.get("retrieve_memories", True):
        sends.append(
            Send(
                "memory_retrieval_agent",
                {
                    "user_id": state["user_id"],
                    "user_message": state["user_message"],
                },
            )
        )
    if state.get("use_rag", False):
        sends.append(
            Send(
                "rag_retrieval_agent",
                {
                    "user_id": state["user_id"],
                    "user_message": state["user_message"],
                    "document_ids": state.get("document_ids") or [],
                },
            )
        )
    return sends if sends else "build_prompt"


async def run_memory_retrieval_node(state: dict) -> dict:
    """Invoke compiled Memory Retrieval subgraph and return disjoint state updates."""
    out = await memory_retrieval_graph.ainvoke(
        {
            "user_id": state["user_id"],
            "query": state["user_message"],
            "retrieved_memories": [],
            "agent_trace": [],
        }
    )
    return {
        "retrieved_memories": out.get("retrieved_memories", []),
        "agent_trace": out.get("agent_trace", []),
    }


async def run_rag_retrieval_node(state: dict) -> dict:
    """Invoke compiled Document RAG subgraph and return disjoint state updates."""
    out = await rag_retrieval_graph.ainvoke(
        {
            "user_id": state["user_id"],
            "query": state["user_message"],
            "document_ids": state.get("document_ids") or [],
            "retrieved_chunks": [],
            "agent_trace": [],
        }
    )
    return {
        "retrieved_chunks": out.get("retrieved_chunks", []),
        "agent_trace": out.get("agent_trace", []),
    }


async def run_memory_write_node(state: ChatOrchestratorState) -> dict:
    """Invoke compiled Memory Write subgraph after response generation."""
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


def build_prompt_node(state: ChatOrchestratorState) -> dict:
    """Assemble prompt with retrieved memories, RAG chunks, and conversation history."""
    memories = state.get("retrieved_memories") or []
    chunks = state.get("retrieved_chunks") or []
    use_rag = bool(state.get("use_rag"))
    rag_grounded = use_rag and bool(chunks)
    prompt_messages = build_chat_messages(
        user_message=state["user_message"],
        history=state.get("history") or [],
        memories=memories,
        rag_chunks=chunks if use_rag else None,
        use_rag=use_rag,
    )
    return {
        "prompt_messages": prompt_messages,
        "rag_grounded": rag_grounded,
        "agent_trace": [
            {
                "agent": "context_builder",
                "memories_injected": len(memories),
                "rag_chunks_injected": len(chunks) if use_rag else 0,
                "rag_grounded": rag_grounded,
            }
        ],
    }


async def generate_answer_node(state: ChatOrchestratorState) -> dict:
    """Response Agent for non-streaming /chat endpoint using 4-LLM fallback."""
    answer, provider_used, fb = await llm_service.agenerate(state["prompt_messages"])
    return {
        "assistant_response": answer,
        "provider_used": provider_used,
        "fallback_events": fb,
        "agent_trace": [
            {
                "agent": "response_generator",
                "provider": provider_used,
            }
        ],
    }


def build_context_prep_graph():
    """Compile multi-agent retrieval & prompt preparation graph (used by streaming /chat/stream)."""
    builder = StateGraph(ChatOrchestratorState)
    builder.add_node("supervisor_router", supervisor_router_node)
    builder.add_node("memory_retrieval_agent", run_memory_retrieval_node)
    builder.add_node("rag_retrieval_agent", run_rag_retrieval_node)
    builder.add_node("build_prompt", build_prompt_node)

    builder.add_edge(START, "supervisor_router")
    builder.add_conditional_edges(
        "supervisor_router",
        _route_retrieval_agents,
        ["memory_retrieval_agent", "rag_retrieval_agent", "build_prompt"],
    )
    builder.add_edge("memory_retrieval_agent", "build_prompt")
    builder.add_edge("rag_retrieval_agent", "build_prompt")
    builder.add_edge("build_prompt", END)
    return builder.compile()


def build_full_chat_graph():
    """Compile full end-to-end multi-agent graph (used by non-streaming /chat)."""
    builder = StateGraph(ChatOrchestratorState)
    builder.add_node("supervisor_router", supervisor_router_node)
    builder.add_node("memory_retrieval_agent", run_memory_retrieval_node)
    builder.add_node("rag_retrieval_agent", run_rag_retrieval_node)
    builder.add_node("build_prompt", build_prompt_node)
    builder.add_node("response_generator", generate_answer_node)
    builder.add_node("memory_write_agent", run_memory_write_node)

    builder.add_edge(START, "supervisor_router")
    builder.add_conditional_edges(
        "supervisor_router",
        _route_retrieval_agents,
        ["memory_retrieval_agent", "rag_retrieval_agent", "build_prompt"],
    )
    builder.add_edge("memory_retrieval_agent", "build_prompt")
    builder.add_edge("rag_retrieval_agent", "build_prompt")
    builder.add_edge("build_prompt", "response_generator")
    builder.add_edge("response_generator", "memory_write_agent")
    builder.add_edge("memory_write_agent", END)
    return builder.compile()


context_prep_graph = build_context_prep_graph()
full_chat_graph = build_full_chat_graph()
