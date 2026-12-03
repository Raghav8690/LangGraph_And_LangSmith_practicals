"""Compiled Subgraph 1: Memory Retrieval Agent (FAISS memory.index + SQLite)."""

from __future__ import annotations

import operator
from typing import Annotated, TypedDict

from langgraph.graph import END, START, StateGraph

from app.database.connection import session_scope
from app.memory.retriever import memory_retriever


class MemoryRetrievalState(TypedDict):
    """State contract for the Memory Retrieval subgraph."""

    user_id: str
    query: str
    retrieved_memories: list[dict]
    agent_trace: Annotated[list[dict], operator.add]


def retrieve_memories_node(state: MemoryRetrievalState) -> dict:
    """Embed query, search memory.index, and fetch active user memories from SQLite."""
    with session_scope() as db:
        results = memory_retriever.retrieve(
            db,
            user_id=state["user_id"],
            query=state["query"],
        )
        serialized = [item.to_dict() for item in results]
    return {
        "retrieved_memories": serialized,
        "agent_trace": [
            {
                "agent": "memory_retrieval_agent",
                "status": "completed",
                "count": len(serialized),
            }
        ],
    }


def build_memory_retrieval_graph():
    """Compile the Memory Retrieval LangGraph subgraph."""
    builder = StateGraph(MemoryRetrievalState)
    builder.add_node("search_memory_index", retrieve_memories_node)
    builder.add_edge(START, "search_memory_index")
    builder.add_edge("search_memory_index", END)
    return builder.compile()


memory_retrieval_graph = build_memory_retrieval_graph()
