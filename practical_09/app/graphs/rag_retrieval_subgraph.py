"""Compiled Subgraph 2: Document RAG Agent (FAISS rag.index + SQLite chunks)."""

from __future__ import annotations

import operator
from typing import Annotated, TypedDict

from langgraph.graph import END, START, StateGraph

from app.database.connection import session_scope
from app.rag.retriever import rag_retriever


class RagRetrievalState(TypedDict):
    """State contract for the Document RAG subgraph."""

    user_id: str
    query: str
    document_ids: list[str]
    retrieved_chunks: list[dict]
    agent_trace: Annotated[list[dict], operator.add]


def search_rag_index_node(state: RagRetrievalState) -> dict:
    """Embed query, search rag.index, and return matching PDF/Word document chunks."""
    doc_ids = state.get("document_ids") or None
    with session_scope() as db:
        chunks = rag_retriever.retrieve(
            db,
            user_id=state["user_id"],
            query=state["query"],
            document_ids=doc_ids,
        )
    return {
        "retrieved_chunks": chunks,
        "agent_trace": [
            {
                "agent": "rag_retrieval_agent",
                "status": "completed",
                "count": len(chunks),
            }
        ],
    }


def build_rag_retrieval_graph():
    """Compile the Document RAG LangGraph subgraph."""
    builder = StateGraph(RagRetrievalState)
    builder.add_node("search_rag_index", search_rag_index_node)
    builder.add_edge(START, "search_rag_index")
    builder.add_edge("search_rag_index", END)
    return builder.compile()


rag_retrieval_graph = build_rag_retrieval_graph()
