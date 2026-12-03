"""Smoke tests for LangGraph Mermaid visualization."""

from __future__ import annotations

from pathlib import Path

from app.graphs.memory_retrieval_subgraph import memory_retrieval_graph
from app.graphs.memory_write_subgraph import memory_write_graph
from app.graphs.ocr_graph import ocr_chat_graph, ocr_context_prep_graph
from app.graphs.rag_retrieval_subgraph import rag_retrieval_graph
from app.graphs.supervisor import context_prep_graph, full_chat_graph

DATA_FLOW_FILE = Path(__file__).resolve().parents[1] / "docs" / "graphs" / "data_flow.mmd"


def _mermaid(graph) -> str:
    return graph.get_graph().draw_mermaid()


def test_full_chat_graph_contains_all_agents():
    mermaid = _mermaid(full_chat_graph)
    for node in (
        "supervisor_router",
        "memory_retrieval_agent",
        "rag_retrieval_agent",
        "build_prompt",
        "response_generator",
        "memory_write_agent",
    ):
        assert node in mermaid


def test_context_prep_graph_contains_retrieval_agents():
    mermaid = _mermaid(context_prep_graph)
    for node in ("supervisor_router", "memory_retrieval_agent", "rag_retrieval_agent", "build_prompt"):
        assert node in mermaid


def test_ocr_graphs_contain_expected_nodes():
    for graph in (ocr_chat_graph, ocr_context_prep_graph):
        mermaid = _mermaid(graph)
        for node in ("ocr_context_agent", "memory_retrieval_agent", "build_ocr_prompt"):
            assert node in mermaid

    full_ocr = _mermaid(ocr_chat_graph)
    assert "response_generator" in full_ocr
    assert "memory_write_agent" in full_ocr


def test_subgraphs_render_expected_nodes():
    assert "search_memory_index" in _mermaid(memory_retrieval_graph)
    assert "search_rag_index" in _mermaid(rag_retrieval_graph)

    memory_write = _mermaid(memory_write_graph)
    assert "extract_candidates" in memory_write
    assert "persist_memories" in memory_write


def test_data_flow_diagram_covers_key_stages():
    text = DATA_FLOW_FILE.read_text(encoding="utf-8")
    for token in (
        "supervisor_router",
        "memory_retrieval_agent",
        "rag_retrieval_agent",
        "build_prompt",
        "response_generator",
        "extract_candidates",
        "persist_memories",
        "memory.index",
        "rag.index",
    ):
        assert token in text
