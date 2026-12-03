"""Prompt/context builder following Section 10 of the Memory Guide + RAG chunks."""

from __future__ import annotations

from typing import Sequence

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage

from app.core.prompts import SYSTEM_BASE_PROMPT
from app.memory.retriever import RetrievedMemory


def _memory_fields(item: RetrievedMemory | dict) -> tuple[str, str]:
    if isinstance(item, dict):
        return str(item.get("category", "memory")), str(item.get("memory_text", ""))
    return item.memory.category, item.memory.memory_text


def build_chat_messages(
    *,
    user_message: str,
    history: Sequence[dict[str, str]],
    memories: Sequence[RetrievedMemory | dict],
    rag_chunks: Sequence[dict] | None = None,
    use_rag: bool = False,
    ocr_context: str | None = None,
    ocr_images: Sequence[dict] | None = None,
    use_ocr: bool = False,
) -> list[BaseMessage]:
    """Assemble System + Memory + OCR + Document RAG Context + History + Current Message."""
    sections: list[str] = [f"SYSTEM:\n{SYSTEM_BASE_PROMPT}"]

    if memories:
        mem_lines = [
            f"- [{cat}] {txt}"
            for cat, txt in (_memory_fields(m) for m in memories)
            if txt
        ]
        if mem_lines:
            sections.append("MEMORY CONTEXT:\n" + "\n".join(mem_lines))

    if use_ocr:
        image_lines = [
            f"- {img.get('filename', 'image')} "
            f"({img.get('line_count', 0)} lines, {img.get('char_count', 0)} chars)"
            for img in (ocr_images or [])
        ]
        header = "ATTACHED IMAGES (OCR):\n" + ("\n".join(image_lines) or "- (none)")
        if ocr_context:
            sections.append(header + "\n\nIMAGE OCR CONTEXT:\n" + ocr_context)
        else:
            sections.append(
                header
                + "\n\nIMAGE OCR RESULT:\n"
                + "No readable text was recognized from the attached image(s)."
            )

    if use_rag and rag_chunks:
        chunk_lines: list[str] = []
        for idx, chunk in enumerate(rag_chunks, start=1):
            page_info = f", page {chunk['page_number']}" if chunk.get("page_number") else ""
            chunk_lines.append(
                f"[Source {idx}: {chunk['filename']}{page_info} (chunk #{chunk['chunk_index']})]\n"
                f"{chunk['content']}"
            )
        sections.append("DOCUMENT CONTEXT (RAG):\n" + "\n\n".join(chunk_lines))
    elif use_rag:
        sections.append(
            "DOCUMENT SEARCH RESULT:\n"
            "No relevant content was found in the uploaded documents for this question."
        )

    instruction_lines = [
        "Use the MEMORY CONTEXT when it is relevant to personalize or ground your answer.",
        "Do not assume memories are always current or complete; if a memory conflicts with the user's current explicit statement, prefer the current statement.",
        "Do not invent facts that are not present in the conversation, memory, or document context.",
    ]
    if use_rag and rag_chunks:
        instruction_lines.append(
            "Answer using the DOCUMENT CONTEXT whenever the user's question relates to the uploaded documents, and cite the source filename/page when referencing document facts."
        )
    elif use_rag:
        instruction_lines.append(
            "The user asked about the uploaded documents, but no relevant content was found. "
            "Answer the question using your general knowledge, and clearly state that this answer is "
            "NOT based on the uploaded documents."
        )
    if use_ocr:
        if ocr_context:
            instruction_lines.append(
                "The user attached one or more images whose OCR text is in the IMAGE OCR CONTEXT. "
                "Answer primarily from that OCR text combined with the user's question. "
                "When the OCR text does not contain the answer, say so instead of guessing."
            )
        else:
            instruction_lines.append(
                "The user attached image(s) but no readable text was recognized. "
                "Tell the user the OCR text was empty and suggest a clearer image."
            )
    sections.append("INSTRUCTIONS:\n" + "\n".join(instruction_lines))

    messages: list[BaseMessage] = [SystemMessage(content="\n\n".join(sections))]

    # Add recent conversation turns (excluding the current user message, appended last)
    for item in history:
        role = item.get("role")
        content = item.get("content", "")
        if not content:
            continue
        if role == "assistant":
            messages.append(AIMessage(content=content))
        else:
            messages.append(HumanMessage(content=content))

    messages.append(HumanMessage(content=user_message))
    return messages
