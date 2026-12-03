"""Text chunking with overlap and page-number preservation."""

from __future__ import annotations

from typing import Sequence

from app.core.config import settings
from app.rag.parser import ExtractedSegment


def chunk_segments(
    segments: Sequence[ExtractedSegment],
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> list[dict]:
    """Split extracted document segments into overlapping chunks."""
    size = chunk_size or settings.rag_chunk_size
    overlap = min(chunk_overlap if chunk_overlap is not None else settings.rag_chunk_overlap, size // 2)

    chunks: list[dict] = []
    chunk_index = 0

    for seg in segments:
        cleaned = " ".join(seg.text.split())
        if not cleaned:
            continue
        start = 0
        length = len(cleaned)
        while start < length:
            end = min(start + size, length)
            if end < length:
                # Try breaking cleanly at a sentence or word boundary
                boundary = max(
                    cleaned.rfind(". ", start + size // 2, end),
                    cleaned.rfind(" ", start + size // 2, end),
                )
                if boundary > start:
                    end = boundary + 1
            piece = cleaned[start:end].strip()
            if piece:
                chunks.append(
                    {
                        "chunk_index": chunk_index,
                        "page_number": seg.page_number,
                        "content": piece,
                    }
                )
                chunk_index += 1
            if end >= length:
                break
            start = max(end - overlap, start + 1)

    return chunks
