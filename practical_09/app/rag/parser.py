"""PDF and Word (.docx) document text extraction."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass
class ExtractedSegment:
    """Extracted text segment with optional page number."""

    text: str
    page_number: int | None = None


def parse_pdf(file_path: Path) -> list[ExtractedSegment]:
    """Extract text per page from a PDF file using pypdf."""
    from pypdf import PdfReader

    reader = PdfReader(str(file_path))
    segments: list[ExtractedSegment] = []
    for idx, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            segments.append(ExtractedSegment(text=text, page_number=idx))
    return segments


def parse_docx(file_path: Path) -> list[ExtractedSegment]:
    """Extract paragraphs and tables from a Word (.docx) file."""
    from docx import Document as DocxDocument

    doc = DocxDocument(str(file_path))
    blocks: list[str] = []

    for para in doc.paragraphs:
        text = para.text.strip()
        if text:
            blocks.append(text)

    for table in doc.tables:
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if cells:
                blocks.append(" | ".join(cells))

    combined = "\n\n".join(blocks).strip()
    if not combined:
        return []
    return [ExtractedSegment(text=combined, page_number=None)]


def parse_document(file_path: Path, file_type: str) -> list[ExtractedSegment]:
    """Dispatch document extraction by file extension."""
    normalized = file_type.lower().lstrip(".")
    if normalized == "pdf":
        return parse_pdf(file_path)
    if normalized == "docx":
        return parse_docx(file_path)
    raise ValueError(f"Unsupported document type: {file_type}. Only PDF and DOCX are supported.")
