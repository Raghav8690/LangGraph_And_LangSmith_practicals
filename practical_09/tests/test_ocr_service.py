"""Tests for the local Windows OCR service, text chunking, and the TTL OCR store."""

from __future__ import annotations

import time

from app.core.config import settings
from app.graphs.ocr_graph import _chunk_text
from app.services.ocr_service import OcrDecodeError, ocr_service
from app.services.ocr_store import OcrStore, ocr_store


def test_check_available_reports_status_for_configured_language():
    status = ocr_service.check_available()
    assert status["lang"] == settings.ocr_lang
    assert status["status"] in {"ok", "unavailable"}
    if status["status"] == "unavailable":
        assert status["error"]


def test_invalid_image_bytes_raise_decode_error():
    try:
        ocr_service._recognize_sync(b"definitely-not-an-image", "en-US")
    except OcrDecodeError:
        pass
    else:  # pragma: no cover - should always raise for junk bytes
        raise AssertionError("Expected OcrDecodeError for non-image bytes")


def test_chunk_text_respects_size_and_overlap():
    text = "line one\n" * 400
    chunks = _chunk_text(text, 200, 40)
    assert len(chunks) > 1
    assert all(len(chunk) <= 200 for chunk in chunks)
    assert _chunk_text("short text", 200, 40) == ["short text"]
    assert _chunk_text("   ", 200, 40) == []


def test_ocr_store_put_get_many_and_delete():
    store = OcrStore()
    record = store.put(
        filename="receipt.png",
        text="Total 42 USD",
        lang="en-US",
        line_count=1,
        width=10,
        height=10,
        duration_ms=3,
        size_bytes=99,
    )
    assert store.get(record.id) is record
    found, missing = store.get_many([record.id, "nope"])
    assert [item.id for item in found] == [record.id]
    assert missing == ["nope"]
    assert store.count() == 1
    assert store.delete(record.id) is True
    assert store.delete(record.id) is False


def test_ocr_store_expires_records(monkeypatch):
    monkeypatch.setattr(settings, "ocr_retention_seconds", -1)
    store = OcrStore()
    record = store.put(
        filename="a.png",
        text="x",
        lang="en-US",
        line_count=1,
        width=1,
        height=1,
        duration_ms=1,
        size_bytes=1,
    )
    assert record.is_expired(time.monotonic() + 1)
    assert store.get(record.id) is None
    assert ocr_store is not store
