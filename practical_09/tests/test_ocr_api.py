"""Tests for the /images/ocr API and OCR-aware chat plumbing."""

from __future__ import annotations

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

from app.main import app
from app.services.llm_service import ProviderClient, llm_service
from app.services.ocr_service import OcrResult
from tests.conftest import make_provider_spec

FAKE_TEXT = "Invoice Total: 12,345 USD\nDue date: 2026-01-15"


class _FakeOcrService:
    def __init__(self, available: bool = True) -> None:
        self.available = available

    def check_available(self, lang: str | None = None) -> dict:
        if self.available:
            return {"status": "ok", "lang": lang or "en-US", "error": None}
        return {"status": "unavailable", "lang": lang or "en-US", "error": "OCR missing"}

    async def recognize(self, image_bytes: bytes, lang: str | None = None) -> OcrResult:
        return OcrResult(
            text=FAKE_TEXT,
            line_count=2,
            lang=lang or "en-US",
            width=640,
            height=480,
            duration_ms=12,
        )


class _FakeOcrLlm:
    def with_structured_output(self, schema):
        class _Runner:
            async def ainvoke(self, _messages):
                name = schema.__name__
                if name == "MemoryExtractionResult":
                    return schema(memories=[])
                if name == "ConflictResolutionResult":
                    return schema(action="no_change", reason="same")
                return schema()

        return _Runner()

    async def ainvoke(self, _messages):
        return AIMessage(content="The invoice total is 12,345 USD.")

    async def astream(self, _messages):
        for chunk in ["The invoice ", "total is ", "12,345 USD."]:
            yield AIMessage(content=chunk)


def _fake_llm(monkeypatch):
    monkeypatch.setattr(
        llm_service,
        "candidates",
        [ProviderClient(make_provider_spec("groq", "ocr-test"), _FakeOcrLlm())],
    )
    llm_service.active_index = 0


def test_ocr_upload_rejects_too_many_images(isolated_env, monkeypatch):
    import app.api.images as images_api

    monkeypatch.setattr(images_api, "ocr_service", _FakeOcrService())
    client = TestClient(app)
    files = [("files", (f"img{i}.png", b"fake", "image/png")) for i in range(6)]
    res = client.post("/images/ocr", files=files)
    assert res.status_code == 400
    assert "at most" in res.json()["detail"].lower()


def test_ocr_upload_reports_unavailable_engine(isolated_env, monkeypatch):
    import app.api.images as images_api

    monkeypatch.setattr(images_api, "ocr_service", _FakeOcrService(available=False))
    client = TestClient(app)
    res = client.post("/images/ocr", files=[("files", ("img.png", b"fake", "image/png"))])
    assert res.status_code == 503
    assert "OCR missing" in res.json()["detail"]


def test_ocr_upload_then_chat_uses_ocr_context(isolated_env, monkeypatch):
    import app.api.images as images_api

    monkeypatch.setattr(images_api, "ocr_service", _FakeOcrService())
    _fake_llm(monkeypatch)
    client = TestClient(app)

    upload = client.post(
        "/images/ocr",
        files=[("files", ("receipt.png", b"fake", "image/png"))],
    )
    assert upload.status_code == 200
    uploaded = upload.json()
    assert uploaded["total_chars"] == len(FAKE_TEXT)
    assert uploaded["images"][0]["filename"] == "receipt.png"
    image_id = uploaded["images"][0]["id"]

    chat = client.post(
        "/chat",
        json={"message": "What is the invoice total?", "image_ids": [image_id]},
    )
    assert chat.status_code == 200
    body = chat.json()
    assert "12,345" in body["answer"]
    assert body["use_rag"] is False
    assert body["ocr_chars"] == len(FAKE_TEXT)
    assert body["ocr_images"][0]["filename"] == "receipt.png"
    assert body["route_reason"] == "Image OCR Q&A"

    history = client.get(f"/conversations/{body['conversation_id']}/messages").json()
    user_message = next(m for m in history if m["role"] == "user")
    assert user_message["metadata"]["attached_images"][0]["text"] == FAKE_TEXT


def test_ocr_stream_emits_ocr_context(isolated_env, monkeypatch):
    import app.api.images as images_api

    monkeypatch.setattr(images_api, "ocr_service", _FakeOcrService())
    _fake_llm(monkeypatch)
    client = TestClient(app)

    upload = client.post(
        "/images/ocr",
        files=[("files", ("receipt.png", b"fake", "image/png"))],
    )
    image_id = upload.json()["images"][0]["id"]

    with client.stream(
        "POST",
        "/chat/stream",
        json={"message": "Summarize this receipt.", "image_ids": [image_id]},
    ) as response:
        assert response.status_code == 200
        raw = response.read().decode("utf-8")

    assert "event: context" in raw
    assert "receipt.png" in raw
    assert "event: token" in raw
    assert "event: done" in raw
