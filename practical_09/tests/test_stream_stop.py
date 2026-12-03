"""Tests for user-initiated stop of streamed LLM generation."""

from __future__ import annotations

import asyncio
import json
import threading
import time

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, HumanMessage

from app.database import repository as repo
from app.database.connection import session_scope
from app.main import app
from app.services.llm_service import FallbackLLMService, ProviderClient, llm_service
from app.services.stream_control import StreamControl
from tests.conftest import make_provider_spec


class _SlowStreamingClient:
    """Yields a few tokens with a delay so a stop can interrupt mid-stream."""

    def __init__(self, tokens: list[str], delay: float = 0.02) -> None:
        self.tokens = tokens
        self.delay = delay

    async def astream(self, _messages):
        for token in self.tokens:
            await asyncio.sleep(self.delay)
            yield AIMessage(content=token)


def test_astream_tokens_stops_after_stop_event():
    async def scenario() -> list[str]:
        service = FallbackLLMService(specs=[], timeout_seconds=5.0)
        service.set_candidates(
            [
                ProviderClient(
                    make_provider_spec("groq", "slow-model"),
                    _SlowStreamingClient(["one", "two", "three", "four"]),
                )
            ]
        )
        stop_event = asyncio.Event()
        received: list[str] = []
        async for kind, data in service.astream_tokens(
            [HumanMessage(content="hello")],
            stop_event=stop_event,
        ):
            if kind == "token":
                received.append(str(data))
                stop_event.set()
        return received

    received = asyncio.run(scenario())
    assert received == ["one"]


def test_astream_tokens_respects_preset_stop_event():
    async def scenario() -> list[str]:
        service = FallbackLLMService(specs=[], timeout_seconds=5.0)
        service.set_candidates(
            [
                ProviderClient(
                    make_provider_spec("groq", "slow-model"),
                    _SlowStreamingClient(["one", "two"]),
                )
            ]
        )
        stop_event = asyncio.Event()
        stop_event.set()
        received: list[str] = []
        async for kind, data in service.astream_tokens(
            [HumanMessage(content="hello")],
            stop_event=stop_event,
        ):
            if kind == "token":
                received.append(str(data))
        return received

    assert asyncio.run(scenario()) == []


def test_stream_control_registry():
    control = StreamControl()
    event = control.register("stream-1")
    assert not event.is_set()
    assert control.request_stop("stream-1") is True
    assert event.is_set()
    assert control.is_stopping("stream-1") is True
    control.unregister("stream-1")
    assert control.request_stop("stream-1") is False


def test_stop_unknown_stream_returns_404(isolated_env):
    client = TestClient(app)
    response = client.post("/chat/stream/missing-stream/stop")
    assert response.status_code == 404


def test_stream_stop_saves_partial_answer(isolated_env, monkeypatch):
    monkeypatch.setattr(
        llm_service,
        "candidates",
        [
            ProviderClient(
                make_provider_spec("groq", "slow-model"),
                _SlowStreamingClient(["alpha", "beta", "gamma"], delay=0.05),
            )
        ],
    )
    monkeypatch.setattr(llm_service, "active_index", 0)

    conversation_id = ""
    stream_id = ""
    partial = ""
    stopped_done = False
    stop_thread: threading.Thread | None = None

    client = TestClient(app)
    with client.stream(
        "POST",
        "/chat/stream",
        json={"message": "Tell me a short story."},
    ) as response:
        assert response.status_code == 200
        current_event = ""
        for line in response.iter_lines():
            if line.startswith("event:"):
                current_event = line[6:].strip()
                continue
            if not line.startswith("data:"):
                continue
            payload = json.loads(line[5:].strip())
            if current_event == "conversation":
                conversation_id = payload["conversation_id"]
                stream_id = payload["stream_id"]
            elif current_event == "token":
                partial += payload.get("text", "")
                if stop_thread is None and partial:
                    def _request_stop() -> None:
                        time.sleep(0.05)
                        client.post(f"/chat/stream/{stream_id}/stop")

                    stop_thread = threading.Thread(target=_request_stop)
                    stop_thread.start()
            elif current_event == "done":
                stopped_done = bool(payload.get("stopped"))
                break

    if stop_thread is not None:
        stop_thread.join()

    with session_scope() as db:
        messages = repo.get_conversation_messages(
            db, "default-user", conversation_id, limit=10
        )
    assistant = [m for m in messages if m.role == "assistant"][-1]
    metadata = json.loads(assistant.metadata_json or "{}")

    assert stopped_done is True
    assert metadata.get("stopped") is True
    assert partial
    assert assistant.content == partial.strip()
