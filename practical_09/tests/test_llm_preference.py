"""Tests for runtime LLM model preference selection and its API."""

from __future__ import annotations

from fastapi.testclient import TestClient

from app.core.config import settings
from app.main import app
from app.services.llm_service import FallbackLLMService, ProviderClient, llm_service
from tests.conftest import make_provider_spec


def _service_with_candidates() -> FallbackLLMService:
    service = FallbackLLMService(specs=[], timeout_seconds=5.0)
    service.set_candidates(
        [
            ProviderClient(make_provider_spec("openrouter", "m1"), object()),
            ProviderClient(make_provider_spec("groq", "m2"), object()),
            ProviderClient(make_provider_spec("gemini", "m3"), object()),
        ]
    )
    return service


def test_preferred_model_is_tried_first(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "data_dir", tmp_path)
    service = _service_with_candidates()

    assert service.set_preferred("groq:m2") is True
    assert service._ordered_indices()[0] == 1
    assert service._ordered_indices("gemini:m3")[0] == 2
    assert service.set_preferred("unknown-model") is False

    models = service.available_models()
    assert [m["label"] for m in models] == [
        "openrouter:m1",
        "groq:m2",
        "gemini:m3",
    ]
    assert models[1]["preferred"] is True


def test_preference_persists_and_clears(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "data_dir", tmp_path)

    first = _service_with_candidates()
    assert first.set_preferred("groq:m2") is True
    assert (tmp_path / "llm_preference.json").is_file()

    second = _service_with_candidates()
    assert second.load_preference() == "groq:m2"
    assert second._ordered_indices()[0] == 1
    assert second.status()["active_provider"] == "groq:m2"

    assert second.clear_preferred() is True
    assert second._ordered_indices()[0] == 0
    assert second.status()["active_provider"] == "openrouter:m1"
    assert not (tmp_path / "llm_preference.json").exists()
    assert second.load_preference() is None


def test_llm_settings_api(isolated_env, monkeypatch):
    monkeypatch.setattr(
        llm_service,
        "candidates",
        [
            ProviderClient(make_provider_spec("openrouter", "m1"), object()),
            ProviderClient(make_provider_spec("groq", "m2"), object()),
        ],
    )
    monkeypatch.setattr(llm_service, "active_index", 0)
    monkeypatch.setattr(llm_service, "preferred_label", None)
    monkeypatch.setattr(llm_service, "_preference_loaded", False)

    client = TestClient(app)

    status = client.get("/settings/llm")
    assert status.status_code == 200
    body = status.json()
    assert body["configured_count"] == 2
    assert len(body["models"]) == 2

    selected = client.put("/settings/llm", json={"label": "groq:m2"})
    assert selected.status_code == 200
    assert selected.json()["preferred_provider"] == "groq:m2"

    cleared = client.delete("/settings/llm")
    assert cleared.status_code == 200
    assert cleared.json()["preferred_provider"] is None

    invalid = client.put("/settings/llm", json={"label": "does-not-exist"})
    assert invalid.status_code == 400
