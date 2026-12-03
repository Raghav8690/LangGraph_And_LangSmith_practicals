"""Multi-provider LLM service with automatic fallback on rate limits, timeouts, and errors."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, AsyncGenerator, Sequence, TypeVar

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq
from langchain_openai import ChatOpenAI
from pydantic import BaseModel

from app.core.config import ProviderSpec, settings

logger = logging.getLogger(__name__)
TModel = TypeVar("TModel", bound=BaseModel)


class GenerationStopped(Exception):
    """Raised internally when a user stop event fires during token streaming."""


def _extract_text(chunk_or_msg: Any) -> str:
    """Normalize LangChain message/chunk content into plain text."""
    content = getattr(chunk_or_msg, "content", chunk_or_msg)
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and "text" in item:
                parts.append(str(item["text"]))
        return "".join(parts)
    return str(content)


def _extract_json_object(raw_text: str) -> str:
    """Extract a JSON object from raw model output (stripping markdown fences if present)."""
    cleaned = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
    if fence_match:
        return fence_match.group(1)
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        return cleaned[start : end + 1]
    return cleaned


def _classify_error(exc: Exception) -> str:
    msg = f"{type(exc).__name__}: {exc}".lower()
    if "429" in msg or "rate limit" in msg or "rate_limit" in msg or "quota" in msg or "resource_exhausted" in msg:
        return "rate_limit"
    if isinstance(exc, (TimeoutError, asyncio.TimeoutError)) or "timeout" in msg or "timed out" in msg:
        return "timeout"
    if any(code in msg for code in ("500", "502", "503", "504", "overloaded", "unavailable")):
        return "server_error"
    if any(code in msg for code in ("401", "403", "404", "invalid api key", "model_not_found")):
        return "auth_or_model_error"
    return "provider_error"


@dataclass
class ProviderClient:
    """Runtime wrapper holding a ProviderSpec and instantiated LangChain chat model."""

    spec: ProviderSpec
    client: Any

    @property
    def label(self) -> str:
        return f"{self.spec.provider}:{self.spec.model}"


def _build_client(spec: ProviderSpec, timeout_s: float) -> ProviderClient:
    if spec.provider == "gemini":
        client = ChatGoogleGenerativeAI(
            model=spec.model,
            google_api_key=spec.api_key,
            temperature=spec.temperature,
            timeout=timeout_s,
            max_retries=0,
        )
    elif spec.provider == "groq":
        client = ChatGroq(
            model=spec.model,
            api_key=spec.api_key,
            temperature=spec.temperature,
            timeout=timeout_s,
            max_retries=0,
        )
    else:
        kwargs: dict[str, Any] = {
            "model": spec.model,
            "api_key": spec.api_key,
            "temperature": spec.temperature,
            "timeout": timeout_s,
            "max_retries": 0,
        }
        if spec.base_url:
            kwargs["base_url"] = spec.base_url
        client = ChatOpenAI(**kwargs)
    return ProviderClient(spec=spec, client=client)


class FallbackLLMService:
    """Routes every LLM call across all configured .env providers with instant failover."""

    def __init__(self, specs: list[ProviderSpec] | None = None, timeout_seconds: float | None = None) -> None:
        self.timeout_seconds = timeout_seconds or settings.llm_timeout_seconds
        self.candidates: list[ProviderClient] = [
            _build_client(spec, self.timeout_seconds)
            for spec in (specs if specs is not None else settings.provider_specs)
        ]
        self.active_index: int = 0
        self.recent_fallbacks: list[dict[str, str]] = []
        self.preferred_label: str | None = None
        self._preference_loaded = False

    def set_candidates(self, candidates: list[ProviderClient]) -> None:
        """Replace provider clients (useful for unit tests)."""
        self.candidates = candidates
        self.active_index = 0

    @property
    def preference_path(self) -> Path:
        """Location of the persisted global model preference."""
        return settings.data_dir / "llm_preference.json"

    def resolve_label(self, label: str | None) -> int | None:
        """Map a provider:model label (or bare provider) to a candidate index."""
        if not label:
            return None
        for idx, candidate in enumerate(self.candidates):
            if candidate.label == label:
                return idx
        for idx, candidate in enumerate(self.candidates):
            if candidate.spec.provider == label:
                return idx
        return None

    def available_models(self) -> list[dict[str, Any]]:
        """Describe every configured provider/model candidate."""
        self._ensure_preference_loaded()
        return [
            {
                "label": candidate.label,
                "provider": candidate.spec.provider,
                "model": candidate.spec.model,
                "active": idx == self.active_index,
                "preferred": candidate.label == self.preferred_label,
            }
            for idx, candidate in enumerate(self.candidates)
        ]

    def load_preference(self) -> str | None:
        """Load the persisted global preference, ignoring stale labels."""
        self._preference_loaded = True
        path = self.preference_path
        if not path.is_file():
            self.preferred_label = None
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            self.preferred_label = None
            return None
        label = data.get("label") if isinstance(data, dict) else None
        resolved = self.resolve_label(label) if label else None
        if resolved is not None:
            self.preferred_label = str(label)
            self.active_index = resolved
            return self.preferred_label
        self.preferred_label = None
        return None

    def _ensure_preference_loaded(self) -> None:
        if not self._preference_loaded:
            self.load_preference()

    def _save_preference(self) -> None:
        path = self.preference_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps({"label": self.preferred_label}, indent=2),
            encoding="utf-8",
        )

    def set_preferred(self, label: str) -> bool:
        """Pin a configured provider/model as the first choice for future calls."""
        self._ensure_preference_loaded()
        idx = self.resolve_label(label)
        if idx is None:
            return False
        self.preferred_label = self.candidates[idx].label
        self.active_index = idx
        self._save_preference()
        return True

    def clear_preferred(self) -> bool:
        """Remove the pinned preference and return to the fallback order."""
        self._ensure_preference_loaded()
        self.preferred_label = None
        self.active_index = 0
        path = self.preference_path
        if path.is_file():
            with contextlib.suppress(OSError):
                path.unlink()
        return True

    def _ordered_indices(self, preferred_label: str | None = None) -> list[int]:
        if not self.candidates:
            return []
        self._ensure_preference_loaded()
        label = preferred_label or self.preferred_label
        start = self.active_index
        if label:
            resolved = self.resolve_label(label)
            if resolved is not None:
                start = resolved
        start = start % len(self.candidates)
        return [start] + [i for i in range(len(self.candidates)) if i != start]

    def _record_fallback(self, failed: str, reason: str, next_candidate: str | None) -> dict[str, str]:
        event = {
            "failed_provider": failed,
            "reason": reason,
            "next_provider": next_candidate or "none",
        }
        self.recent_fallbacks.append(event)
        self.recent_fallbacks = self.recent_fallbacks[-25:]
        logger.warning("LLM fallback: %s failed (%s) -> %s", failed, reason, next_candidate or "exhausted")
        return event

    def status(self) -> dict[str, Any]:
        self._ensure_preference_loaded()
        return {
            "configured_count": len(self.candidates),
            "providers": [c.label for c in self.candidates],
            "active_provider": self.candidates[self.active_index].label if self.candidates else None,
            "preferred_provider": self.preferred_label,
            "models": self.available_models(),
            "recent_fallbacks": self.recent_fallbacks[-10:],
        }

    async def agenerate(
        self,
        messages: Sequence[BaseMessage],
        preferred_label: str | None = None,
    ) -> tuple[str, str, list[dict[str, str]]]:
        """Generate a full text response with automatic multi-provider fallback."""
        if not self.candidates:
            raise RuntimeError("No LLM providers configured in .env.")

        order = self._ordered_indices(preferred_label)
        fallback_events: list[dict[str, str]] = []
        errors: list[str] = []

        for pos, idx in enumerate(order):
            candidate = self.candidates[idx]
            try:
                response = await asyncio.wait_for(
                    candidate.client.ainvoke(list(messages)),
                    timeout=self.timeout_seconds,
                )
                text = _extract_text(response).strip()
                if not text:
                    raise ValueError(f"Empty response from {candidate.label}")
                self.active_index = idx
                return text, candidate.label, fallback_events
            except Exception as exc:
                kind = _classify_error(exc)
                errors.append(f"{candidate.label} [{kind}]: {exc}")
                next_label = self.candidates[order[pos + 1]].label if pos + 1 < len(order) else None
                fallback_events.append(self._record_fallback(candidate.label, f"{kind}: {exc}", next_label))

        raise RuntimeError("All configured LLM providers failed: " + " | ".join(errors))

    async def _anext_or_stop(
        self,
        stream_iter: AsyncGenerator[Any, None],
        stop_event: asyncio.Event,
    ) -> Any:
        """Await the next stream chunk, but return early when the stop event fires."""
        next_task = asyncio.ensure_future(stream_iter.__anext__())
        stop_task = asyncio.ensure_future(stop_event.wait())
        try:
            done, _pending = await asyncio.wait(
                {next_task, stop_task},
                return_when=asyncio.FIRST_COMPLETED,
            )
            if stop_task in done and stop_task.result():
                next_task.cancel()
                with contextlib.suppress(BaseException):
                    await next_task
                raise GenerationStopped
            return next_task.result()
        finally:
            if not stop_task.done():
                stop_task.cancel()
            with contextlib.suppress(BaseException):
                await stop_task

    async def astream_tokens(
        self,
        messages: Sequence[BaseMessage],
        stop_event: asyncio.Event | None = None,
        preferred_label: str | None = None,
    ) -> AsyncGenerator[tuple[str, Any], None]:
        """Stream LLM tokens with automatic fallback on rate limits or provider failures.

        Yields tuples of:
          ("provider", provider_label)
          ("fallback", fallback_event_dict)
          ("token", text_chunk)

        When ``stop_event`` is set, streaming stops promptly (even mid-wait for
        the next token) and the provider stream is closed.
        """
        if not self.candidates:
            raise RuntimeError("No LLM providers configured in .env.")

        order = self._ordered_indices(preferred_label)
        errors: list[str] = []

        for pos, idx in enumerate(order):
            if stop_event is not None and stop_event.is_set():
                return
            candidate = self.candidates[idx]
            emitted_any = False
            yield ("provider", candidate.label)
            stream_iter: AsyncGenerator[Any, None] | None = None
            try:
                async def _iterate():
                    async for chunk in candidate.client.astream(list(messages)):
                        yield chunk

                stream_iter = _iterate()
                while True:
                    try:
                        if stop_event is None:
                            chunk = await asyncio.wait_for(
                                stream_iter.__anext__(), timeout=self.timeout_seconds
                            )
                        else:
                            chunk = await self._anext_or_stop(stream_iter, stop_event)
                    except StopAsyncIteration:
                        break
                    except GenerationStopped:
                        return
                    token = _extract_text(chunk)
                    if token:
                        emitted_any = True
                        yield ("token", token)

                if not emitted_any:
                    raise ValueError(f"Stream from {candidate.label} produced 0 tokens")

                self.active_index = idx
                return
            except Exception as exc:
                kind = _classify_error(exc)
                errors.append(f"{candidate.label} [{kind}]: {exc}")
                next_label = self.candidates[order[pos + 1]].label if pos + 1 < len(order) else None
                event = self._record_fallback(candidate.label, f"{kind}: {exc}", next_label)
                yield ("fallback", event)
                if emitted_any:
                    yield ("reset_stream", "")
            finally:
                if stream_iter is not None:
                    with contextlib.suppress(BaseException):
                        await stream_iter.aclose()

        raise RuntimeError("All configured LLM providers failed during streaming: " + " | ".join(errors))

    async def ainvoke_structured(
        self,
        messages: Sequence[BaseMessage],
        schema: type[TModel],
        preferred_label: str | None = None,
    ) -> tuple[TModel, str, list[dict[str, str]]]:
        """Invoke an LLM expecting a Pydantic-validated object, with multi-provider fallback."""
        if not self.candidates:
            raise RuntimeError("No LLM providers configured in .env.")

        order = self._ordered_indices(preferred_label)
        fallback_events: list[dict[str, str]] = []
        errors: list[str] = []

        schema_json = json.dumps(schema.model_json_schema(), indent=2)
        json_fallback_suffix = (
            "\n\nRespond ONLY with a single valid JSON object matching this schema:\n"
            f"{schema_json}"
        )

        for pos, idx in enumerate(order):
            candidate = self.candidates[idx]
            try:
                # Try native structured output first; fall back to JSON text parsing on the same candidate if unsupported.
                try:
                    structured = candidate.client.with_structured_output(schema)
                    result = await asyncio.wait_for(
                        structured.ainvoke(list(messages)),
                        timeout=self.timeout_seconds,
                    )
                    if isinstance(result, schema):
                        self.active_index = idx
                        return result, candidate.label, fallback_events
                    if isinstance(result, dict):
                        parsed = schema.model_validate(result)
                        self.active_index = idx
                        return parsed, candidate.label, fallback_events
                except Exception as structured_exc:
                    logger.debug(
                        "Structured output fallback to JSON text on %s: %s",
                        candidate.label,
                        structured_exc,
                    )

                augmented = list(messages)
                if augmented and isinstance(augmented[0], SystemMessage):
                    augmented[0] = SystemMessage(content=f"{augmented[0].content}{json_fallback_suffix}")
                else:
                    augmented.append(HumanMessage(content=json_fallback_suffix))

                raw_resp = await asyncio.wait_for(
                    candidate.client.ainvoke(augmented),
                    timeout=self.timeout_seconds,
                )
                raw_text = _extract_text(raw_resp)
                json_str = _extract_json_object(raw_text)
                parsed = schema.model_validate_json(json_str)
                self.active_index = idx
                return parsed, candidate.label, fallback_events
            except Exception as exc:
                kind = _classify_error(exc)
                errors.append(f"{candidate.label} [{kind}]: {exc}")
                next_label = self.candidates[order[pos + 1]].label if pos + 1 < len(order) else None
                fallback_events.append(self._record_fallback(candidate.label, f"{kind}: {exc}", next_label))

        raise RuntimeError("All configured LLM providers failed for structured call: " + " | ".join(errors))


llm_service = FallbackLLMService()
