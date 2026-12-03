"""Application configuration loaded from .env and sensible defaults."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parents[2]  # practical_09/
REPO_ROOT = BASE_DIR.parent


def _load_env() -> Path | None:
    """Load .env from practical_09/ first if present, otherwise repository root."""
    for candidate in (BASE_DIR / ".env", REPO_ROOT / ".env"):
        if candidate.is_file():
            load_dotenv(candidate, override=False)
            return candidate
    return None


ENV_FILE = _load_env()


def _is_placeholder(value: str | None) -> bool:
    if not value:
        return True
    lowered = value.strip().lower()
    return not lowered or "your_" in lowered or lowered in {"changeme", "none"}


@dataclass(frozen=True)
class ProviderSpec:
    """Configuration for a single LLM provider candidate."""

    provider: str
    model: str
    api_key: str
    temperature: float
    base_url: str | None = None


def _parse_fallback_order(raw_order: str, default_temp: float) -> list[tuple[str, str | None, float]]:
    parsed: list[tuple[str, str | None, float]] = []
    for chunk in raw_order.split(","):
        item = chunk.strip()
        if not item:
            continue
        temp = default_temp
        if "@" in item:
            item_part, _, temp_part = item.rpartition("@")
            try:
                temp = float(temp_part)
                item = item_part
            except ValueError:
                pass
        provider, _, model = item.partition(":")
        parsed.append((provider.strip().lower(), model.strip() or None, temp))
    return parsed


def load_provider_specs() -> list[ProviderSpec]:
    """Build ordered list of all configured LLM providers for automatic fallback.

    Includes entries from LLM_FALLBACK_ORDER first, then appends any remaining
    configured providers from .env (groq, openrouter, gemini, openai) so all
    available LLMs participate in fallback.
    """
    default_temp = float(os.getenv("LLM_TEMPERATURE", "0"))
    raw_order = os.getenv(
        "LLM_FALLBACK_ORDER",
        "openrouter,groq,gemini,openai",
    )
    entries = _parse_fallback_order(raw_order, default_temp)
    seen_providers = {p for p, _, _ in entries}
    for extra in ("openrouter", "groq", "gemini", "openai"):
        if extra not in seen_providers:
            entries.append((extra, None, default_temp))

    provider_meta = {
        "openrouter": {
            "key_env": "OPENROUTER_API_KEY",
            "model_env": "OPENROUTER_MODEL",
            "default_model": "nvidia/nemotron-3-ultra-550b-a55b:free",
            "base_url": "https://openrouter.ai/api/v1",
        },
        "groq": {
            "key_env": "GROQ_API_KEY",
            "model_env": "GROQ_MODEL",
            "default_model": "openai/gpt-oss-120b",
            "base_url": None,
        },
        "gemini": {
            "key_env": "GEMINI_API_KEY",
            "model_env": "GEMINI_MODEL",
            "default_model": "gemini-2.5-flash",
            "base_url": None,
        },
        "openai": {
            "key_env": "OPENAI_API_KEY",
            "model_env": "OPENAI_MODEL",
            "default_model": "gpt-4o-mini",
            "base_url": None,
        },
    }

    specs: list[ProviderSpec] = []
    for provider, model_override, temp in entries:
        meta = provider_meta.get(provider)
        if not meta:
            continue
        api_key = os.getenv(meta["key_env"], "").strip()
        if _is_placeholder(api_key):
            continue
        model = model_override or os.getenv(meta["model_env"], meta["default_model"]).strip()
        specs.append(
            ProviderSpec(
                provider=provider,
                model=model,
                api_key=api_key,
                temperature=temp,
                base_url=meta["base_url"],
            )
        )
    return specs


@dataclass
class Settings:
    """Central runtime configuration."""

    data_dir: Path = field(default_factory=lambda: Path(os.getenv("CHATBOT_DATA_DIR", str(BASE_DIR / "data"))))
    uploads_dir: Path = field(init=False)
    db_path: Path = field(init=False)
    memory_index_path: Path = field(init=False)
    rag_index_path: Path = field(init=False)

    embedding_model_name: str = field(
        default_factory=lambda: os.getenv("EMBEDDING_MODEL_NAME", "sentence-transformers/all-MiniLM-L6-v2")
    )
    embedding_dimension: int = 384
    default_user_id: str = "default-user"

    llm_timeout_seconds: float = field(default_factory=lambda: float(os.getenv("LLM_TIMEOUT_SECONDS", "20")))
    llm_max_retries_per_provider: int = field(default_factory=lambda: int(os.getenv("LLM_MAX_RETRIES", "1")))

    memory_top_k: int = 5
    rag_top_k: int = 5
    rag_chunk_size: int = 900
    rag_chunk_overlap: int = 150
    rag_min_score: float = field(default_factory=lambda: float(os.getenv("RAG_MIN_SCORE", "0.2")))

    # Local image OCR (Windows.Media.Ocr via winocr) — no API key required.
    ocr_lang: str = field(default_factory=lambda: os.getenv("OCR_LANG", "en-US"))
    ocr_max_images: int = field(default_factory=lambda: int(os.getenv("OCR_MAX_IMAGES", "5")))
    ocr_max_bytes: int = field(
        default_factory=lambda: int(os.getenv("OCR_MAX_BYTES", str(8 * 1024 * 1024)))
    )
    ocr_max_concurrency: int = field(
        default_factory=lambda: int(os.getenv("OCR_MAX_CONCURRENCY", "1"))
    )
    ocr_retention_seconds: int = field(
        default_factory=lambda: int(os.getenv("OCR_RETENTION_SECONDS", "1800"))
    )
    ocr_summary_threshold_chars: int = field(
        default_factory=lambda: int(os.getenv("OCR_SUMMARY_THRESHOLD_CHARS", "6000"))
    )
    ocr_summary_chunk_size: int = field(
        default_factory=lambda: int(os.getenv("OCR_SUMMARY_CHUNK_SIZE", "2000"))
    )
    ocr_summary_chunk_overlap: int = field(
        default_factory=lambda: int(os.getenv("OCR_SUMMARY_CHUNK_OVERLAP", "200"))
    )

    provider_specs: list[ProviderSpec] = field(default_factory=load_provider_specs)

    def __post_init__(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.uploads_dir = self.data_dir / "uploads"
        self.uploads_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.data_dir / "memory.db"
        self.memory_index_path = self.data_dir / "memory.index"
        self.rag_index_path = self.data_dir / "rag.index"


settings = Settings()
