"""Local image OCR using the Windows built-in OCR engine (Windows.Media.Ocr via winocr).

No API key, no network, and no models to download are required. The engine is
only available on Windows with at least one OCR language pack installed.
"""

from __future__ import annotations

import asyncio
import logging
import sys
import time
from dataclasses import dataclass
from io import BytesIO

from app.core.config import settings

logger = logging.getLogger(__name__)

_OCR_HINT = (
    "Windows OCR is unavailable. Install a language OCR pack, e.g. run in an "
    'administrator PowerShell: Add-WindowsCapability -Online -Name "Language.OCR~~~en-US~0.0.1.0"'
)


class OcrUnavailableError(RuntimeError):
    """Raised when the Windows OCR engine or requested language pack is missing."""


class OcrDecodeError(ValueError):
    """Raised when the uploaded bytes are not a decodable image."""


@dataclass
class OcrResult:
    """Recognized text and basic image/engine metrics for one image."""

    text: str
    line_count: int
    lang: str
    width: int
    height: int
    duration_ms: int

    def to_dict(self) -> dict:
        return {
            "text": self.text,
            "line_count": self.line_count,
            "lang": self.lang,
            "width": self.width,
            "height": self.height,
            "duration_ms": self.duration_ms,
        }


class WindowsOcrService:
    """Thin async wrapper around ``winocr.recognize_pil_sync`` with a concurrency guard."""

    def __init__(self, lang: str | None = None, concurrency: int | None = None) -> None:
        self.lang = lang or settings.ocr_lang
        self._semaphore = asyncio.Semaphore(max(1, concurrency or settings.ocr_max_concurrency))
        self._checked = False
        self._available = False
        self._error: str | None = None

    def check_available(self, lang: str | None = None) -> dict:
        """Return availability details for the configured (or given) OCR language."""
        target = lang or self.lang
        if sys.platform != "win32":
            self._available = False
            self._error = "OCR requires Windows (Windows.Media.Ocr)."
            return {"status": "unavailable", "lang": target, "error": self._error}
        try:
            from winrt.windows.globalization import Language
            from winrt.windows.media.ocr import OcrEngine
        except Exception as exc:  # pragma: no cover - depends on host platform
            self._available = False
            self._error = f"{_OCR_HINT} ({exc})"
            return {"status": "unavailable", "lang": target, "error": self._error}

        try:
            if not OcrEngine.is_language_supported(Language(target)):
                self._available = False
                self._error = (
                    f"OCR language pack '{target}' is not installed. {_OCR_HINT}"
                )
                return {"status": "unavailable", "lang": target, "error": self._error}
        except Exception as exc:  # pragma: no cover - defensive for winrt quirks
            self._available = False
            self._error = f"{_OCR_HINT} ({exc})"
            return {"status": "unavailable", "lang": target, "error": self._error}

        self._available = True
        self._error = None
        return {"status": "ok", "lang": target, "error": None}

    def _recognize_sync(self, image_bytes: bytes, lang: str) -> OcrResult:
        from PIL import Image, UnidentifiedImageError

        try:
            image = Image.open(BytesIO(image_bytes))
            image.load()
        except (UnidentifiedImageError, OSError) as exc:
            raise OcrDecodeError("Could not read the image. Use a PNG, JPG, or WebP file.") from exc

        width, height = image.size
        if not width or not height:
            raise OcrDecodeError("The image has no pixels to read.")

        try:
            import winocr
        except Exception as exc:  # pragma: no cover - host platform dependent
            raise OcrUnavailableError(_OCR_HINT) from exc

        started = time.perf_counter()
        try:
            raw = winocr.recognize_pil_sync(image, lang)
        except AssertionError as exc:  # winocr asserts on unsupported languages
            raise OcrUnavailableError(f"OCR language pack '{lang}' is not installed.") from exc
        except Exception as exc:  # pragma: no cover - engine-specific failures
            raise OcrUnavailableError(f"Windows OCR failed: {exc}") from exc
        duration_ms = int((time.perf_counter() - started) * 1000)

        lines = raw.get("lines") if isinstance(raw, dict) else None
        line_texts = [
            str(line.get("text", "")).strip()
            for line in (lines or [])
            if isinstance(line, dict)
        ]
        text = "\n".join(part for part in line_texts if part)
        return OcrResult(
            text=text,
            line_count=len([part for part in line_texts if part]),
            lang=lang,
            width=width,
            height=height,
            duration_ms=duration_ms,
        )

    async def recognize(self, image_bytes: bytes, lang: str | None = None) -> OcrResult:
        """OCR one image off the event loop, serialized to the configured concurrency."""
        target = lang or self.lang
        async with self._semaphore:
            return await asyncio.to_thread(self._recognize_sync, image_bytes, target)


ocr_service = WindowsOcrService()
