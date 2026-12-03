"""Ephemeral, TTL-bound cache of OCR results for images attached to a chat turn.

Images are OCR'd eagerly when attached and only held in memory long enough to be
sent with a message. Nothing here touches SQLite or FAISS; OCR context lives in
the resulting user/assistant message metadata instead.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from threading import Lock
from uuid import uuid4

from app.core.config import settings


@dataclass
class OcrRecord:
    """One uploaded image and the text recognized from it."""

    id: str
    filename: str
    text: str
    lang: str
    line_count: int
    width: int
    height: int
    duration_ms: int
    size_bytes: int
    created_at: float = field(default_factory=time.monotonic)

    def is_expired(self, now: float | None = None) -> bool:
        return (now or time.monotonic()) - self.created_at > settings.ocr_retention_seconds

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "filename": self.filename,
            "text": self.text,
            "lang": self.lang,
            "line_count": self.line_count,
            "width": self.width,
            "height": self.height,
            "duration_ms": self.duration_ms,
            "size_bytes": self.size_bytes,
            "char_count": len(self.text),
        }


class OcrStore:
    """In-memory image OCR cache with lazy expiry."""

    def __init__(self) -> None:
        self._records: dict[str, OcrRecord] = {}
        self._lock = Lock()

    def _purge_locked(self) -> None:
        now = time.monotonic()
        expired = [key for key, rec in self._records.items() if rec.is_expired(now)]
        for key in expired:
            self._records.pop(key, None)

    def put(
        self,
        *,
        filename: str,
        text: str,
        lang: str,
        line_count: int,
        width: int,
        height: int,
        duration_ms: int,
        size_bytes: int,
    ) -> OcrRecord:
        record = OcrRecord(
            id=uuid4().hex,
            filename=filename,
            text=text,
            lang=lang,
            line_count=line_count,
            width=width,
            height=height,
            duration_ms=duration_ms,
            size_bytes=size_bytes,
        )
        with self._lock:
            self._purge_locked()
            self._records[record.id] = record
        return record

    def get(self, image_id: str) -> OcrRecord | None:
        with self._lock:
            self._purge_locked()
            return self._records.get(image_id)

    def get_many(self, image_ids: list[str]) -> tuple[list[OcrRecord], list[str]]:
        """Return records in request order plus any ids that are unknown/expired."""
        with self._lock:
            self._purge_locked()
            found: list[OcrRecord] = []
            missing: list[str] = []
            for image_id in image_ids:
                record = self._records.get(image_id)
                if record is None:
                    missing.append(image_id)
                else:
                    found.append(record)
        return found, missing

    def delete(self, image_id: str) -> bool:
        with self._lock:
            return self._records.pop(image_id, None) is not None

    def purge_expired(self) -> int:
        with self._lock:
            before = len(self._records)
            self._purge_locked()
            return before - len(self._records)

    def count(self) -> int:
        with self._lock:
            self._purge_locked()
            return len(self._records)


ocr_store = OcrStore()
