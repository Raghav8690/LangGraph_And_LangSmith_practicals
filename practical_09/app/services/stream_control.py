"""In-process registry of active chat streams for user-initiated stop requests."""

from __future__ import annotations

import asyncio


class StreamControl:
    """Maps a stream id to an event the streaming generator polls.

    The app runs a single backend worker, so an in-memory registry is
    sufficient. A stop request sets the event; the generator stops gracefully
    and persists the partial answer.
    """

    def __init__(self) -> None:
        self._streams: dict[str, asyncio.Event] = {}

    def register(self, stream_id: str) -> asyncio.Event:
        event = asyncio.Event()
        self._streams[stream_id] = event
        return event

    def request_stop(self, stream_id: str) -> bool:
        event = self._streams.get(stream_id)
        if event is None:
            return False
        event.set()
        return True

    def is_stopping(self, stream_id: str) -> bool:
        event = self._streams.get(stream_id)
        return bool(event and event.is_set())

    def unregister(self, stream_id: str) -> None:
        self._streams.pop(stream_id, None)

    @property
    def active_count(self) -> int:
        return len(self._streams)


stream_control = StreamControl()
