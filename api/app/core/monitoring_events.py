"""Thread-safe, bounded event hub for live monitoring SSE push updates."""

from __future__ import annotations

import asyncio
import contextlib
import threading
from datetime import UTC, datetime
from typing import Any

DEFAULT_SUBSCRIBER_QUEUE_SIZE = 16


class MonitoringEventHub:
    """Broadcasts lightweight monitoring events to bounded per-client asyncio queues.

    Publishers may run on worker threads or the event loop. Slow consumers drop
    their oldest queued event when full so memory stays bounded and publishers
    never block.
    """

    def __init__(self, default_queue_size: int = DEFAULT_SUBSCRIBER_QUEUE_SIZE) -> None:
        self._default_queue_size = max(1, int(default_queue_size))
        self._lock = threading.Lock()
        self._subscribers: dict[int, tuple[asyncio.AbstractEventLoop, asyncio.Queue[dict[str, Any]]]] = {}

    def subscribe(
        self,
        loop: asyncio.AbstractEventLoop | None = None,
        *,
        maxsize: int | None = None,
    ) -> asyncio.Queue[dict[str, Any]]:
        """Register a bounded subscriber queue bound to ``loop``."""
        target_loop = loop or asyncio.get_running_loop()
        queue_size = max(1, int(maxsize if maxsize is not None else self._default_queue_size))
        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=queue_size)
        with self._lock:
            self._subscribers[id(queue)] = (target_loop, queue)
        return queue

    def unsubscribe(self, queue: asyncio.Queue[dict[str, Any]]) -> None:
        """Remove a previously registered subscriber queue."""
        with self._lock:
            self._subscribers.pop(id(queue), None)

    def subscriber_count(self) -> int:
        """Return the number of currently registered subscribers."""
        with self._lock:
            return len(self._subscribers)

    def clear(self) -> None:
        """Remove all subscribers (primarily for tests)."""
        with self._lock:
            self._subscribers.clear()

    def publish(self, event_type: str, detail: dict[str, Any] | None = None) -> int:
        """Schedule delivery of an event to all active subscribers without blocking."""
        payload: dict[str, Any] = {
            "type": str(event_type),
            "timestamp": datetime.now(UTC).isoformat(),
            "detail": dict(detail) if detail else {},
        }
        with self._lock:
            snapshot = list(self._subscribers.items())

        delivered = 0
        dead_ids: list[int] = []

        for sub_id, (loop, queue) in snapshot:
            if loop.is_closed():
                dead_ids.append(sub_id)
                continue

            def _enqueue(
                target_queue: asyncio.Queue[dict[str, Any]] = queue,
                item: dict[str, Any] = payload,
            ) -> None:
                if target_queue.full():
                    with contextlib.suppress(asyncio.QueueEmpty):
                        target_queue.get_nowait()
                with contextlib.suppress(asyncio.QueueFull):
                    target_queue.put_nowait(item)

            try:
                loop.call_soon_threadsafe(_enqueue)
                delivered += 1
            except RuntimeError:
                dead_ids.append(sub_id)

        if dead_ids:
            with self._lock:
                for sub_id in dead_ids:
                    self._subscribers.pop(sub_id, None)

        return delivered


_hub_lock = threading.Lock()
_monitoring_event_hub: MonitoringEventHub | None = None


def get_monitoring_event_hub() -> MonitoringEventHub:
    """Return the process-wide MonitoringEventHub singleton."""
    global _monitoring_event_hub
    with _hub_lock:
        if _monitoring_event_hub is None:
            _monitoring_event_hub = MonitoringEventHub()
        return _monitoring_event_hub


def publish_monitoring_event(event_type: str, detail: dict[str, Any] | None = None) -> None:
    """Publish a monitoring event to all subscribed SSE listeners."""
    get_monitoring_event_hub().publish(event_type, detail)


__all__ = [
    "DEFAULT_SUBSCRIBER_QUEUE_SIZE",
    "MonitoringEventHub",
    "get_monitoring_event_hub",
    "publish_monitoring_event",
]
