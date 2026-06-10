"""Redis-backed optional pub/sub broker for realtime vehicle events."""

from __future__ import annotations

import asyncio
import json
import os
from typing import Any, Awaitable, Callable, Dict, Optional

from backend.utils.logger import get_logger

try:  # pragma: no cover - optional dependency
    from redis import asyncio as redis_async  # type: ignore
except Exception:  # pragma: no cover - optional dependency
    redis_async = None


class RealtimeBroker:
    """Publish realtime events through Redis when configured."""

    def __init__(self, channel: str = "vehicle-tracking-events") -> None:
        self.channel = os.getenv("REDIS_CHANNEL", channel)
        self.redis_url = os.getenv("REDIS_URL", "").strip()
        self._redis = None
        self._pubsub = None
        self._listener_task: Optional[asyncio.Task] = None
        self._callback: Optional[Callable[[Dict[str, Any]], Awaitable[None]]] = None
        self.logger = get_logger(self.__class__.__name__)

    @property
    def enabled(self) -> bool:
        """Whether Redis-backed fanout is enabled."""
        return bool(self.redis_url and redis_async is not None)

    @property
    def mode(self) -> str:
        """Return the active broker mode."""
        if self.enabled:
            return "redis"
        return "single-worker"

    async def start(
        self,
        callback: Callable[[Dict[str, Any]], Awaitable[None]],
    ) -> None:
        """Start listening for brokered events."""
        self._callback = callback
        if not self.redis_url:
            self.logger.warning(
                "REDIS_URL is not configured. Realtime fanout is running in single-worker mode."
            )
            return
        if redis_async is None:
            self.logger.warning(
                "REDIS_URL is configured but the 'redis' package is unavailable. Falling back to single-worker mode."
            )
            return

        self._redis = redis_async.from_url(self.redis_url, decode_responses=True)
        self._pubsub = self._redis.pubsub()
        await self._pubsub.subscribe(self.channel)
        self._listener_task = asyncio.create_task(self._listen(), name="realtime-broker-listener")
        self.logger.info("realtime broker started mode=redis channel=%s", self.channel)

    async def stop(self) -> None:
        """Stop broker subscriptions and release Redis resources."""
        if self._listener_task is not None:
            self._listener_task.cancel()
            try:
                await self._listener_task
            except asyncio.CancelledError:
                pass
            self._listener_task = None

        if self._pubsub is not None:
            try:
                await self._pubsub.unsubscribe(self.channel)
                close_pubsub = getattr(self._pubsub, "aclose", None) or getattr(self._pubsub, "close", None)
                if close_pubsub is not None:
                    await close_pubsub()
            except Exception:
                pass
            self._pubsub = None

        if self._redis is not None:
            try:
                close_redis = getattr(self._redis, "aclose", None) or getattr(self._redis, "close", None)
                if close_redis is not None:
                    await close_redis()
            except Exception:
                pass
            self._redis = None

    async def publish(self, payload: Dict[str, Any]) -> bool:
        """Publish an event to Redis when enabled."""
        if not self.enabled or self._redis is None:
            return False

        await self._redis.publish(self.channel, json.dumps(payload))
        return True

    async def _listen(self) -> None:
        if self._pubsub is None or self._callback is None:
            return

        while True:
            try:
                message = await self._pubsub.get_message(
                    ignore_subscribe_messages=True,
                    timeout=1.0,
                )
                if message is None:
                    await asyncio.sleep(0.05)
                    continue

                raw_payload = message.get("data")
                if not raw_payload:
                    continue

                payload = json.loads(raw_payload)
                await self._callback(payload)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self.logger.warning("realtime broker listener error: %s", exc)
                await asyncio.sleep(1.0)
