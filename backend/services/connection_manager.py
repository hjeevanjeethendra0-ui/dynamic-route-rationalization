"""WebSocket connection manager for realtime tracking clients."""

from __future__ import annotations

import asyncio
from typing import Any, Dict, Iterable, Optional

from fastapi import WebSocket

from backend.utils.logger import get_logger


class ConnectionManager:
    """Safely manage websocket connections and fan-out."""

    def __init__(self) -> None:
        self._connections: set[WebSocket] = set()
        self._lock = asyncio.Lock()
        self.logger = get_logger(self.__class__.__name__)

    async def connect(self, websocket: WebSocket) -> None:
        """Accept and register a websocket."""
        await websocket.accept()
        async with self._lock:
            self._connections.add(websocket)
            client_count = len(self._connections)
        self.logger.info("client connected count=%s", client_count)

    async def disconnect(self, websocket: WebSocket) -> None:
        """Remove a websocket if it is registered."""
        async with self._lock:
            self._connections.discard(websocket)
            client_count = len(self._connections)
        self.logger.info("client disconnected count=%s", client_count)

    async def send_json(self, websocket: WebSocket, payload: Dict[str, Any]) -> bool:
        """Send a payload to a single websocket, removing it on failure."""
        try:
            await websocket.send_json(payload)
            return True
        except Exception:
            await self.disconnect(websocket)
            return False

    async def broadcast(
        self,
        payload: Dict[str, Any],
        targets: Optional[Iterable[WebSocket]] = None,
    ) -> None:
        """Broadcast a payload to all registered clients or a target subset."""
        if targets is None:
            async with self._lock:
                target_connections = list(self._connections)
        else:
            target_connections = list(targets)

        if not target_connections:
            return

        results = await asyncio.gather(
            *(connection.send_json(payload) for connection in target_connections),
            return_exceptions=True,
        )

        stale_connections = [
            connection
            for connection, result in zip(target_connections, results)
            if isinstance(result, Exception)
        ]
        if not stale_connections:
            return

        async with self._lock:
            for connection in stale_connections:
                self._connections.discard(connection)

    async def count(self) -> int:
        """Return the number of active connections."""
        async with self._lock:
            return len(self._connections)

    @property
    def active_count(self) -> int:
        """Best-effort current connection count."""
        return len(self._connections)

    async def close_all(self) -> None:
        """Close and discard all active connections."""
        async with self._lock:
            connections = list(self._connections)
            self._connections.clear()

        for connection in connections:
            try:
                await connection.close()
            except Exception:
                continue
