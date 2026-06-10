"""Graph load update logic after route assignment.

Change #4 – Federated load balancing across server instances
------------------------------------------------------------
``edge_load_history`` is now optionally backed by Redis so that every
backend process shares the same load state.  When REDIS_URL is not set
(or the ``redis`` package is absent) the service falls back transparently
to the original in-process dict, keeping single-worker deployments unaffected.

Redis key layout
~~~~~~~~~~~~~~~~
    edge_load:<segment_key>  →  float string

A TTL of 600 s is applied on every write so stale entries from crashed
instances expire automatically without a separate cleanup job.
"""

from __future__ import annotations

import asyncio
import os
from typing import Dict, List

import networkx as nx

from backend.utils.logger import get_logger

_REDIS_KEY_PREFIX = "edge_load:"
_REDIS_TTL_S = 600

logger = get_logger("LoadBalancer")

try:  # pragma: no cover
    from redis import asyncio as _redis_async  # type: ignore
except Exception:  # pragma: no cover
    _redis_async = None  # type: ignore


class LoadBalancer:
    """Updates dynamic edge load state for selected routes.

    All existing sync methods (apply_saved_loads, update_load, release_load,
    decay_load) keep their original call signatures so no callers need
    changes.  When REDIS_URL is configured, each write is also pushed to
    Redis so that multiple backend instances share one consistent load state.
    Async variants (async_apply_saved_loads, async_update_load) are provided
    for use inside async callers to avoid blocking the event loop.
    """

    def __init__(self) -> None:
        self.edge_load_history: Dict[str, float] = {}
        self._redis_url: str = os.getenv("REDIS_URL", "").strip()
        self._redis = None
        self._redis_available: bool = bool(self._redis_url and _redis_async is not None)

        if self._redis_available:
            logger.info("LoadBalancer: Redis federated mode  url=%s", self._redis_url)
        else:
            logger.info("LoadBalancer: single-process in-memory mode")

    # ------------------------------------------------------------------
    # Internal Redis helpers
    # ------------------------------------------------------------------

    async def _get_redis(self):
        if self._redis is None and self._redis_available:
            try:
                self._redis = _redis_async.from_url(
                    self._redis_url, decode_responses=True
                )
            except Exception as exc:
                logger.warning("LoadBalancer: Redis connection failed: %s", exc)
                self._redis_available = False
        return self._redis

    async def _redis_set(self, key: str, value: float) -> None:
        client = await self._get_redis()
        if client is None:
            return
        try:
            await client.setex(f"{_REDIS_KEY_PREFIX}{key}", _REDIS_TTL_S, str(value))
        except Exception as exc:
            logger.debug("LoadBalancer: Redis write error: %s", exc)

    async def _redis_delete(self, key: str) -> None:
        client = await self._get_redis()
        if client is None:
            return
        try:
            await client.delete(f"{_REDIS_KEY_PREFIX}{key}")
        except Exception as exc:
            logger.debug("LoadBalancer: Redis delete error: %s", exc)

    async def _redis_get_all(self) -> Dict[str, float]:
        client = await self._get_redis()
        if client is None:
            return {}
        try:
            keys = await client.keys(f"{_REDIS_KEY_PREFIX}*")
            if not keys:
                return {}
            values = await client.mget(*keys)
            result: Dict[str, float] = {}
            for k, v in zip(keys, values):
                if v is not None:
                    seg = k[len(_REDIS_KEY_PREFIX):]
                    try:
                        result[seg] = float(v)
                    except ValueError:
                        pass
            return result
        except Exception as exc:
            logger.debug("LoadBalancer: Redis read-all error: %s", exc)
            return {}

    def _fire(self, coro) -> None:
        """Schedule a Redis coroutine without blocking the caller."""
        try:
            loop = asyncio.get_event_loop()
            if loop.is_running():
                loop.create_task(coro)
            else:
                loop.run_until_complete(coro)
        except Exception as exc:
            logger.debug("LoadBalancer: background Redis task error: %s", exc)

    # ------------------------------------------------------------------
    # Public sync API  (unchanged call signatures)
    # ------------------------------------------------------------------

    def apply_saved_loads(self, graph: nx.Graph) -> None:
        """Apply persisted loads to the current request graph.

        In Redis mode, attempts a synchronous Redis refresh of the local
        cache before applying, so loads written by other backend instances
        are visible immediately.
        """
        if self._redis_available:
            try:
                loop = asyncio.get_event_loop()
                if not loop.is_running():
                    fresh = loop.run_until_complete(self._redis_get_all())
                    self.edge_load_history.update(fresh)
            except Exception:
                pass  # fall back to local cache silently

        for u, v in graph.edges:
            key = graph[u][v].get("segment_key")
            if key and key in self.edge_load_history:
                graph[u][v]["load"] = self.edge_load_history[key]

    def update_load(self, graph: nx.Graph, path: List[int], amount: float = 1.0) -> None:
        """Increase load on each traversed edge and mirror to Redis."""
        if len(path) < 2:
            return
        for u, v in zip(path, path[1:]):
            if not graph.has_edge(u, v):
                continue
            edge = graph[u][v]
            capacity = max(float(edge.get("capacity", 1.0)), 1.0)
            edge["load"] = min(capacity, float(edge.get("load", 0.0)) + amount)
            seg = edge.get("segment_key")
            if seg:
                self.edge_load_history[seg] = float(edge["load"])
                if self._redis_available:
                    self._fire(self._redis_set(seg, float(edge["load"])))

    def release_load(self, graph: nx.Graph, path: List[int], amount: float = 1.0) -> None:
        """Decrease load on each edge of a released route."""
        if len(path) < 2:
            return
        for u, v in zip(path, path[1:]):
            if not graph.has_edge(u, v):
                continue
            edge = graph[u][v]
            edge["load"] = max(0.0, float(edge.get("load", 0.0)) - amount)
            seg = edge.get("segment_key")
            if seg:
                new_load = float(edge["load"])
                if new_load < 0.05:
                    self.edge_load_history.pop(seg, None)
                    if self._redis_available:
                        self._fire(self._redis_delete(seg))
                else:
                    self.edge_load_history[seg] = new_load
                    if self._redis_available:
                        self._fire(self._redis_set(seg, new_load))

    def decay_load(self, graph: nx.Graph, decay_factor: float = 0.985) -> None:
        """Decay load gradually so old assignments lose influence."""
        for seg, load in list(self.edge_load_history.items()):
            decayed = max(0.0, load * decay_factor)
            if decayed < 0.05:
                self.edge_load_history.pop(seg, None)
                if self._redis_available:
                    self._fire(self._redis_delete(seg))
            else:
                self.edge_load_history[seg] = decayed
                if self._redis_available:
                    self._fire(self._redis_set(seg, decayed))

        for u, v in graph.edges:
            key = graph[u][v].get("segment_key")
            if key and key in self.edge_load_history:
                graph[u][v]["load"] = self.edge_load_history[key]

    # ------------------------------------------------------------------
    # Async variants – use these from inside async callers
    # ------------------------------------------------------------------

    async def async_apply_saved_loads(self, graph: nx.Graph) -> None:
        """Async apply_saved_loads – fetches fresh Redis state without blocking."""
        if self._redis_available:
            fresh = await self._redis_get_all()
            self.edge_load_history.update(fresh)
        for u, v in graph.edges:
            key = graph[u][v].get("segment_key")
            if key and key in self.edge_load_history:
                graph[u][v]["load"] = self.edge_load_history[key]

    async def async_update_load(
        self, graph: nx.Graph, path: List[int], amount: float = 1.0
    ) -> None:
        """Async update_load – awaits Redis writes rather than fire-and-forget."""
        if len(path) < 2:
            return
        for u, v in zip(path, path[1:]):
            if not graph.has_edge(u, v):
                continue
            edge = graph[u][v]
            capacity = max(float(edge.get("capacity", 1.0)), 1.0)
            edge["load"] = min(capacity, float(edge.get("load", 0.0)) + amount)
            seg = edge.get("segment_key")
            if seg:
                self.edge_load_history[seg] = float(edge["load"])
                if self._redis_available:
                    await self._redis_set(seg, float(edge["load"]))
