"""Realtime vehicle tracking with smoothing, analytics, and scalable fanout."""

from __future__ import annotations

import asyncio
import math
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Deque, Dict, Iterable, List, Optional, Tuple

from fastapi import WebSocket

from backend.services.connection_manager import ConnectionManager
from backend.services.kalman_filter import LatLngKalmanFilter
from backend.services.realtime_broker import RealtimeBroker
from backend.services.security import normalize_coordinate, validate_vehicle_id
from backend.utils import Coordinate, haversine_distance_m
from backend.utils.logger import get_logger

EARTH_RADIUS_M = 6_371_000.0


@dataclass
class HistoryPoint:
    """A timestamped vehicle sample used for smoothing and analytics."""

    lat: float
    lng: float
    raw_lat: float
    raw_lng: float
    speed: float
    heading: Optional[float]
    timestamp_ms: int


@dataclass
class RoutePlan:
    """Stored route metadata for deviation and ETA calculations."""

    route_id: Optional[str]
    planned_path: List[Coordinate] = field(default_factory=list)
    estimated_distance_m: float = 0.0
    estimated_duration_s: float = 0.0
    congestion_score: float = 0.0


@dataclass
class VehicleState:
    """Centralized vehicle state for realtime tracking and analytics."""

    vehicle_id: str
    lat: float
    lng: float
    raw_lat: float
    raw_lng: float
    speed: float
    heading: Optional[float]
    timestamp: str
    route_id: Optional[str]
    deviation_distance_m: float
    is_deviating: bool
    remaining_distance_m: float
    eta_seconds: Optional[float]
    eta_timestamp: Optional[str]
    anomaly_score: float
    anomaly_reasons: List[str]
    history: Deque[HistoryPoint]
    route_plan: RoutePlan
    update_count: int
    last_seen_epoch_ms: int
    last_ingested_monotonic: float

    def to_payload(self) -> Dict[str, Any]:
        """Serialize the current vehicle state for clients."""
        return {
            "id": self.vehicle_id,
            "lat": self.lat,
            "lng": self.lng,
            "raw_lat": self.raw_lat,
            "raw_lng": self.raw_lng,
            "speed": self.speed,
            "heading": self.heading,
            "timestamp": self.timestamp,
            "route_id": self.route_id,
            "deviation_distance_m": self.deviation_distance_m,
            "is_deviating": self.is_deviating,
            "remaining_distance_m": self.remaining_distance_m,
            "eta_seconds": self.eta_seconds,
            "eta_timestamp": self.eta_timestamp,
            "anomaly_score": self.anomaly_score,
            "anomaly_reasons": self.anomaly_reasons,
            "history_length": len(self.history),
            "planned_points": len(self.route_plan.planned_path),
            "estimated_distance_m": self.route_plan.estimated_distance_m,
            "estimated_duration_s": self.route_plan.estimated_duration_s,
            "congestion_score": self.route_plan.congestion_score,
            "update_count": self.update_count,
        }


class TrackingService:
    """Coordinates websocket clients, vehicle state, smoothing, and fanout."""

    def __init__(
        self,
        deviation_threshold_m: float = 120.0,
        vehicle_ttl_s: float = 120.0,
        min_update_interval_s: float = 1.0,
        history_size: int = 120,
        kalman_process_variance: float = 2e-6,
        kalman_measurement_variance: float = 8e-5,
        load_balancer=None,
        graph_service=None,
    ) -> None:
        self.deviation_threshold_m = deviation_threshold_m
        self.vehicle_ttl_s = vehicle_ttl_s
        self.min_update_interval_s = min_update_interval_s
        self.history_size = history_size
        self.kalman_process_variance = kalman_process_variance
        self.kalman_measurement_variance = kalman_measurement_variance
        self.load_balancer = load_balancer
        self.graph_service = graph_service
        self.connection_manager = ConnectionManager()
        self.broker = RealtimeBroker()
        self._filters: Dict[str, LatLngKalmanFilter] = {}
        self._vehicles: Dict[str, VehicleState] = {}
        self._route_plans: Dict[str, RoutePlan] = {}
        self._alerts: Deque[Dict[str, Any]] = deque(maxlen=100)
        self._cleanup_task: Optional[asyncio.Task] = None
        self._lock = asyncio.Lock()
        self._instance_id = uuid.uuid4().hex
        self.logger = get_logger(self.__class__.__name__)

    async def start(self) -> None:
        """Start broker subscriptions and background cleanup."""
        await self.broker.start(self._handle_broker_event)
        if self._cleanup_task is None:
            self._cleanup_task = asyncio.create_task(self._cleanup_loop(), name="tracking-cleanup-loop")

    async def shutdown(self) -> None:
        """Shutdown background tasks and close open sockets."""
        if self._cleanup_task is not None:
            self._cleanup_task.cancel()
            try:
                await self._cleanup_task
            except asyncio.CancelledError:
                pass
            self._cleanup_task = None

        await self.broker.stop()
        await self.connection_manager.close_all()

    async def connect(self, websocket: WebSocket) -> None:
        """Accept and register a websocket, then send a fleet snapshot."""
        await self.connection_manager.connect(websocket)
        snapshot = await self.snapshot()
        await self.connection_manager.send_json(
            websocket,
            {
                "type": "snapshot",
                "vehicles": snapshot["vehicles"],
                "alerts": snapshot["alerts"],
                "stats": snapshot["stats"],
                "broker_mode": self.broker.mode,
            },
        )

    async def disconnect(self, websocket: WebSocket) -> None:
        """Disconnect a websocket cleanly."""
        await self.connection_manager.disconnect(websocket)

    async def handle_message(self, websocket: WebSocket, payload: Dict[str, Any]) -> None:
        """Handle a websocket message with validation and fallback errors."""
        try:
            message_type = str(payload.get("type", "location_update")).strip().lower()
            if message_type == "route_plan":
                route_plan_event = await self._store_route_plan(payload)
                await self.connection_manager.send_json(websocket, route_plan_event)
                return

            if message_type == "route_released":
                await self._handle_route_released(payload)
                return

            if message_type not in {"location", "location_update"}:
                raise ValueError(f"Unsupported websocket message type: {message_type}")

            vehicle_payload, emitted_events = await self._update_vehicle(payload)
            if vehicle_payload is None:
                return

            for event in emitted_events:
                await self._emit_event(event)
        except ValueError as exc:
            await self.connection_manager.send_json(
                websocket,
                {"type": "error", "message": str(exc)},
            )
        except Exception as exc:
            self.logger.warning("tracking message failure: %s", exc)
            await self.connection_manager.send_json(
                websocket,
                {"type": "error", "message": "Failed to process tracking update."},
            )

    async def snapshot(self) -> Dict[str, Any]:
        """Return a consistent admin snapshot of the fleet."""
        async with self._lock:
            vehicles = [
                state.to_payload()
                for state in sorted(
                    self._vehicles.values(),
                    key=lambda item: item.last_seen_epoch_ms,
                    reverse=True,
                )
            ]
            alerts = list(self._alerts)
            speeds = [state.speed for state in self._vehicles.values() if state.speed > 0]
            etas = [
                state.eta_seconds
                for state in self._vehicles.values()
                if state.eta_seconds is not None
            ]
            deviating_count = sum(1 for state in self._vehicles.values() if state.is_deviating)
            tracked_count = len(self._vehicles)

        return {
            "vehicles": vehicles,
            "alerts": alerts,
            "stats": {
                "tracked_vehicles": tracked_count,
                "active_connections": self.connection_manager.active_count,
                "deviating_vehicles": deviating_count,
                "average_speed_kmh": round(sum(speeds) / len(speeds), 2) if speeds else 0.0,
                "average_eta_s": round(sum(etas) / len(etas), 2) if etas else None,
                "broker_mode": self.broker.mode,
            },
        }

    async def stats(self) -> Dict[str, Any]:
        """Expose lightweight tracking stats for health checks."""
        snapshot = await self.snapshot()
        return snapshot["stats"]

    async def segment_user_counts(self) -> Dict[str, int]:
        """Return active user count per road segment key derived from vehicle routes.

        Each vehicle on an active route contributes +1 to every segment key
        that appears in its planned path.  The result is consumed by
        RoutingService to feed *real* demand into the GCN feature vector
        instead of an estimated vehicle_density.
        """
        counts: Dict[str, int] = {}
        async with self._lock:
            for state in self._vehicles.values():
                path = state.route_plan.planned_path
                if len(path) < 2:
                    continue
                for a, b in zip(path, path[1:]):
                    # Build a canonical, direction-independent key matching
                    # the segment_key stored on graph edges.
                    lat_a, lng_a = float(a[0]), float(a[1])
                    lat_b, lng_b = float(b[0]), float(b[1])
                    if (lat_a, lng_a) <= (lat_b, lng_b):
                        key = f"{lat_a:.5f},{lng_a:.5f}|{lat_b:.5f},{lng_b:.5f}"
                    else:
                        key = f"{lat_b:.5f},{lng_b:.5f}|{lat_a:.5f},{lng_a:.5f}"
                    counts[key] = counts.get(key, 0) + 1
        return counts

    async def _store_route_plan(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        vehicle_id = validate_vehicle_id(str(payload.get("id", "")).strip())
        route_id = self._optional_str(payload.get("route_id"))
        planned_path = self._parse_planned_path(payload.get("planned_path"))
        route_plan = RoutePlan(
            route_id=route_id,
            planned_path=planned_path,
            estimated_distance_m=float(payload.get("estimated_distance_m") or 0.0),
            estimated_duration_s=float(payload.get("estimated_duration_s") or 0.0),
            congestion_score=float(payload.get("congestion_score") or 0.0),
        )

        async with self._lock:
            self._route_plans[vehicle_id] = route_plan
            existing_state = self._vehicles.get(vehicle_id)
            if existing_state is not None:
                existing_state.route_plan = route_plan
                existing_state.route_id = route_id

        self.logger.info(
            "route plan updated vehicle=%s route_id=%s points=%s distance=%.1f",
            vehicle_id,
            route_id or "none",
            len(planned_path),
            route_plan.estimated_distance_m,
        )
        return {
            "type": "route_plan_received",
            "id": vehicle_id,
            "route_id": route_id,
            "planned_points": len(planned_path),
        }

    async def _handle_route_released(self, payload: Dict[str, Any]) -> None:
        """Reduce dynamic load on a route when a user exits or stops navigating.

        This is the counterpart to the load added in RoutingService.optimize_route().
        When a vehicle stops using a route, its contribution to edge congestion cost
        is reversed so subsequent users are not unfairly penalised for a now-empty route.
        """
        vehicle_id = self._optional_str(payload.get("id")) or "unknown"
        route_id = self._optional_str(payload.get("route_id"))
        planned_path_raw = payload.get("planned_path") or []
        planned_path = self._parse_planned_path(planned_path_raw)

        self.logger.info(
            "route released vehicle=%s route_id=%s path_points=%s",
            vehicle_id,
            route_id or "none",
            len(planned_path),
        )

        # Remove the vehicle's route plan so it is no longer counted in fleet stats
        async with self._lock:
            self._route_plans.pop(vehicle_id, None)
            existing_state = self._vehicles.get(vehicle_id)
            if existing_state is not None:
                existing_state.route_id = None

        # Reverse the load that was applied when this route was selected.
        # LoadBalancer.update_load adds `amount` to each edge; we subtract
        # the same amount (clamped to 0) so costs return to their baseline.
        if planned_path and hasattr(self, "load_balancer") and self.load_balancer is not None:
            try:
                graph = self.graph_service.graph  # type: ignore[attr-defined]
                self.load_balancer.release_load(graph, planned_path, amount=2.0)
                self.logger.info(
                    "dynamic cost released for route_id=%s vehicle=%s",
                    route_id or "none",
                    vehicle_id,
                )
            except Exception as exc:
                self.logger.warning("route cost release failed: %s", exc)

    async def _update_vehicle(
        self,
        payload: Dict[str, Any],
    ) -> Tuple[Optional[Dict[str, Any]], List[Dict[str, Any]]]:
        vehicle_id = validate_vehicle_id(str(payload.get("id", "")).strip())
        raw_lat = self._validate_lat_lng(payload.get("lat"), "lat")
        raw_lng = self._validate_lat_lng(payload.get("lng"), "lng")
        speed = max(0.0, float(payload.get("speed") or 0.0))
        heading = self._coerce_optional_float(payload.get("heading"))
        timestamp_ms = self._resolve_timestamp_ms(payload.get("timestamp"))
        timestamp_iso = datetime.fromtimestamp(timestamp_ms / 1000.0, tz=timezone.utc).isoformat()
        route_id = self._optional_str(payload.get("route_id"))

        raw_lat = normalize_coordinate(raw_lat)
        raw_lng = normalize_coordinate(raw_lng)
        now_monotonic = time.monotonic()

        async with self._lock:
            route_plan = self._route_plans.get(vehicle_id)
            previous_state = self._vehicles.get(vehicle_id)
            if previous_state is not None and self._should_drop_update(
                previous_state,
                raw_lat,
                raw_lng,
                speed,
                timestamp_ms,
                now_monotonic,
            ):
                return None, []

            kalman_filter = self._filters.setdefault(
                vehicle_id,
                LatLngKalmanFilter(
                    process_variance=self.kalman_process_variance,
                    measurement_variance=self.kalman_measurement_variance,
                ),
            )
            smoothed_lat, smoothed_lng = kalman_filter.update(raw_lat, raw_lng)
            smoothed_lat = normalize_coordinate(smoothed_lat)
            smoothed_lng = normalize_coordinate(smoothed_lng)

            history = (
                previous_state.history
                if previous_state is not None
                else deque(maxlen=self.history_size)
            )
            previous_point = history[-1] if history else None
            if heading is None and previous_point is not None:
                heading = normalize_coordinate(
                    self._bearing_degrees(
                        (previous_point.lat, previous_point.lng),
                        (smoothed_lat, smoothed_lng),
                    )
                )
            history.append(
                HistoryPoint(
                    lat=smoothed_lat,
                    lng=smoothed_lng,
                    raw_lat=raw_lat,
                    raw_lng=raw_lng,
                    speed=speed,
                    heading=heading,
                    timestamp_ms=timestamp_ms,
                )
            )

            route_plan = route_plan or RoutePlan(route_id=route_id)
            if route_id and route_plan.route_id is None:
                route_plan.route_id = route_id

            deviation_distance_m = self._distance_to_path_m(
                (smoothed_lat, smoothed_lng),
                route_plan.planned_path,
            )
            is_deviating = bool(route_plan.planned_path) and deviation_distance_m > self.deviation_threshold_m
            remaining_distance_m = self._remaining_distance_m(
                (smoothed_lat, smoothed_lng),
                route_plan.planned_path,
            )
            eta_seconds, eta_timestamp = self._estimate_eta(
                route_plan,
                remaining_distance_m,
                speed,
                timestamp_ms,
            )
            anomaly_score, anomaly_reasons = self._detect_anomalies(
                history,
                is_deviating=is_deviating,
            )

            vehicle_state = VehicleState(
                vehicle_id=vehicle_id,
                lat=smoothed_lat,
                lng=smoothed_lng,
                raw_lat=raw_lat,
                raw_lng=raw_lng,
                speed=round(speed, 2),
                heading=heading,
                timestamp=timestamp_iso,
                route_id=route_plan.route_id or route_id,
                deviation_distance_m=round(deviation_distance_m, 2),
                is_deviating=is_deviating,
                remaining_distance_m=round(remaining_distance_m, 2),
                eta_seconds=round(eta_seconds, 2) if eta_seconds is not None else None,
                eta_timestamp=eta_timestamp,
                anomaly_score=round(anomaly_score, 3),
                anomaly_reasons=anomaly_reasons,
                history=history,
                route_plan=route_plan,
                update_count=(previous_state.update_count + 1) if previous_state else 1,
                last_seen_epoch_ms=timestamp_ms,
                last_ingested_monotonic=now_monotonic,
            )
            self._vehicles[vehicle_id] = vehicle_state

        self.logger.info(
            "vehicle update id=%s lat=%.6f lng=%.6f speed=%.2f route=%s deviation=%.1f",
            vehicle_id,
            vehicle_state.lat,
            vehicle_state.lng,
            vehicle_state.speed,
            vehicle_state.route_id or "none",
            vehicle_state.deviation_distance_m,
        )

        vehicle_payload = vehicle_state.to_payload()
        emitted_events: List[Dict[str, Any]] = [
            {"type": "vehicle_update", "vehicle": vehicle_payload}
        ]

        if previous_state is None or previous_state.is_deviating != vehicle_state.is_deviating:
            if vehicle_state.is_deviating:
                alert = self._register_alert(
                    vehicle_id=vehicle_id,
                    alert_type="route_deviation",
                    message=(
                        f"Vehicle {vehicle_id} deviated by "
                        f"{vehicle_state.deviation_distance_m:.1f}m from route {vehicle_state.route_id or 'unplanned'}."
                    ),
                )
                emitted_events.append(alert)

        if vehicle_state.anomaly_score >= 0.6 and (
            previous_state is None or previous_state.anomaly_score < 0.6
        ):
            alert = self._register_alert(
                vehicle_id=vehicle_id,
                alert_type="tracking_anomaly",
                message=(
                    f"Vehicle {vehicle_id} anomaly score {vehicle_state.anomaly_score:.2f}: "
                    f"{', '.join(vehicle_state.anomaly_reasons)}"
                ),
            )
            emitted_events.append(alert)

        return vehicle_payload, emitted_events

    async def _emit_event(self, payload: Dict[str, Any]) -> None:
        """Emit an event through Redis or directly to local connections."""
        broker_payload = {**payload, "_origin": self._instance_id}
        if self.broker.enabled:
            try:
                published = await self.broker.publish(broker_payload)
                if published:
                    await self.connection_manager.broadcast(payload)
                    return
            except Exception as exc:
                self.logger.warning("broker publish failed; falling back to local broadcast: %s", exc)
        await self.connection_manager.broadcast(payload)

    async def _handle_broker_event(self, payload: Dict[str, Any]) -> None:
        """Apply a brokered event to local state and local websocket clients."""
        if payload.get("_origin") == self._instance_id:
            return

        payload = {key: value for key, value in payload.items() if key != "_origin"}
        payload_type = payload.get("type")
        if payload_type == "vehicle_update":
            vehicle = payload.get("vehicle") or {}
            await self._apply_remote_vehicle(vehicle)
        elif payload_type == "vehicle_removed":
            vehicle_id = self._optional_str(payload.get("id"))
            if vehicle_id:
                await self._remove_vehicle_state(vehicle_id)
        elif payload_type == "vehicle_alert":
            async with self._lock:
                current_alert = self._alerts[0] if self._alerts else None
                if current_alert != payload:
                    self._alerts.appendleft(payload)

        await self.connection_manager.broadcast(payload)

    async def _apply_remote_vehicle(self, vehicle_payload: Dict[str, Any]) -> None:
        vehicle_id = self._optional_str(vehicle_payload.get("id"))
        if not vehicle_id:
            return

        async with self._lock:
            existing_state = self._vehicles.get(vehicle_id)
            history = (
                existing_state.history
                if existing_state is not None
                else deque(maxlen=self.history_size)
            )
            history.append(
                HistoryPoint(
                    lat=float(vehicle_payload.get("lat", 0.0)),
                    lng=float(vehicle_payload.get("lng", 0.0)),
                    raw_lat=float(vehicle_payload.get("raw_lat", vehicle_payload.get("lat", 0.0))),
                    raw_lng=float(vehicle_payload.get("raw_lng", vehicle_payload.get("lng", 0.0))),
                    speed=float(vehicle_payload.get("speed", 0.0)),
                    heading=self._coerce_optional_float(vehicle_payload.get("heading")),
                    timestamp_ms=self._resolve_timestamp_ms(vehicle_payload.get("timestamp")),
                )
            )
            route_plan = self._route_plans.get(
                vehicle_id,
                RoutePlan(
                    route_id=self._optional_str(vehicle_payload.get("route_id")),
                    estimated_distance_m=float(vehicle_payload.get("estimated_distance_m") or 0.0),
                    estimated_duration_s=float(vehicle_payload.get("estimated_duration_s") or 0.0),
                    congestion_score=float(vehicle_payload.get("congestion_score") or 0.0),
                ),
            )
            state = VehicleState(
                vehicle_id=vehicle_id,
                lat=float(vehicle_payload.get("lat", 0.0)),
                lng=float(vehicle_payload.get("lng", 0.0)),
                raw_lat=float(vehicle_payload.get("raw_lat", vehicle_payload.get("lat", 0.0))),
                raw_lng=float(vehicle_payload.get("raw_lng", vehicle_payload.get("lng", 0.0))),
                speed=float(vehicle_payload.get("speed", 0.0)),
                heading=self._coerce_optional_float(vehicle_payload.get("heading")),
                timestamp=str(vehicle_payload.get("timestamp") or datetime.now(tz=timezone.utc).isoformat()),
                route_id=self._optional_str(vehicle_payload.get("route_id")),
                deviation_distance_m=float(vehicle_payload.get("deviation_distance_m") or 0.0),
                is_deviating=bool(vehicle_payload.get("is_deviating")),
                remaining_distance_m=float(vehicle_payload.get("remaining_distance_m") or 0.0),
                eta_seconds=self._coerce_optional_float(vehicle_payload.get("eta_seconds")),
                eta_timestamp=self._optional_str(vehicle_payload.get("eta_timestamp")),
                anomaly_score=float(vehicle_payload.get("anomaly_score") or 0.0),
                anomaly_reasons=list(vehicle_payload.get("anomaly_reasons") or []),
                history=history,
                route_plan=route_plan,
                update_count=int(vehicle_payload.get("update_count") or (existing_state.update_count + 1 if existing_state else 1)),
                last_seen_epoch_ms=self._resolve_timestamp_ms(vehicle_payload.get("timestamp")),
                last_ingested_monotonic=time.monotonic(),
            )
            self._vehicles[vehicle_id] = state

    async def _remove_vehicle_state(self, vehicle_id: str) -> None:
        async with self._lock:
            self._vehicles.pop(vehicle_id, None)
            self._filters.pop(vehicle_id, None)
            self._route_plans.pop(vehicle_id, None)

    async def _cleanup_loop(self) -> None:
        """Prune stale vehicle state to prevent leaks."""
        while True:
            try:
                await asyncio.sleep(15.0)
                removed_vehicle_ids = await self._prune_stale_vehicles()
                for vehicle_id in removed_vehicle_ids:
                    await self._emit_event({"type": "vehicle_removed", "id": vehicle_id})
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self.logger.warning("tracking cleanup failure: %s", exc)

    async def _prune_stale_vehicles(self) -> List[str]:
        expiry_ms = int(self.vehicle_ttl_s * 1000)
        now_ms = int(time.time() * 1000)
        removed: List[str] = []

        async with self._lock:
            for vehicle_id, state in list(self._vehicles.items()):
                if now_ms - state.last_seen_epoch_ms <= expiry_ms:
                    continue
                removed.append(vehicle_id)
                self._vehicles.pop(vehicle_id, None)
                self._filters.pop(vehicle_id, None)
                self._route_plans.pop(vehicle_id, None)

        for vehicle_id in removed:
            self.logger.info("pruned stale vehicle id=%s", vehicle_id)
        return removed

    def _should_drop_update(
        self,
        state: VehicleState,
        raw_lat: float,
        raw_lng: float,
        speed: float,
        timestamp_ms: int,
        now_monotonic: float,
    ) -> bool:
        elapsed = now_monotonic - state.last_ingested_monotonic
        distance_m = haversine_distance_m((state.raw_lat, state.raw_lng), (raw_lat, raw_lng))
        speed_delta = abs(state.speed - speed)
        if timestamp_ms <= state.last_seen_epoch_ms and distance_m < 2.0 and speed_delta < 1.0:
            return True
        if elapsed < self.min_update_interval_s and distance_m < 2.0 and speed_delta < 1.0:
            return True
        return False

    def _detect_anomalies(
        self,
        history: Deque[HistoryPoint],
        is_deviating: bool,
    ) -> Tuple[float, List[str]]:
        reasons: List[str] = []
        score = 0.0
        if len(history) < 2:
            return score, reasons

        current = history[-1]
        previous = history[-2]
        elapsed_s = max((current.timestamp_ms - previous.timestamp_ms) / 1000.0, 1e-3)
        jump_m = haversine_distance_m((previous.lat, previous.lng), (current.lat, current.lng))
        derived_speed_kmh = jump_m / elapsed_s * 3.6

        if jump_m > 150 and elapsed_s < 2.0:
            score += 0.45
            reasons.append("gps_jump")
        if current.speed > 140 or derived_speed_kmh > 140:
            score += 0.35
            reasons.append("speed_spike")
        if is_deviating:
            score += 0.25
            reasons.append("route_deviation")

        return min(1.0, score), reasons

    def _estimate_eta(
        self,
        route_plan: RoutePlan,
        remaining_distance_m: float,
        speed_kmh: float,
        timestamp_ms: int,
    ) -> Tuple[Optional[float], Optional[str]]:
        if remaining_distance_m <= 0:
            return 0.0, datetime.fromtimestamp(timestamp_ms / 1000.0, tz=timezone.utc).isoformat()

        eta_candidates: List[float] = []
        if route_plan.estimated_distance_m > 0 and route_plan.estimated_duration_s > 0:
            ml_eta = route_plan.estimated_duration_s * (
                remaining_distance_m / max(route_plan.estimated_distance_m, 1.0)
            )
            eta_candidates.append(ml_eta)

        if speed_kmh > 1.0:
            speed_eta = remaining_distance_m / max(speed_kmh * 1000 / 3600, 1.0)
            eta_candidates.append(speed_eta)

        if not eta_candidates:
            return None, None

        eta_seconds = sum(eta_candidates) / len(eta_candidates)
        eta_timestamp = (
            datetime.fromtimestamp(timestamp_ms / 1000.0, tz=timezone.utc)
            + timedelta(seconds=eta_seconds)
        ).isoformat()
        return eta_seconds, eta_timestamp

    def _distance_to_path_m(
        self,
        point: Coordinate,
        planned_path: Iterable[Coordinate],
    ) -> float:
        path = list(planned_path)
        if len(path) < 2:
            return 0.0

        return min(
            self._distance_to_segment_m(point, start, end)
            for start, end in zip(path, path[1:])
        )

    def _remaining_distance_m(
        self,
        point: Coordinate,
        planned_path: Iterable[Coordinate],
    ) -> float:
        path = list(planned_path)
        if len(path) < 2:
            return 0.0

        closest_index = 0
        closest_distance = float("inf")
        for index, path_point in enumerate(path):
            distance = haversine_distance_m(point, path_point)
            if distance < closest_distance:
                closest_distance = distance
                closest_index = index

        remaining = closest_distance
        for start, end in zip(path[closest_index:], path[closest_index + 1:]):
            remaining += haversine_distance_m(start, end)
        return remaining

    def _distance_to_segment_m(
        self,
        point: Coordinate,
        start: Coordinate,
        end: Coordinate,
    ) -> float:
        reference_lat = point[0]
        px, py = self._project_to_local_m(point, reference_lat)
        sx, sy = self._project_to_local_m(start, reference_lat)
        ex, ey = self._project_to_local_m(end, reference_lat)

        segment_dx = ex - sx
        segment_dy = ey - sy
        if segment_dx == 0.0 and segment_dy == 0.0:
            return math.hypot(px - sx, py - sy)

        projection = (
            ((px - sx) * segment_dx + (py - sy) * segment_dy)
            / (segment_dx ** 2 + segment_dy ** 2)
        )
        clamped = min(1.0, max(0.0, projection))
        closest_x = sx + clamped * segment_dx
        closest_y = sy + clamped * segment_dy
        return math.hypot(px - closest_x, py - closest_y)

    def _project_to_local_m(self, coord: Coordinate, reference_lat: float) -> Tuple[float, float]:
        lat, lng = coord
        x = math.radians(lng) * EARTH_RADIUS_M * math.cos(math.radians(reference_lat))
        y = math.radians(lat) * EARTH_RADIUS_M
        return x, y

    def _bearing_degrees(self, start: Coordinate, end: Coordinate) -> float:
        lat1 = math.radians(start[0])
        lat2 = math.radians(end[0])
        delta_lng = math.radians(end[1] - start[1])
        x = math.sin(delta_lng) * math.cos(lat2)
        y = math.cos(lat1) * math.sin(lat2) - math.sin(lat1) * math.cos(lat2) * math.cos(delta_lng)
        angle = math.degrees(math.atan2(x, y))
        return (angle + 360.0) % 360.0

    def _parse_planned_path(self, raw_path: Any) -> List[Coordinate]:
        if not isinstance(raw_path, list):
            return []

        planned_path: List[Coordinate] = []
        for item in raw_path:
            if not isinstance(item, dict):
                continue
            lat = item.get("lat")
            lng = item.get("lng")
            if lat is None or lng is None:
                continue
            planned_path.append(
                (
                    normalize_coordinate(float(lat)),
                    normalize_coordinate(float(lng)),
                )
            )
        return planned_path

    def _register_alert(
        self,
        vehicle_id: str,
        alert_type: str,
        message: str,
    ) -> Dict[str, Any]:
        alert = {
            "type": "vehicle_alert",
            "alert_type": alert_type,
            "vehicle_id": vehicle_id,
            "message": message,
            "timestamp": datetime.now(tz=timezone.utc).isoformat(),
        }
        self._alerts.appendleft(alert)
        self.logger.warning("%s", message)
        return alert

    def _resolve_timestamp_ms(self, raw_value: Any) -> int:
        if isinstance(raw_value, (int, float)):
            numeric = int(float(raw_value))
            return numeric if numeric > 10_000_000_000 else numeric * 1000

        if isinstance(raw_value, str) and raw_value.strip():
            try:
                parsed = datetime.fromisoformat(raw_value.replace("Z", "+00:00"))
                return int(parsed.timestamp() * 1000)
            except ValueError:
                pass

        return int(time.time() * 1000)

    def _validate_lat_lng(self, value: Any, field_name: str) -> float:
        if value is None:
            raise ValueError(f"{field_name} is required.")
        numeric = float(value)
        if field_name == "lat" and not (-90.0 <= numeric <= 90.0):
            raise ValueError("Latitude must be between -90 and 90.")
        if field_name == "lng" and not (-180.0 <= numeric <= 180.0):
            raise ValueError("Longitude must be between -180 and 180.")
        return numeric

    def _optional_str(self, value: Any) -> Optional[str]:
        if value is None:
            return None
        normalized = str(value).strip()
        return normalized or None

    def _coerce_optional_float(self, value: Any) -> Optional[float]:
        if value is None or value == "":
            return None
        return float(value)
