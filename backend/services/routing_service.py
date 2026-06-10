"""End-to-end route optimization orchestration service."""

from __future__ import annotations

import asyncio
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Deque, Dict, List, Optional, Sequence, Tuple

import numpy as np

from backend.services.anomaly_detector import AnomalyDetector
from backend.services.google_maps_service import GoogleMapsService
from backend.services.graph_service import GraphService
from backend.services.load_balancer import LoadBalancer
from backend.utils import Coordinate
from backend.utils.logger import get_logger
from ml.inference.predictor import Predictor


class RoutingService:
    """Coordinates route fetching, prediction, anomaly scoring, and A* optimization."""

    def __init__(
        self,
        graph_service: GraphService,
        google_maps_service: GoogleMapsService,
        anomaly_detector: AnomalyDetector,
        load_balancer: LoadBalancer,
        predictor: Optional[Predictor] = None,
        time_steps: int = 12,
        tracking_service=None,  # TrackingService injected after construction to avoid circular import
    ) -> None:
        self.graph_service = graph_service
        self.google_maps_service = google_maps_service
        self.anomaly_detector = anomaly_detector
        self.load_balancer = load_balancer
        self.predictor = predictor
        self.time_steps = time_steps
        self.tracking_service = tracking_service  # used for real-time user density (feature #1)
        self.state_history: Deque[Tuple[datetime, Dict[str, Dict[str, float]]]] = deque(
            maxlen=max(time_steps * 4, time_steps)
        )
        self.history_lock = asyncio.Lock()
        self.logger = get_logger(self.__class__.__name__)

    async def optimize_route(
        self,
        origin: str | None,
        destination: str | None,
        waypoints: Optional[Sequence[str]] = None,
        origin_coords: Coordinate | None = None,
        destination_coords: Coordinate | None = None,
        live_speeds: Optional[Dict[int, float]] = None,
    ) -> Dict:
        """Optimize route using provider alternatives, graph construction, ML, and A*."""
        routes = self.google_maps_service.get_directions(
            origin=origin,
            destination=destination,
            waypoints=waypoints,
            origin_coords=origin_coords,
            destination_coords=destination_coords,
        )
        mapped_routes = self.graph_service.build_graph_from_routes(routes)
        if not mapped_routes:
            raise RuntimeError("No routes available for optimization.")

        self.load_balancer.apply_saved_loads(self.graph_service.graph)
        # Change #4 – prefer async variant when a running loop is available
        # so Redis fetches don't block; fall back to sync if needed.
        try:
            await self.load_balancer.async_apply_saved_loads(self.graph_service.graph)
        except Exception:
            self.load_balancer.apply_saved_loads(self.graph_service.graph)

        live_states = self.graph_service.get_live_node_states()
        live_congestion = {
            node: state["live_congestion"]
            for node, state in live_states.items()
        }
        if live_speeds:
            for raw_key, raw_value in live_speeds.items():
                node_id = int(raw_key)
                if node_id in live_congestion:
                    live_congestion[node_id] = self._normalize_live_override(float(raw_value))
                    live_states[node_id]["live_congestion"] = live_congestion[node_id]
                    live_states[node_id]["vehicle_density"] = min(1.0, 0.2 + live_congestion[node_id] * 0.8)

        await self._record_live_state(live_states)
        predicted_congestion, predicted_edge_traffic = await self._predict_traffic_async(live_states)
        self.graph_service.update_edge_weights(predicted_edge_traffic)
        candidate_routes: List[Dict] = []

        for route in mapped_routes:
            mapped_path = route.get("mapped_path", [])
            if len(mapped_path) < 2:
                continue

            anomalies = self.anomaly_detector.penalties_for_path(
                mapped_path,
                predicted_congestion,
                live_congestion,
            )

            # ------------------------------------------------------------------
            # Change #6 – Cluster adjacent anomalous edges into named incidents
            # ------------------------------------------------------------------
            node_coords = {
                node: (
                    float(self.graph_service.graph.nodes[node]["lat"]),
                    float(self.graph_service.graph.nodes[node]["lng"]),
                )
                for node in self.graph_service.graph.nodes
            }
            incidents = self.anomaly_detector.cluster_incidents(anomalies, node_coords)
            incident_dicts = [inc.to_dict() for inc in incidents]

            # ------------------------------------------------------------------
            # Change #3 – Pareto-optimal routes (bi-criteria A*)
            # ------------------------------------------------------------------
            try:
                pareto = self.graph_service.pareto_routes(
                    start=route["start_node"],
                    goal=route["end_node"],
                    predicted_congestion=predicted_congestion,
                    anomaly_penalties=anomalies,
                    allowed_nodes=set(mapped_path),
                    max_routes=3,
                )
            except Exception:
                pareto = []

            try:
                optimized_path, total_cost = self.graph_service.a_star_search(
                    start=route["start_node"],
                    goal=route["end_node"],
                    anomaly_penalties=anomalies,
                    allowed_nodes=set(mapped_path),
                )
            except Exception:
                optimized_path = mapped_path
                total_cost = self._path_cost(optimized_path, anomalies)

            estimated_distance_m = self.graph_service.path_distance(optimized_path)
            estimated_duration_s = self.graph_service.path_duration(
                optimized_path,
                predicted_congestion,
            )
            congestion_score = self.graph_service.path_congestion_score(
                optimized_path,
                predicted_congestion,
            )

            candidate_routes.append(
                {
                    "route_id": route.get("route_id", "unknown"),
                    "source": route.get("source", "unknown"),
                    "provider_distance_m": float(route.get("distance_m", estimated_distance_m)),
                    "provider_duration_in_traffic_s": float(
                        route.get("duration_in_traffic_s", estimated_duration_s)
                    ),
                    "estimated_distance_m": float(estimated_distance_m),
                    "estimated_duration_s": float(estimated_duration_s),
                    "congestion_score": float(congestion_score),
                    "congestion_label": self._congestion_label(congestion_score),
                    "overview_polyline": route.get("overview_polyline", ""),
                    "mapped_path": mapped_path,
                    "optimized_path": optimized_path,
                    "cost": float(total_cost),
                    "steps": route.get("steps", []),
                    "incidents": incident_dicts,           # Change #6
                    "pareto_routes": pareto,               # Change #3
                }
            )

        if not candidate_routes:
            raise RuntimeError("No viable alternatives after optimization.")

        candidate_routes.sort(key=lambda item: item["cost"])
        selected = candidate_routes[0]
        alternatives = candidate_routes[1:3]

        self.load_balancer.update_load(self.graph_service.graph, selected["optimized_path"], amount=2.0)
        self.load_balancer.decay_load(self.graph_service.graph)

        congestion_summary = ", ".join(
            f"{route['route_id']}={route['congestion_label']}"
            for route in [selected, *alternatives]
        )
        self.logger.info(
            "selected route=%s cost=%.3f",
            selected["route_id"],
            selected["cost"],
        )
        self.logger.info("congestion summary=%s", congestion_summary)

        return {
            "selected_route": selected,
            "alternative_routes": alternatives,
        }

    async def _predict_traffic_async(
        self,
        live_states: Dict[int, Dict[str, float]],
    ) -> Tuple[Dict[int, float], Dict[Tuple[int, int], float]]:
        """Predict graph traffic off the event loop and fall back to static weights on failure."""
        fallback = {
            int(node): float(state["live_congestion"])
            for node, state in live_states.items()
        }
        if self.predictor is None:
            return fallback, {}

        try:
            time_features = self._build_time_features()
            graph_snapshot = self.graph_service.graph.copy()
            recent_sequence = await self._build_recent_sequence(live_states)
            predicted_nodes, predicted_edges = await asyncio.to_thread(
                self.predictor.predict_graph_traffic,
                graph_snapshot,
                time_features,
                live_states,
                self.time_steps,
                recent_sequence,
            )
            predicted_congestion = {
                node: float(
                    min(
                        1.0,
                        max(0.0, fallback[node] * 0.9 + predicted_nodes.get(node, fallback[node]) * 0.1),
                    )
                )
                for node in fallback
            }
            smoothed_edge_predictions = {
                edge: float(
                    min(
                        1.0,
                        max(
                            0.0,
                            predicted_edges.get(
                                edge,
                                (
                                    predicted_congestion.get(edge[0], fallback.get(edge[0], 0.0))
                                    + predicted_congestion.get(edge[1], fallback.get(edge[1], 0.0))
                                )
                                / 2,
                            )
                            * 0.9
                            + (
                                predicted_congestion.get(edge[0], fallback.get(edge[0], 0.0))
                                + predicted_congestion.get(edge[1], fallback.get(edge[1], 0.0))
                            )
                            / 2
                            * 0.1,
                        ),
                    )
                )
                for edge in predicted_edges
            }
            return predicted_congestion, smoothed_edge_predictions
        except Exception as exc:
            self.logger.warning("Traffic prediction failed; using static edge weights: %s", exc)
            return fallback, {}

    async def _record_live_state(self, live_states: Dict[int, Dict[str, float]]) -> None:
        """Persist a temporal buffer of node states for the LSTM input."""
        snapshot = {
            self._node_signature(int(node)): {
                "vehicle_density": float(state.get("vehicle_density", 0.25)),
                "historical_traffic": float(state.get("historical_traffic", 0.25)),
                "live_congestion": float(state.get("live_congestion", 0.25)),
            }
            for node, state in live_states.items()
        }
        async with self.history_lock:
            self.state_history.append((datetime.utcnow(), snapshot))

    async def _build_recent_sequence(
        self,
        live_states: Dict[int, Dict[str, float]],
    ) -> np.ndarray:
        """Build a temporal sequence for the predictor from persisted node history.

        Feature layout per (step, node):
            [0] vehicle_density  – real user count from WebSocket when available,
                                   else estimated from edge loads (original behaviour)
            [1] historical_traffic
            [2] sin(hour)
            [3] cos(hour) * (0.6 + live_congestion)
        """
        async with self.history_lock:
            history = list(self.state_history)

        if not history:
            history = [(datetime.utcnow(), live_states)]

        if len(history) < self.time_steps:
            pad_item = history[0]
            history = [pad_item] * (self.time_steps - len(history)) + history
        else:
            history = history[-self.time_steps :]

        # ------------------------------------------------------------------
        # Feature #1 – Real-time user density per graph node
        # Fetch live segment→user counts from the WebSocket tracking layer and
        # map them onto graph nodes so the GCN sees actual demand rather than
        # an estimate derived from edge loads.
        # ------------------------------------------------------------------
        segment_user_counts: Dict[str, int] = {}
        if self.tracking_service is not None:
            try:
                segment_user_counts = await self.tracking_service.segment_user_counts()
            except Exception as exc:
                self.logger.debug("Could not fetch segment user counts: %s", exc)

        # Build a per-node user density (0-1 normalised) from the segment counts.
        # A node's raw demand = sum of users on all adjacent segments.
        node_user_density: Dict[int, float] = {}
        if segment_user_counts:
            max_users = max(segment_user_counts.values(), default=1)
            for node in self.graph_service.graph.nodes:
                lat = float(self.graph_service.graph.nodes[node]["lat"])
                lng = float(self.graph_service.graph.nodes[node]["lng"])
                adjacent_users = 0
                for neighbor in self.graph_service.graph.neighbors(node):
                    n_lat = float(self.graph_service.graph.nodes[neighbor]["lat"])
                    n_lng = float(self.graph_service.graph.nodes[neighbor]["lng"])
                    if (lat, lng) <= (n_lat, n_lng):
                        key = f"{lat:.5f},{lng:.5f}|{n_lat:.5f},{n_lng:.5f}"
                    else:
                        key = f"{n_lat:.5f},{n_lng:.5f}|{lat:.5f},{lng:.5f}"
                    adjacent_users += segment_user_counts.get(key, 0)
                node_user_density[node] = min(1.0, adjacent_users / max(max_users, 1))

        num_nodes = self.graph_service.num_nodes
        sequence = np.zeros((self.time_steps, num_nodes, 4), dtype=np.float32)

        for step, (timestamp, snapshot) in enumerate(history):
            hour = timestamp.hour
            sin_h = np.sin(2 * np.pi * hour / 24)
            cos_h = np.cos(2 * np.pi * hour / 24)

            for node in range(num_nodes):
                state = snapshot.get(self._node_signature(node), live_states.get(node, {}))
                historical = float(state.get("historical_traffic", 0.25))
                live_congestion = float(state.get("live_congestion", 0.25))

                # Use real user density for the most recent step; fall back to
                # edge-load estimate for older history steps where it is unavailable.
                if node_user_density and step == self.time_steps - 1:
                    density = node_user_density.get(node, float(state.get("vehicle_density", 0.25)))
                else:
                    density = float(state.get("vehicle_density", 0.25))

                sequence[step, node, 0] = np.clip(density, 0.0, 1.0)
                sequence[step, node, 1] = np.clip(historical, 0.0, 1.0)
                sequence[step, node, 2] = sin_h
                sequence[step, node, 3] = cos_h * (0.6 + live_congestion)

        return sequence

    def _node_signature(self, node: int) -> str:
        """Build a stable node identity from geographic coordinates."""
        data = self.graph_service.graph.nodes[node]
        return f"{float(data['lat']):.5f},{float(data['lng']):.5f}"

    def _build_time_features(self) -> Dict[str, float | str]:
        """Build current temporal features used to contextualize graph traffic prediction."""
        now = datetime.utcnow().replace(second=0, microsecond=0)
        hour = now.hour
        return {
            "timestamp": now.isoformat(),
            "hour": float(hour),
            "day_of_week": float(now.weekday()),
            "sin_hour": float(np.sin(2 * np.pi * hour / 24)),
            "cos_hour": float(np.cos(2 * np.pi * hour / 24)),
        }

    def _path_cost(
        self,
        path: List[int],
        anomalies: Dict,
    ) -> float:
        total = 0.0
        for u, v in zip(path, path[1:]):
            total += self.graph_service.dynamic_edge_cost(
                u,
                v,
                anomaly_penalties=anomalies,
            )
        return total

    def _normalize_live_override(self, value: float) -> float:
        if value <= 1.0:
            return min(1.0, max(0.0, value))
        return min(1.0, max(0.0, 1.0 - min(value, 60.0) / 60.0))

    def _congestion_label(self, score: float) -> str:
        if score <= 0.3:
            return "Low Traffic 🟢"
        if score <= 0.6:
            return "Moderate Traffic 🟡"
        return "Heavy Traffic 🔴"


def build_default_predictor(project_root: Path) -> Optional[Predictor]:
    """Build predictor from trained artifacts if available."""
    model_path = project_root / "data" / "models" / "gcn_lstm_model.pth"
    if not model_path.exists():
        return None
    return Predictor(model_path=model_path)
