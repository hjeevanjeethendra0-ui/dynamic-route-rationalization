"""Graph construction and A* pathfinding service."""

from __future__ import annotations

import hashlib
import heapq
import math
from typing import Dict, List, Optional, Tuple

import networkx as nx
import numpy as np

from backend.utils import (
    canonical_segment_key,
    decode_polyline,
    haversine_distance_m,
    sample_points,
)


class GraphService:
    """Builds a graph from decoded route polylines and runs dynamic A* search."""

    def __init__(
        self,
        num_nodes: int = 50,
        seed: int = 42,
        cost_weights: Optional[Dict[str, float]] = None,
    ) -> None:
        self.seed = seed
        self.max_points_per_route = max(8, num_nodes)
        self.num_nodes = 0
        self.graph = nx.Graph()
        self.cost_weights = {
            "alpha": 0.25,
            "beta": 12.0,
            "gamma": 3.5,
            "delta": 2.5,
        }
        if cost_weights:
            self.cost_weights.update(cost_weights)

    def build_graph_from_routes(self, routes: List[Dict]) -> List[Dict]:
        """Construct a graph from decoded provider polylines."""
        self.graph = nx.Graph()
        node_lookup: Dict[Tuple[float, float], int] = {}
        mapped_routes: List[Dict] = []

        for route_index, route in enumerate(routes):
            raw_points = decode_polyline(route.get("overview_polyline", ""))
            if len(raw_points) < 2:
                continue

            sampled_points = sample_points(raw_points, self.max_points_per_route)
            mapped_path: List[int] = []

            for point in sampled_points:
                key = (round(point[0], 5), round(point[1], 5))
                if key not in node_lookup:
                    node_id = len(node_lookup)
                    node_lookup[key] = node_id
                    self.graph.add_node(
                        node_id,
                        lat=point[0],
                        lng=point[1],
                        x=point[1],
                        y=point[0],
                    )
                mapped_path.append(node_lookup[key])

            for u, v in zip(mapped_path, mapped_path[1:]):
                if u == v:
                    continue
                start = self._node_coords(u)
                end = self._node_coords(v)
                segment_key = canonical_segment_key(start, end)
                profile = self._segment_profile(segment_key, route_index)
                distance_m = haversine_distance_m(start, end)
                static_weight = distance_m / 1000.0

                if self.graph.has_edge(u, v):
                    edge = self.graph[u][v]
                    edge["route_ids"].add(route.get("route_id", "unknown"))
                    edge["base_congestion"] = min(
                        edge["base_congestion"],
                        profile["base_congestion"],
                    )
                    edge["historical_traffic"] = (
                        edge["historical_traffic"] + profile["historical_traffic"]
                    ) / 2
                    edge["live_speed_kmh"] = (
                        edge["live_speed_kmh"] + profile["live_speed_kmh"]
                    ) / 2
                    edge["static_weight"] = min(float(edge.get("static_weight", static_weight)), static_weight)
                    edge["weight"] = float(edge["static_weight"])
                    edge["traffic_factor"] = 0.0
                else:
                    self.graph.add_edge(
                        u,
                        v,
                        distance_m=distance_m,
                        static_weight=static_weight,
                        weight=static_weight,
                        traffic_factor=0.0,
                        capacity=profile["capacity"],
                        load=profile["load"],
                        base_congestion=profile["base_congestion"],
                        historical_traffic=profile["historical_traffic"],
                        live_speed_kmh=profile["live_speed_kmh"],
                        segment_key=segment_key,
                        route_ids={route.get("route_id", "unknown")},
                    )

            mapped_routes.append(
                {
                    **route,
                    "mapped_path": mapped_path,
                    "mapped_distance": self.path_distance(mapped_path),
                    "start_node": mapped_path[0],
                    "end_node": mapped_path[-1],
                }
            )

        self.num_nodes = self.graph.number_of_nodes()
        return mapped_routes

    def update_edge_weights(
        self,
        predicted_edge_traffic: Optional[Dict[Tuple[int, int], float]] = None,
    ) -> None:
        """Update graph edge weights from predicted traffic or reset to static distance."""
        predicted_edge_traffic = predicted_edge_traffic or {}

        for u, v, edge in self.graph.edges(data=True):
            traffic_factor = predicted_edge_traffic.get((u, v), predicted_edge_traffic.get((v, u), 0.0))
            traffic_factor = float(min(1.0, max(0.0, traffic_factor)))
            static_weight = float(edge.get("static_weight", float(edge.get("distance_m", 0.0)) / 1000.0))
            edge["traffic_factor"] = traffic_factor
            edge["weight"] = static_weight * (1.0 + traffic_factor)

    def heuristic(self, node: int, goal: int) -> float:
        """Estimate cost between two nodes using geographic distance in kilometers."""
        return haversine_distance_m(self._node_coords(node), self._node_coords(goal)) / 1000.0

    def dynamic_edge_cost(
        self,
        u: int,
        v: int,
        predicted_congestion: Optional[Dict[int, float]] = None,
        anomaly_penalties: Optional[Dict[Tuple[int, int], float]] = None,
    ) -> float:
        edge = self.graph[u][v]
        base_weight = float(edge.get("weight", edge.get("static_weight", float(edge.get("distance_m", 0.0)) / 1000.0)))
        capacity = max(float(edge.get("capacity", 1.0)), 1.0)
        load_ratio = min(1.0, float(edge.get("load", 0.0)) / capacity)

        anomaly_penalty = 0.0
        if anomaly_penalties:
            anomaly_penalty = anomaly_penalties.get(
                (u, v),
                anomaly_penalties.get((v, u), 0.0),
            )

        if load_ratio > 0.0:
            base_weight *= 1.0 + min(0.25, load_ratio * 0.15)
        if anomaly_penalty > 0.0:
            base_weight *= 1.0 + float(anomaly_penalty)

        return base_weight

    def a_star_search(
        self,
        start: int,
        goal: int,
        predicted_congestion: Optional[Dict[int, float]] = None,
        anomaly_penalties: Optional[Dict[Tuple[int, int], float]] = None,
        allowed_nodes: Optional[set[int]] = None,
    ) -> Tuple[List[int], float]:
        if start not in self.graph or goal not in self.graph:
            raise ValueError("Start or goal node not in graph.")

        open_heap: List[Tuple[float, int]] = [(0.0, start)]
        came_from: Dict[int, int] = {}
        g_score = {node: float("inf") for node in self.graph.nodes}
        f_score = {node: float("inf") for node in self.graph.nodes}
        g_score[start] = 0.0
        f_score[start] = self.heuristic(start, goal)
        open_set = {start}

        while open_heap:
            current_score, current = heapq.heappop(open_heap)
            if current_score > f_score[current]:
                continue
            if current == goal:
                return self._reconstruct_path(came_from, current), g_score[current]

            open_set.discard(current)

            for neighbor in self.graph.neighbors(current):
                if allowed_nodes is not None and neighbor not in allowed_nodes:
                    continue
                step_cost = self.dynamic_edge_cost(
                    current,
                    neighbor,
                    predicted_congestion,
                    anomaly_penalties,
                )
                tentative_g = g_score[current] + step_cost
                if tentative_g >= g_score[neighbor]:
                    continue

                came_from[neighbor] = current
                g_score[neighbor] = tentative_g
                f_score[neighbor] = tentative_g + self.heuristic(neighbor, goal)
                heapq.heappush(open_heap, (f_score[neighbor], neighbor))
                open_set.add(neighbor)

        raise RuntimeError("No path found by A*.")

    # ------------------------------------------------------------------
    # Change #3 – Multi-objective bi-criteria A* (Pareto-optimal routing)
    # ------------------------------------------------------------------

    def pareto_routes(
        self,
        start: int,
        goal: int,
        predicted_congestion: Optional[Dict[int, float]] = None,
        anomaly_penalties: Optional[Dict[Tuple[int, int], float]] = None,
        allowed_nodes: Optional[set[int]] = None,
        max_routes: int = 3,
    ) -> List[Dict]:
        """Return up to *max_routes* Pareto-optimal paths trading off time vs congestion.

        Uses a label-setting bi-criteria A* (BCSA*) where each label carries
        two cost components:
            g_time       – estimated travel time (seconds)
            g_congestion – accumulated congestion score (dimensionless)

        A label is *dominated* and discarded if another label has both
        g_time ≤ and g_congestion ≤ (with at least one strict inequality).

        Returns a list of dicts, each containing:
            path          – List[int]
            time_s        – estimated travel time in seconds
            congestion    – mean congestion score (0-1)
            tradeoff_msg  – human-readable tradeoff description
        """
        if start not in self.graph or goal not in self.graph:
            raise ValueError("Start or goal node not in graph.")

        INF = float("inf")
        # label: (f_combined, node, g_time, g_congestion, path)
        # f_combined = g_time + heuristic_time to break ties toward goal
        heap: List[Tuple[float, int, float, float, List[int]]] = [
            (0.0, start, 0.0, 0.0, [start])
        ]
        # best labels seen at each node keyed by (g_time_bucket, g_cong_bucket)
        # We approximate Pareto front per node to stay tractable.
        best_at: Dict[int, List[Tuple[float, float]]] = {n: [] for n in self.graph.nodes}
        pareto_paths: List[Dict] = []

        base_speed_mps = 28.0 * 1000.0 / 3600.0  # 28 km/h → m/s fallback

        while heap and len(pareto_paths) < max_routes * 4:
            f_comb, node, g_time, g_cong, path = heapq.heappop(heap)

            if node == goal:
                if len(path) > 1:
                    pareto_paths.append({
                        "path": path,
                        "g_time": g_time,
                        "g_congestion": g_cong,
                    })
                continue

            # Prune if this label is dominated by any existing label at this node
            dominated = False
            new_best = []
            for (bt, bc) in best_at[node]:
                if bt <= g_time and bc <= g_cong:
                    dominated = True
                    break
                if not (g_time <= bt and g_cong <= bc):
                    new_best.append((bt, bc))
            if dominated:
                continue
            new_best.append((g_time, g_cong))
            best_at[node] = new_best

            for neighbor in self.graph.neighbors(node):
                if allowed_nodes is not None and neighbor not in allowed_nodes:
                    continue
                if neighbor in path:
                    continue  # avoid trivial cycles
                edge = self.graph[node][neighbor]
                dist_m = float(edge.get("distance_m", 0.0))
                base_speed = float(edge.get("live_speed_kmh", 28.0)) * 1000.0 / 3600.0
                cong_node_avg = (
                    (predicted_congestion or {}).get(node, 0.3)
                    + (predicted_congestion or {}).get(neighbor, 0.3)
                ) / 2
                eff_speed = max(1.0, base_speed * (1.0 - cong_node_avg * 0.6))
                step_time = dist_m / eff_speed

                anomaly_pen = 0.0
                if anomaly_penalties:
                    anomaly_pen = anomaly_penalties.get(
                        (node, neighbor),
                        anomaly_penalties.get((neighbor, node), 0.0),
                    )
                step_cong = float(min(1.0, cong_node_avg + anomaly_pen * 0.5))

                new_time = g_time + step_time
                new_cong = g_cong + step_cong

                h_time = (
                    haversine_distance_m(self._node_coords(neighbor), self._node_coords(goal))
                    / base_speed_mps
                )
                new_f = new_time + h_time
                heapq.heappush(heap, (new_f, neighbor, new_time, new_cong, path + [neighbor]))

        if not pareto_paths:
            raise RuntimeError("No Pareto paths found.")

        # Extract non-dominated set from collected goal-reaching labels
        pareto_front: List[Dict] = []
        pareto_paths.sort(key=lambda r: r["g_time"])
        for candidate in pareto_paths:
            dominated_by_front = any(
                f["g_time"] <= candidate["g_time"] and f["g_congestion"] <= candidate["g_congestion"]
                and (f["g_time"] < candidate["g_time"] or f["g_congestion"] < candidate["g_congestion"])
                for f in pareto_front
            )
            if not dominated_by_front:
                pareto_front.append(candidate)
            if len(pareto_front) >= max_routes:
                break

        # Annotate with human-readable tradeoffs
        result = []
        if pareto_front:
            fastest_time = pareto_front[0]["g_time"]
            lowest_cong = min(r["g_congestion"] for r in pareto_front)
            for r in pareto_front:
                path = r["path"]
                n_edges = max(1, len(path) - 1)
                mean_cong = float(r["g_congestion"]) / n_edges
                time_overhead_pct = int(100 * (r["g_time"] - fastest_time) / max(fastest_time, 1))
                cong_reduction_pct = int(100 * (1.0 - r["g_congestion"] / max(lowest_cong, 1e-6))) if r["g_congestion"] > lowest_cong else 0
                if time_overhead_pct == 0 and cong_reduction_pct == 0:
                    tradeoff = "Fastest & least congested"
                elif time_overhead_pct == 0:
                    tradeoff = "Fastest route"
                elif cong_reduction_pct > 0:
                    tradeoff = f"{time_overhead_pct}% longer but {cong_reduction_pct}% less congested"
                else:
                    tradeoff = f"{time_overhead_pct}% longer, similar congestion"
                result.append({
                    "path": path,
                    "time_s": round(r["g_time"], 1),
                    "congestion": round(mean_cong, 3),
                    "tradeoff_msg": tradeoff,
                    "cost": r["g_time"],  # primary sort key = time
                })

        return result

    def adjacency_matrix(self) -> np.ndarray:
        """Return the current graph adjacency matrix."""
        if self.num_nodes == 0:
            return np.zeros((0, 0), dtype=np.float32)
        return nx.to_numpy_array(self.graph, dtype=np.float32)

    def get_live_node_states(self) -> Dict[int, Dict[str, float]]:
        """Aggregate live congestion features per node."""
        states: Dict[int, Dict[str, float]] = {}

        for node in self.graph.nodes:
            edge_data = [self.graph[node][neighbor] for neighbor in self.graph.neighbors(node)]
            if not edge_data:
                states[node] = {
                    "vehicle_density": 0.25,
                    "historical_traffic": 0.25,
                    "live_congestion": 0.25,
                }
                continue

            live_congestion = sum(float(edge["base_congestion"]) for edge in edge_data) / len(edge_data)
            historical_traffic = sum(float(edge["historical_traffic"]) for edge in edge_data) / len(edge_data)
            vehicle_density = min(1.0, 0.25 + live_congestion * 0.75)
            states[node] = {
                "vehicle_density": vehicle_density,
                "historical_traffic": historical_traffic,
                "live_congestion": min(1.0, max(0.0, live_congestion)),
            }

        return states

    def path_distance(self, path: List[int]) -> float:
        """Return total path distance in meters."""
        distance = 0.0
        for u, v in zip(path, path[1:]):
            if self.graph.has_edge(u, v):
                distance += float(self.graph[u][v].get("distance_m", 0.0))
        return distance

    def path_duration(self, path: List[int], predicted_congestion: Dict[int, float]) -> float:
        """Estimate path duration in seconds using ML-derived congestion predictions.

        Change #5 – True ML-derived ETA
        --------------------------------
        Previously: effective_speed = base_speed * (1.1 - congestion)
        Now:        time = distance / (base_speed * (1 - predicted_congestion))

        The LSTM's per-node congestion output is used directly to scale the
        free-flow speed of each edge, giving a genuine ML-derived ETA instead
        of a proportional estimate tied to provider duration.

        Clamping rules
        ~~~~~~~~~~~~~~
        - Congestion is clipped to [0, 0.95] to prevent division by zero /
          infinite travel time on fully-blocked edges.
        - Minimum effective speed is 2 m/s (~7 km/h, walking pace) to keep
          ETAs finite even on heavily congested segments.
        """
        duration_s = 0.0
        for u, v in zip(path, path[1:]):
            if not self.graph.has_edge(u, v):
                continue
            edge = self.graph[u][v]
            distance_m = float(edge.get("distance_m", 0.0))
            if distance_m <= 0.0:
                continue

            base_speed_kmh = float(edge.get("live_speed_kmh", 28.0))
            base_speed_mps = base_speed_kmh * 1000.0 / 3600.0

            # Average the LSTM-predicted congestion over the two endpoint nodes
            cong_u = float(predicted_congestion.get(u, 0.3))
            cong_v = float(predicted_congestion.get(v, 0.3))
            predicted_cong = min(0.95, max(0.0, (cong_u + cong_v) / 2.0))

            # ML-derived speed: time = distance / (base_speed × (1 - predicted_congestion))
            effective_speed_mps = max(2.0, base_speed_mps * (1.0 - predicted_cong))
            duration_s += distance_m / effective_speed_mps

        return duration_s

    def path_congestion_score(self, path: List[int], predicted_congestion: Dict[int, float]) -> float:
        """Average predicted congestion across a path."""
        if len(path) < 2:
            return 0.0
        scores = []
        for u, v in zip(path, path[1:]):
            scores.append((predicted_congestion.get(u, 0.3) + predicted_congestion.get(v, 0.3)) / 2)
        return min(1.0, max(0.0, sum(scores) / len(scores)))

    def _node_coords(self, node: int) -> Tuple[float, float]:
        data = self.graph.nodes[node]
        return float(data["lat"]), float(data["lng"])

    def _segment_profile(self, segment_key: str, route_index: int) -> Dict[str, float]:
        digest = hashlib.sha256(segment_key.encode("utf-8")).digest()
        normalized = digest[0] / 255.0
        route_bias = min(0.56, route_index * 0.28)
        base_congestion = min(0.92, 0.08 + normalized * 0.18 + route_bias)
        historical_traffic = min(1.0, 0.08 + digest[1] / 255.0 * 0.28 + route_bias * 0.7)
        capacity = 40.0 + digest[2] / 255.0 * 80.0
        load = capacity * (0.08 + digest[3] / 255.0 * 0.16)
        live_speed_kmh = max(16.0, 54.0 * (1.0 - base_congestion) + 12.0)
        return {
            "base_congestion": base_congestion,
            "historical_traffic": historical_traffic,
            "capacity": capacity,
            "load": load,
            "live_speed_kmh": live_speed_kmh,
        }

    def _reconstruct_path(self, came_from: Dict[int, int], current: int) -> List[int]:
        path = [current]
        while current in came_from:
            current = came_from[current]
            path.append(current)
        path.reverse()
        return path
