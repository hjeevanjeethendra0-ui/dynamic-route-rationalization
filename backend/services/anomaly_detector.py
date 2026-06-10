"""Anomaly detection service for congestion deviations.

Change #6 – Incident detection via spatial anomaly clustering
-------------------------------------------------------------
``AnomalyDetector`` now includes ``cluster_incidents()`` which groups
spatially adjacent anomalous edges into named incidents.

Algorithm
~~~~~~~~~
1. Score every edge in the path using the existing per-edge penalty logic.
2. Collect all edges whose penalty exceeds *cluster_threshold*.
3. Merge edges whose midpoints are within *cluster_radius_m* of each other
   (single-linkage / union-find approach – O(E²) but E is tiny in practice).
4. Each cluster becomes an ``Incident`` dataclass with a centroid, severity
   label, and a list of affected edge tuples.
5. Incidents are returned to the caller (TrackingService / RoutingService)
   for surfacing to the UI.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple


@dataclass
class Incident:
    """A detected traffic incident derived from clustered anomalous edges."""

    incident_id: str
    severity: str                      # "minor" | "moderate" | "severe"
    centroid_lat: float
    centroid_lng: float
    affected_edges: List[Tuple[int, int]]
    max_penalty: float
    description: str

    def to_dict(self) -> dict:
        return {
            "incident_id": self.incident_id,
            "severity": self.severity,
            "lat": self.centroid_lat,
            "lng": self.centroid_lng,
            "affected_edges": self.affected_edges,
            "max_penalty": round(self.max_penalty, 3),
            "description": self.description,
        }


class AnomalyDetector:
    """Detect anomalies and generate penalties for route edges.

    Parameters
    ----------
    threshold:
        Minimum |predicted - live| congestion delta to flag an anomaly.
    penalty_value:
        Base penalty added on top of the delta when an anomaly is detected.
    cluster_threshold:
        Minimum penalty value for an edge to be included in incident clustering.
        Defaults to *penalty_value* (i.e. every penalised edge is a candidate).
    cluster_radius_m:
        Spatial radius in metres within which two anomalous edge midpoints are
        considered part of the same incident.
    """

    def __init__(
        self,
        threshold: float = 0.18,
        penalty_value: float = 0.35,
        cluster_threshold: Optional[float] = None,
        cluster_radius_m: float = 500.0,
    ) -> None:
        self.threshold = threshold
        self.penalty_value = penalty_value
        self.cluster_threshold = cluster_threshold if cluster_threshold is not None else penalty_value
        self.cluster_radius_m = cluster_radius_m

    # ------------------------------------------------------------------
    # Existing public API (unchanged)
    # ------------------------------------------------------------------

    def detect_penalty(self, predicted_congestion: float, live_congestion: float) -> float:
        """Return penalty if prediction error exceeds threshold."""
        delta = abs(predicted_congestion - live_congestion)
        if delta <= self.threshold:
            return 0.0
        return min(1.0, self.penalty_value + delta)

    def penalties_for_path(
        self,
        path: List[int],
        predicted_congestion: Dict[int, float],
        live_congestion: Dict[int, float],
    ) -> Dict[Tuple[int, int], float]:
        """Compute anomaly penalty for each edge in a path."""
        penalties: Dict[Tuple[int, int], float] = {}
        for u, v in zip(path, path[1:]):
            predicted = (
                predicted_congestion.get(u, 0.3) + predicted_congestion.get(v, 0.3)
            ) / 2
            live = (live_congestion.get(u, predicted) + live_congestion.get(v, predicted)) / 2
            penalties[(u, v)] = self.detect_penalty(predicted, live)
        return penalties

    # ------------------------------------------------------------------
    # Change #6 – Incident clustering
    # ------------------------------------------------------------------

    def cluster_incidents(
        self,
        penalties: Dict[Tuple[int, int], float],
        node_coords: Dict[int, Tuple[float, float]],  # node_id → (lat, lng)
    ) -> List[Incident]:
        """Group spatially adjacent anomalous edges into labelled incidents.

        Parameters
        ----------
        penalties:
            Edge penalty dict as returned by ``penalties_for_path``.
        node_coords:
            Mapping from node id to (lat, lng) used to compute edge midpoints
            and cluster centroids.

        Returns
        -------
        List of ``Incident`` objects sorted by severity (severe first).
        """
        # 1. Collect candidate edges above cluster_threshold
        candidates: List[Tuple[int, int]] = [
            edge for edge, pen in penalties.items()
            if pen >= self.cluster_threshold
        ]
        if not candidates:
            return []

        # 2. Compute midpoints for each candidate edge
        def midpoint(u: int, v: int) -> Tuple[float, float]:
            lat_u, lng_u = node_coords.get(u, (0.0, 0.0))
            lat_v, lng_v = node_coords.get(v, (0.0, 0.0))
            return (lat_u + lat_v) / 2.0, (lng_u + lng_v) / 2.0

        mid: Dict[Tuple[int, int], Tuple[float, float]] = {
            e: midpoint(*e) for e in candidates
        }

        # 3. Union-Find clustering by distance
        parent: Dict[int, int] = {i: i for i in range(len(candidates))}

        def find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(a: int, b: int) -> None:
            parent[find(a)] = find(b)

        for i in range(len(candidates)):
            for j in range(i + 1, len(candidates)):
                dist = _haversine_m(mid[candidates[i]], mid[candidates[j]])
                if dist <= self.cluster_radius_m:
                    union(i, j)

        # 4. Group edges by cluster root
        clusters: Dict[int, List[int]] = {}
        for i in range(len(candidates)):
            root = find(i)
            clusters.setdefault(root, []).append(i)

        # 5. Build Incident objects
        incidents: List[Incident] = []
        for cluster_idx, (root, members) in enumerate(clusters.items()):
            cluster_edges = [candidates[m] for m in members]
            cluster_penalties = [penalties[e] for e in cluster_edges]
            max_pen = max(cluster_penalties)
            mean_pen = sum(cluster_penalties) / len(cluster_penalties)

            # Centroid = mean of edge midpoints
            lats = [mid[e][0] for e in cluster_edges]
            lngs = [mid[e][1] for e in cluster_edges]
            centroid_lat = sum(lats) / len(lats)
            centroid_lng = sum(lngs) / len(lngs)

            severity = _severity_label(max_pen)
            description = _incident_description(severity, len(cluster_edges), mean_pen)

            incidents.append(
                Incident(
                    incident_id=f"INC-{cluster_idx + 1:03d}",
                    severity=severity,
                    centroid_lat=round(centroid_lat, 6),
                    centroid_lng=round(centroid_lng, 6),
                    affected_edges=cluster_edges,
                    max_penalty=max_pen,
                    description=description,
                )
            )

        # Sort: severe → moderate → minor, then by penalty descending
        _severity_order = {"severe": 0, "moderate": 1, "minor": 2}
        incidents.sort(key=lambda inc: (_severity_order.get(inc.severity, 3), -inc.max_penalty))
        return incidents


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------

def _haversine_m(a: Tuple[float, float], b: Tuple[float, float]) -> float:
    """Return distance in metres between two (lat, lng) points."""
    R = 6_371_000.0
    lat1, lng1 = math.radians(a[0]), math.radians(a[1])
    lat2, lng2 = math.radians(b[0]), math.radians(b[1])
    dlat = lat2 - lat1
    dlng = lng2 - lng1
    h = math.sin(dlat / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlng / 2) ** 2
    return R * 2 * math.asin(min(1.0, math.sqrt(h)))


def _severity_label(penalty: float) -> str:
    if penalty >= 0.7:
        return "severe"
    if penalty >= 0.45:
        return "moderate"
    return "minor"


def _incident_description(severity: str, edge_count: int, mean_penalty: float) -> str:
    labels = {
        "severe": "Major incident",
        "moderate": "Traffic incident",
        "minor": "Minor disruption",
    }
    label = labels.get(severity, "Incident")
    span = f"{edge_count} segment{'s' if edge_count > 1 else ''}"
    return f"{label} detected across {span} (avg anomaly score {mean_penalty:.2f})"
