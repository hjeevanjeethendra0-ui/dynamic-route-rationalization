"""Google Maps Directions API integration service."""

from __future__ import annotations

import hashlib
import json
import os
import ssl
from pathlib import Path
from typing import Any, Dict, List, Sequence
from urllib.parse import urlencode
from urllib.request import urlopen

from backend.utils import (
    Coordinate,
    decode_polyline,
    encode_polyline,
    haversine_distance_m,
    interpolate_point,
    offset_midpoint,
    path_distance_m,
    resolve_location,
)
from backend.utils.logger import get_logger

try:
    import certifi
except ImportError:  # pragma: no cover - optional at runtime
    certifi = None


class GoogleMapsService:
    """Fetch route alternatives from Google Directions API."""

    DIRECTIONS_URL = "https://maps.googleapis.com/maps/api/directions/json"

    def __init__(self) -> None:
        self.api_key = os.getenv("GOOGLE_MAPS_API_KEY", "") or self._read_api_key_from_env_file()
        self.logger = get_logger(self.__class__.__name__)

    def get_directions(
        self,
        origin: str | None,
        destination: str | None,
        waypoints: Sequence[str] | None = None,
        origin_coords: Coordinate | None = None,
        destination_coords: Coordinate | None = None,
    ) -> List[Dict[str, Any]]:
        """Return structured route alternatives with decoded polylines."""
        waypoint_list = [waypoint for waypoint in (waypoints or []) if waypoint]
        origin_point = resolve_location(origin, origin_coords)
        destination_point = resolve_location(destination, destination_coords)
        waypoint_points = [resolve_location(waypoint) for waypoint in waypoint_list]

        routes: List[Dict[str, Any]] = []

        if self.api_key:
            params = {
                "origin": self._format_location(origin, origin_coords),
                "destination": self._format_location(destination, destination_coords),
                "mode": "driving",
                "alternatives": "true",
                "departure_time": "now",
                "traffic_model": "best_guess",
                "key": self.api_key,
            }
            if waypoint_list:
                params["waypoints"] = "|".join(waypoint_list)

            try:
                query = urlencode(params, safe="|,")
                context = self._ssl_context()
                with urlopen(f"{self.DIRECTIONS_URL}?{query}", timeout=10, context=context) as response:
                    payload = json.loads(response.read().decode("utf-8"))
                if payload.get("status") == "OK":
                    directions = payload.get("routes", [])
                    print("Google routes count:", len(directions))
                    routes = self._parse_routes(directions[:3])
            except Exception:
                routes = []

        routes = self._ensure_minimum_routes(
            routes=routes,
            origin=origin_point,
            destination=destination_point,
            waypoints=waypoint_points,
        )
        self.logger.info("route count=%s", len(routes))
        return routes[:3]

    def _format_location(
        self,
        label: str | None,
        coords: Coordinate | None,
    ) -> str:
        if coords is not None:
            return f"{coords[0]:.6f},{coords[1]:.6f}"
        return (label or "").strip()

    def _parse_routes(self, directions: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Extract duration, distance, and decoded polyline points."""
        routes: List[Dict[str, Any]] = []

        for idx, route in enumerate(directions):
            overview_polyline = route["overview_polyline"]["points"]
            print("RAW GOOGLE POLYLINE SAMPLE:", overview_polyline[:50])
            decoded = decode_polyline(overview_polyline)
            print("Decoded first 5 points:", decoded[:5])

            if len(decoded) < 2:
                continue

            legs = route.get("legs", [])
            distance_m = sum(float(leg.get("distance", {}).get("value", 0.0)) for leg in legs)
            duration_in_traffic_s = sum(
                float(
                    leg.get("duration_in_traffic", {}).get(
                        "value",
                        leg.get("duration", {}).get("value", 0.0),
                    )
                )
                for leg in legs
            )
            steps = self._normalize_steps(legs)

            routes.append(
                {
                    "route_id": f"google_{idx}",
                    "source": "google",
                    "distance_m": distance_m or path_distance_m(decoded),
                    "duration_in_traffic_s": duration_in_traffic_s,
                    "overview_polyline": overview_polyline,
                    "route_rank": idx,
                    "steps": steps,
                }
            )

        return routes

    def _read_api_key_from_env_file(self) -> str:
        env_path = Path(__file__).resolve().parents[2] / ".env"
        if not env_path.exists():
            return ""

        for line in env_path.read_text().splitlines():
            if line.startswith("GOOGLE_MAPS_API_KEY="):
                return line.split("=", 1)[1].strip()
        return ""

    def _ssl_context(self) -> ssl.SSLContext | None:
        if certifi is None:
            return None
        return ssl.create_default_context(cafile=certifi.where())

    def _ensure_minimum_routes(
        self,
        routes: List[Dict[str, Any]],
        origin: Coordinate,
        destination: Coordinate,
        waypoints: Sequence[Coordinate],
    ) -> List[Dict[str, Any]]:
        if routes:
            return routes[:3]

        synthetic = self._synthetic_routes(origin, destination, waypoints)
        return synthetic

    def _synthetic_routes(
        self,
        origin: Coordinate,
        destination: Coordinate,
        waypoints: Sequence[Coordinate],
    ) -> List[Dict[str, Any]]:
        """Return fallback route alternatives with valid polylines."""
        anchors = [origin, *waypoints, destination]
        routes: List[Dict[str, Any]] = []

        for idx, amplitude in enumerate((0.0008, 0.0045, -0.0045)):
            points = [anchors[0]]
            for segment_index, (start, end) in enumerate(zip(anchors, anchors[1:])):
                segment_scale = 1.0 + segment_index * 0.15
                control = offset_midpoint(start, end, amplitude * segment_scale)
                points.extend(self._curve_points(start, control, end, steps=120)[1:])

            deduped_points = self._dedupe_points(points)
            distance_m = path_distance_m(deduped_points)
            avg_speed_kmh = (34.0, 27.0, 20.0)[idx]
            duration_s = distance_m / max(avg_speed_kmh * 1000 / 3600, 1.0)

            routes.append(
                {
                    "route_id": f"fallback_{idx}",
                    "source": "fallback",
                    "distance_m": distance_m,
                    "duration_in_traffic_s": duration_s,
                    "overview_polyline": encode_polyline(deduped_points),
                    "decoded_points": deduped_points,
                    "route_rank": idx,
                    "steps": self._synthetic_steps(anchors),
                }
            )

        return routes

    def _dedupe_points(self, points: Sequence[Coordinate]) -> List[Coordinate]:
        deduped: List[Coordinate] = []
        for point in points:
            if not deduped or haversine_distance_m(deduped[-1], point) > 5:
                deduped.append(point)
        return deduped

    def _curve_points(
        self,
        start: Coordinate,
        control: Coordinate,
        end: Coordinate,
        steps: int,
    ) -> List[Coordinate]:
        points: List[Coordinate] = []
        for step in range(steps + 1):
            t = step / steps
            a = interpolate_point(start, control, t)
            b = interpolate_point(control, end, t)
            points.append(interpolate_point(a, b, t))
        return points

    def _normalize_steps(self, legs: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
        steps: List[Dict[str, Any]] = []
        for leg in legs:
            for step in leg.get("steps", []):
                end_location = step.get("end_location", {})
                distance = step.get("distance", {})
                steps.append(
                    {
                        "html_instructions": step.get("html_instructions", "Continue"),
                        "distance": {
                            "text": str(distance.get("text", "")),
                            "value": float(distance.get("value", 0.0)),
                        },
                        "end_location": {
                            "lat": float(end_location.get("lat", 0.0)),
                            "lng": float(end_location.get("lng", 0.0)),
                        },
                    }
                )
        return steps

    def _synthetic_steps(self, anchors: Sequence[Coordinate]) -> List[Dict[str, Any]]:
        steps: List[Dict[str, Any]] = []
        for index, end in enumerate(anchors[1:], start=1):
            start = anchors[index - 1]
            is_destination = index == len(anchors) - 1
            label = "destination" if is_destination else f"stop {index}"
            steps.append(
                {
                    "html_instructions": (
                        "Arrive at your destination"
                        if is_destination
                        else f"Continue toward {label}"
                    ),
                    "distance": {
                        "text": f"{round(haversine_distance_m(start, end))} m",
                        "value": float(haversine_distance_m(start, end)),
                    },
                    "end_location": {
                        "lat": float(end[0]),
                        "lng": float(end[1]),
                    },
                }
            )
        return steps

    def _route_fingerprint(self, points: Sequence[Coordinate]) -> str:
        rounded = "|".join(f"{lat:.4f},{lng:.4f}" for lat, lng in points)
        return hashlib.sha256(rounded.encode("utf-8")).hexdigest()
