"""Shared utilities for routing geometry, fallback locations, and polylines."""

from __future__ import annotations

import hashlib
import math
import re
from typing import Iterable, List, Sequence, Tuple

Coordinate = Tuple[float, float]

_COORDINATE_PATTERN = re.compile(
    r"^\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*$"
)

KNOWN_LOCATIONS: dict[str, Coordinate] = {
    "mg road": (12.9757, 77.6068),
    "whitefield": (12.9698, 77.7500),
    "indiranagar": (12.9784, 77.6408),
    "electronic city": (12.8456, 77.6603),
    "hebbal": (13.0355, 77.5970),
    "marathahalli": (12.9591, 77.6974),
    "yelahanka": (13.1007, 77.5963),
    "majestic": (12.9785, 77.5728),
    "bangalore": (12.9716, 77.5946),
    "bengaluru": (12.9716, 77.5946),
    "delhi": (28.6139, 77.2090),
    "gurgaon": (28.4595, 77.0266),
}


def parse_coordinate_string(value: str | None) -> Coordinate | None:
    """Parse a string in the form 'lat,lng'."""
    if not value:
        return None

    match = _COORDINATE_PATTERN.match(value)
    if not match:
        return None

    return float(match.group(1)), float(match.group(2))


def resolve_location(
    label: str | None,
    explicit_coords: Coordinate | None = None,
) -> Coordinate:
    """Resolve a location deterministically when geocoding is unavailable."""
    if explicit_coords is not None:
        return explicit_coords

    parsed = parse_coordinate_string(label)
    if parsed is not None:
        return parsed

    normalized = (label or "").strip().lower()
    for known_name, coords in KNOWN_LOCATIONS.items():
        if known_name in normalized:
            return coords

    digest = hashlib.sha256(normalized.encode("utf-8")).digest()
    lat_offset = (digest[0] / 255.0 - 0.5) * 0.28
    lng_offset = (digest[1] / 255.0 - 0.5) * 0.36
    return 12.9716 + lat_offset, 77.5946 + lng_offset


def haversine_distance_m(start: Coordinate, end: Coordinate) -> float:
    """Return the great-circle distance between two coordinates in meters."""
    lat1, lng1 = start
    lat2, lng2 = end

    radius = 6_371_000.0
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    d_phi = math.radians(lat2 - lat1)
    d_lambda = math.radians(lng2 - lng1)

    a = (
        math.sin(d_phi / 2) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(d_lambda / 2) ** 2
    )
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
    return radius * c


def path_distance_m(points: Sequence[Coordinate]) -> float:
    """Return total path distance across consecutive points."""
    if len(points) < 2:
        return 0.0

    distance = 0.0
    for start, end in zip(points, points[1:]):
        distance += haversine_distance_m(start, end)
    return distance


def interpolate_point(start: Coordinate, end: Coordinate, ratio: float) -> Coordinate:
    """Return a linear interpolation between two points."""
    return (
        start[0] + (end[0] - start[0]) * ratio,
        start[1] + (end[1] - start[1]) * ratio,
    )


def offset_midpoint(
    start: Coordinate,
    end: Coordinate,
    amplitude: float,
) -> Coordinate:
    """Create a midpoint offset perpendicular to the segment."""
    lat1, lng1 = start
    lat2, lng2 = end
    mid_lat = (lat1 + lat2) / 2
    mid_lng = (lng1 + lng2) / 2

    d_lat = lat2 - lat1
    d_lng = lng2 - lng1
    norm = math.hypot(d_lat, d_lng) or 1.0
    perp_lat = -d_lng / norm
    perp_lng = d_lat / norm

    return mid_lat + perp_lat * amplitude, mid_lng + perp_lng * amplitude


def encode_polyline(points: Iterable[Coordinate]) -> str:
    """Encode coordinates using Google's polyline algorithm."""
    encoded: List[str] = []
    last_lat = 0
    last_lng = 0

    for lat, lng in points:
        lat_i = int(round(lat * 1e5))
        lng_i = int(round(lng * 1e5))

        for delta in (lat_i - last_lat, lng_i - last_lng):
            value = ~(delta << 1) if delta < 0 else delta << 1
            while value >= 0x20:
                encoded.append(chr((0x20 | (value & 0x1F)) + 63))
                value >>= 5
            encoded.append(chr(value + 63))

        last_lat = lat_i
        last_lng = lng_i

    return "".join(encoded)


def decode_polyline(polyline: str) -> List[Coordinate]:
    """Decode a Google polyline string into a list of coordinates."""
    if not polyline:
        return []

    index = 0
    lat = 0
    lng = 0
    points: List[Coordinate] = []

    while index < len(polyline):
        for coord_name in ("lat", "lng"):
            shift = 0
            result = 0

            while True:
                if index >= len(polyline):
                    raise ValueError("Invalid encoded polyline.")
                byte = ord(polyline[index]) - 63
                index += 1
                result |= (byte & 0x1F) << shift
                shift += 5
                if byte < 0x20:
                    break

            delta = ~(result >> 1) if result & 1 else result >> 1
            if coord_name == "lat":
                lat += delta
            else:
                lng += delta

        points.append((lat / 1e5, lng / 1e5))

    return points


def sample_points(points: Sequence[Coordinate], max_points: int) -> List[Coordinate]:
    """Downsample a polyline while keeping the first and last points."""
    if len(points) <= max_points:
        return list(points)

    last_index = len(points) - 1
    indices = {
        round(i * last_index / (max_points - 1))
        for i in range(max_points)
    }
    return [points[index] for index in sorted(indices)]


def canonical_segment_key(start: Coordinate, end: Coordinate) -> str:
    """Return a direction-independent key for an edge segment."""
    first, second = sorted(
        ((round(start[0], 5), round(start[1], 5)), (round(end[0], 5), round(end[1], 5)))
    )
    return (
        f"{first[0]:.5f},{first[1]:.5f}|"
        f"{second[0]:.5f},{second[1]:.5f}"
    )
