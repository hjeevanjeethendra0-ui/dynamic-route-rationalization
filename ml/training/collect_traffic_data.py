"""Collect real historical traffic data for Bengaluru road segments.

Supports two providers, selectable via the TRAFFIC_PROVIDER env var:
  - "tomtom"  (default)  – TomTom Traffic Stats / Flow API
  - "here"               – HERE Traffic Flow API

Usage
-----
Set environment variables then run:

    TRAFFIC_PROVIDER=tomtom TOMTOM_API_KEY=<key> python -m ml.training.collect_traffic_data
    TRAFFIC_PROVIDER=here   HERE_API_KEY=<key>   python -m ml.training.collect_traffic_data

The script writes ``data/traffic/bengaluru_traffic.npy`` (features) and
``data/traffic/bengaluru_targets.npy`` (congestion targets), which
``train_real.py`` can consume directly in place of synthetic data.

Data layout
-----------
features : float32 array, shape (T, N, 4)
    T = collected time steps (one per API call, typically hourly)
    N = number of road segments / nodes
    Features per (t, n):
        [0] speed_ratio    – observed_speed / free_flow_speed  (0–1, inverted → density)
        [1] historical     – rolling 7-day mean speed ratio for the same hour
        [2] sin(hour)
        [3] cos(hour)

targets : float32 array, shape (T, N)
    Congestion index = 1 – speed_ratio, clipped to [0, 1].
"""

from __future__ import annotations

import json
import logging
import os
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

# ---------------------------------------------------------------------------
# Bengaluru road segments used as sampling points.
# Each entry is (name, lat, lng).  Extend this list or replace with your
# own segment midpoints extracted from the live graph.
# ---------------------------------------------------------------------------
BENGALURU_SEGMENTS: List[Tuple[str, float, float]] = [
    ("MG Road",              12.9753, 77.6069),
    ("Brigade Road",         12.9718, 77.6083),
    ("Residency Road",       12.9699, 77.6080),
    ("Cunningham Road",      12.9895, 77.5965),
    ("Lavelle Road",         12.9688, 77.5993),
    ("Hosur Road KR Puram",  12.9510, 77.6482),
    ("Outer Ring Road",      12.9352, 77.6864),
    ("Bellary Road",         13.0358, 77.5971),
    ("Old Airport Road",     12.9588, 77.6488),
    ("Sarjapur Road",        12.9102, 77.6784),
    ("Bannerghatta Road",    12.9100, 77.5950),
    ("Mysore Road",          12.9548, 77.5136),
    ("Tumkur Road",          13.0300, 77.5249),
    ("Hennur Road",          13.0296, 77.6362),
    ("Whitefield Main Road", 12.9698, 77.7499),
    ("ITPL Road",            12.9857, 77.7293),
    ("Marathahalli",         12.9587, 77.7011),
    ("Koramangala 80ft",     12.9340, 77.6269),
    ("Indiranagar 100ft",    12.9780, 77.6408),
    ("Jayanagar 4th Block",  12.9260, 77.5832),
    ("Rajajinagar",          12.9991, 77.5543),
    ("Yeshwantpur",          13.0204, 77.5508),
    ("Electronic City Ph1",  12.8392, 77.6771),
    ("Electronic City Ph2",  12.8299, 77.6769),
    ("Silk Board Junction",  12.9175, 77.6229),
    ("KR Puram Bridge",      13.0012, 77.6958),
    ("Hebbal Flyover",       13.0464, 77.5968),
    ("Nagavara",             13.0414, 77.6216),
    ("Kalyan Nagar",         13.0303, 77.6437),
    ("Domlur",               12.9590, 77.6412),
    ("Koramangala 1st Block",12.9352, 77.6187),
    ("Basavanagudi",         12.9423, 77.5737),
    ("Malleswaram",          13.0025, 77.5661),
    ("Jayanagar 9th Block",  12.9114, 77.5887),
    ("RT Nagar",             13.0310, 77.5985),
    ("Yelahanka",            13.1005, 77.5962),
]

NUM_NODES = len(BENGALURU_SEGMENTS)


# ---------------------------------------------------------------------------
# Provider helpers
# ---------------------------------------------------------------------------

def _tomtom_flow(lat: float, lng: float, api_key: str) -> Optional[Dict]:
    """Fetch TomTom Traffic Flow for a point and return parsed JSON or None."""
    try:
        import urllib.request
        zoom = 15
        url = (
            f"https://api.tomtom.com/traffic/services/4/flowSegmentData/absolute/{zoom}/json"
            f"?point={lat},{lng}&unit=KMPH&openLr=false&key={api_key}"
        )
        with urllib.request.urlopen(url, timeout=10) as resp:
            return json.loads(resp.read().decode())
    except Exception as exc:
        logger.warning("TomTom API error at (%.4f, %.4f): %s", lat, lng, exc)
        return None


def _here_flow(lat: float, lng: float, api_key: str) -> Optional[Dict]:
    """Fetch HERE Traffic Flow for a point and return parsed JSON or None."""
    try:
        import urllib.request
        # HERE Flow v3
        url = (
            f"https://data.traffic.hereapi.com/v7/flow"
            f"?locationReferencing=shape&in=circle:{lat},{lng};r=100&apiKey={api_key}"
        )
        with urllib.request.urlopen(url, timeout=10) as resp:
            return json.loads(resp.read().decode())
    except Exception as exc:
        logger.warning("HERE API error at (%.4f, %.4f): %s", lat, lng, exc)
        return None


def _speed_ratio_tomtom(data: Dict) -> float:
    """Extract current/freeflow speed ratio from TomTom response."""
    try:
        segment = data["flowSegmentData"]
        current = float(segment["currentSpeed"])
        free = float(segment["freeFlowSpeed"])
        return float(np.clip(current / max(free, 1.0), 0.0, 1.0))
    except (KeyError, TypeError, ZeroDivisionError):
        return 0.5


def _speed_ratio_here(data: Dict) -> float:
    """Extract current/freeflow speed ratio from HERE response."""
    try:
        results = data.get("results", [])
        if not results:
            return 0.5
        ratios = []
        for result in results:
            for loc in result.get("location", {}).get("shape", {}).get("links", []):
                speed = loc.get("currentFlow", {})
                current = float(speed.get("speed", 0))
                free = float(speed.get("freeFlow", 1))
                if free > 0:
                    ratios.append(np.clip(current / free, 0.0, 1.0))
        return float(np.mean(ratios)) if ratios else 0.5
    except Exception:
        return 0.5


# ---------------------------------------------------------------------------
# Collection loop
# ---------------------------------------------------------------------------

def collect_one_step(provider: str, api_key: str) -> np.ndarray:
    """Fetch current speed ratios for all segments, return shape (N,)."""
    ratios = np.zeros(NUM_NODES, dtype=np.float32)
    for idx, (name, lat, lng) in enumerate(BENGALURU_SEGMENTS):
        if provider == "here":
            data = _here_flow(lat, lng, api_key)
            ratios[idx] = _speed_ratio_here(data) if data else 0.5
        else:
            data = _tomtom_flow(lat, lng, api_key)
            ratios[idx] = _speed_ratio_tomtom(data) if data else 0.5
        time.sleep(0.15)  # stay within free-tier rate limits
    logger.info("Collected step: mean_speed_ratio=%.3f", float(np.mean(ratios)))
    return ratios


def collect_dataset(
    total_hours: int = 168,       # 1 week
    interval_minutes: int = 60,
    provider: str = "tomtom",
    api_key: str = "",
    output_dir: Optional[Path] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Collect ``total_hours`` hourly snapshots and build feature/target arrays.

    Returns
    -------
    features : float32, shape (T, N, 4)
    targets  : float32, shape (T, N)
    """
    if not api_key:
        raise ValueError(
            "API key is required. Set TOMTOM_API_KEY or HERE_API_KEY env var."
        )

    if output_dir is None:
        output_dir = Path(__file__).resolve().parents[2] / "data" / "traffic"
    output_dir.mkdir(parents=True, exist_ok=True)

    speed_ratios: List[np.ndarray] = []
    timestamps: List[datetime] = []

    logger.info(
        "Starting collection: provider=%s, steps=%d, interval=%dmin",
        provider, total_hours, interval_minutes,
    )

    for step in range(total_hours):
        now = datetime.now(tz=timezone.utc)
        ratios = collect_one_step(provider, api_key)
        speed_ratios.append(ratios)
        timestamps.append(now)

        # Save checkpoint every 24 steps
        if (step + 1) % 24 == 0:
            _save_checkpoint(speed_ratios, timestamps, output_dir)

        if step < total_hours - 1:
            time.sleep(interval_minutes * 60)

    features, targets = _build_feature_arrays(speed_ratios, timestamps)
    np.save(output_dir / "bengaluru_traffic_features.npy", features)
    np.save(output_dir / "bengaluru_traffic_targets.npy", targets)
    logger.info(
        "Saved features %s and targets %s to %s",
        features.shape, targets.shape, output_dir,
    )
    return features, targets


def _build_feature_arrays(
    speed_ratios: List[np.ndarray],
    timestamps: List[datetime],
) -> Tuple[np.ndarray, np.ndarray]:
    """Convert collected speed ratios to model-ready feature/target arrays."""
    T = len(speed_ratios)
    N = NUM_NODES
    ratio_matrix = np.stack(speed_ratios, axis=0)  # (T, N)

    # Rolling 7-step (7h) mean as historical proxy
    historical = np.zeros_like(ratio_matrix)
    window = 7
    for t in range(T):
        start = max(0, t - window + 1)
        historical[t] = ratio_matrix[start : t + 1].mean(axis=0)

    features = np.zeros((T, N, 4), dtype=np.float32)
    targets = np.zeros((T, N), dtype=np.float32)

    for t, ts in enumerate(timestamps):
        hour = ts.hour
        # Feature [0]: inverted speed ratio → congestion-like density
        features[t, :, 0] = np.clip(1.0 - ratio_matrix[t], 0.0, 1.0)
        # Feature [1]: historical traffic (same framing)
        features[t, :, 1] = np.clip(1.0 - historical[t], 0.0, 1.0)
        features[t, :, 2] = float(np.sin(2 * np.pi * hour / 24))
        features[t, :, 3] = float(np.cos(2 * np.pi * hour / 24))
        # Target: congestion index
        targets[t] = np.clip(1.0 - ratio_matrix[t], 0.0, 1.0)

    return features, targets


def _save_checkpoint(
    speed_ratios: List[np.ndarray],
    timestamps: List[datetime],
    output_dir: Path,
) -> None:
    features, targets = _build_feature_arrays(speed_ratios, timestamps)
    np.save(output_dir / "bengaluru_traffic_features_checkpoint.npy", features)
    np.save(output_dir / "bengaluru_traffic_targets_checkpoint.npy", targets)
    logger.info("Checkpoint saved (%d steps).", len(speed_ratios))


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    _provider = os.getenv("TRAFFIC_PROVIDER", "tomtom").lower()
    if _provider == "here":
        _api_key = os.getenv("HERE_API_KEY", "")
    else:
        _api_key = os.getenv("TOMTOM_API_KEY", "")

    collect_dataset(
        total_hours=int(os.getenv("COLLECT_HOURS", "168")),
        interval_minutes=int(os.getenv("COLLECT_INTERVAL_MIN", "60")),
        provider=_provider,
        api_key=_api_key,
    )
