"""Pydantic request/response schemas for routing API."""

from __future__ import annotations

from typing import Dict, List, Optional

from pydantic import BaseModel, Field


class OptimizeRouteRequest(BaseModel):
    """Payload for route optimization request."""

    origin: Optional[str] = Field(default=None, description="Route origin label.")
    destination: Optional[str] = Field(default=None, description="Route destination label.")
    origin_lat: Optional[float] = Field(default=None, description="Optional origin latitude.")
    origin_lng: Optional[float] = Field(default=None, description="Optional origin longitude.")
    destination_lat: Optional[float] = Field(default=None, description="Optional destination latitude.")
    destination_lng: Optional[float] = Field(default=None, description="Optional destination longitude.")
    waypoints: List[str] = Field(default_factory=list, description="Intermediate stops.")
    live_speeds: Optional[Dict[int, float]] = Field(
        default=None,
        description="Optional node-level live traffic overrides.",
    )


class StepDistance(BaseModel):
    """Distance payload for a navigation step."""

    text: str
    value: float


class StepLocation(BaseModel):
    """Lat/lng pair for a navigation step."""

    lat: float
    lng: float


class NavigationStep(BaseModel):
    """Turn-by-turn navigation step."""

    html_instructions: str
    distance: StepDistance
    end_location: StepLocation


class IncidentInfo(BaseModel):
    """A detected traffic incident surfaced from anomaly clustering."""

    incident_id: str
    severity: str
    lat: float
    lng: float
    affected_edges: List
    max_penalty: float
    description: str


class ParetoRoute(BaseModel):
    """A Pareto-optimal route alternative with explicit time/congestion tradeoff."""

    path: List[int]
    time_s: float
    congestion: float
    tradeoff_msg: str
    cost: float


class RouteInfo(BaseModel):
    """Route details returned by optimizer."""

    route_id: str
    source: str
    provider_distance_m: float
    provider_duration_in_traffic_s: float
    estimated_distance_m: float
    estimated_duration_s: float
    congestion_score: float
    congestion_label: str
    overview_polyline: str
    mapped_path: List[int]
    optimized_path: List[int]
    cost: float
    steps: List[NavigationStep]
    incidents: List[IncidentInfo] = Field(default_factory=list)
    pareto_routes: List[ParetoRoute] = Field(default_factory=list)


class OptimizeRouteResponse(BaseModel):
    """Response for optimized route selection."""

    selected_route: RouteInfo
    alternative_routes: List[RouteInfo]
