"""FastAPI routes for route optimization."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Request

from backend.api.schemas import OptimizeRouteRequest, OptimizeRouteResponse
from backend.services.security import require_api_key
from backend.services.routing_service import RoutingService

router = APIRouter()


def get_routing_service(request: Request) -> RoutingService:
    """Dependency to fetch routing service from app state."""
    service = getattr(request.app.state, "routing_service", None)
    if service is None:
        raise HTTPException(status_code=500, detail="Routing service not initialized.")
    return service


@router.post("/optimize-route", response_model=OptimizeRouteResponse)
async def optimize_route(
    payload: OptimizeRouteRequest,
    _: str = Depends(require_api_key),
    routing_service: RoutingService = Depends(get_routing_service),
) -> OptimizeRouteResponse:
    """Optimize route using dynamic congestion-aware A* search."""
    try:
        if not payload.destination and (payload.destination_lat is None or payload.destination_lng is None):
            raise HTTPException(status_code=422, detail="Destination label or coordinates are required.")
        if not payload.origin and (payload.origin_lat is None or payload.origin_lng is None):
            raise HTTPException(status_code=422, detail="Origin label or coordinates are required.")

        result = await routing_service.optimize_route(
            origin=payload.origin,
            destination=payload.destination,
            waypoints=payload.waypoints,
            origin_coords=(
                (payload.origin_lat, payload.origin_lng)
                if payload.origin_lat is not None and payload.origin_lng is not None
                else None
            ),
            destination_coords=(
                (payload.destination_lat, payload.destination_lng)
                if payload.destination_lat is not None and payload.destination_lng is not None
                else None
            ),
            live_speeds=payload.live_speeds,
        )
        return OptimizeRouteResponse(**result)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Route optimization failed: {exc}") from exc
