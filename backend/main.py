"""FastAPI application entrypoint for Dynamic Route Rationalization System."""

from __future__ import annotations

import os
from pathlib import Path

from fastapi import Depends, FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware

from backend.api.routes import router
from backend.services.anomaly_detector import AnomalyDetector
from backend.services.google_maps_service import GoogleMapsService
from backend.services.graph_service import GraphService
from backend.services.load_balancer import LoadBalancer
from backend.services.routing_service import RoutingService, build_default_predictor
from backend.services.security import extract_api_key_from_websocket, require_api_key, validate_api_key
from backend.services.tracking_service import TrackingService
from backend.utils.logger import get_logger

logger = get_logger(__name__)


def _load_cors_origins() -> list[str]:
    """Load explicit CORS origins suitable for local dev and production overrides."""
    raw_origins = os.getenv(
        "CORS_ALLOW_ORIGINS",
        "null,http://127.0.0.1:5500,http://localhost:5500,http://127.0.0.1:8000,http://localhost:8000",
    )
    return [origin.strip() for origin in raw_origins.split(",") if origin.strip()]


def create_app() -> FastAPI:
    """Application factory with dependency-injected services."""
    app = FastAPI(title="Dynamic Route Rationalization System", version="1.0.0")
    cors_origins = _load_cors_origins()

    app.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    project_root = Path(__file__).resolve().parents[1]

    graph_service = GraphService(num_nodes=50)
    google_maps_service = GoogleMapsService()
    anomaly_detector = AnomalyDetector(threshold=0.3, penalty_value=10.0)
    load_balancer = LoadBalancer()

    predictor = build_default_predictor(project_root)
    if predictor is None:
        logger.warning("Model artifacts not found. Training is required for ML predictions.")

    routing_service = RoutingService(
        graph_service=graph_service,
        google_maps_service=google_maps_service,
        anomaly_detector=anomaly_detector,
        load_balancer=load_balancer,
        predictor=predictor,
        time_steps=12,
    )
    tracking_service = TrackingService(
        load_balancer=load_balancer,
        graph_service=graph_service,
    )
    # Change #1 – inject tracking_service so RoutingService can read
    # real user density per segment from the WebSocket layer.
    routing_service.tracking_service = tracking_service

    app.state.routing_service = routing_service
    app.state.tracking_service = tracking_service
    app.include_router(router)

    @app.on_event("startup")
    async def startup() -> None:
        await tracking_service.start()

    @app.on_event("shutdown")
    async def shutdown() -> None:
        await tracking_service.shutdown()

    @app.websocket("/ws")
    async def websocket_endpoint(websocket: WebSocket) -> None:
        """Accept real-time vehicle telemetry and broadcast smoothed updates."""
        try:
            validate_api_key(extract_api_key_from_websocket(websocket))
        except ValueError:
            await websocket.close(code=4401)
            return

        await tracking_service.connect(websocket)
        try:
            while True:
                payload = await websocket.receive_json()
                await tracking_service.handle_message(websocket, payload)
        except WebSocketDisconnect:
            await tracking_service.disconnect(websocket)
        except Exception as exc:
            logger.warning("websocket error: %s", exc)
            try:
                await websocket.send_json({"type": "error", "message": str(exc)})
            except Exception:
                pass
            await tracking_service.disconnect(websocket)

    @app.get("/health")
    async def health() -> dict:
        """Health check endpoint."""
        return {
            "status": "ok",
            "service": "dynamic-route-rationalization",
            **(await tracking_service.stats()),
        }

    @app.get("/admin/fleet")
    async def admin_fleet(_: str = Depends(require_api_key)) -> dict:
        """Return the current vehicle fleet snapshot for admin dashboards."""
        return await tracking_service.snapshot()

    return app


app = create_app()
