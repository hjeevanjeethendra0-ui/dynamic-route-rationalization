"""Security helpers for HTTP and websocket access control."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Optional

from fastapi import HTTPException, Request, WebSocket, status

from backend.utils.logger import get_logger

DEFAULT_DEV_API_KEY = "dev-local-token"
VEHICLE_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{2,63}$")

logger = get_logger(__name__)


@dataclass(frozen=True)
class SecurityConfig:
    """Runtime security configuration."""

    api_keys: frozenset[str]
    using_default_dev_key: bool = False


def _load_security_config() -> SecurityConfig:
    raw_keys = os.getenv("TRACKING_API_KEYS", "") or os.getenv("APP_API_KEYS", "")
    if raw_keys.strip():
        keys = frozenset(key.strip() for key in raw_keys.split(",") if key.strip())
        return SecurityConfig(api_keys=keys, using_default_dev_key=False)

    logger.warning(
        "TRACKING_API_KEYS is not configured. Falling back to the development key '%s'.",
        DEFAULT_DEV_API_KEY,
    )
    return SecurityConfig(
        api_keys=frozenset({DEFAULT_DEV_API_KEY}),
        using_default_dev_key=True,
    )


SECURITY_CONFIG = _load_security_config()


def normalize_coordinate(value: float) -> float:
    """Normalize coordinates to a stable precision suitable for GPS tracking."""
    return round(float(value), 6)


def extract_api_key_from_request(request: Request) -> Optional[str]:
    """Extract the API key from headers or query params."""
    authorization = request.headers.get("authorization", "").strip()
    if authorization.lower().startswith("bearer "):
        return authorization[7:].strip() or None

    return (
        request.headers.get("x-api-key")
        or request.query_params.get("token")
        or None
    )


def extract_api_key_from_websocket(websocket: WebSocket) -> Optional[str]:
    """Extract the API key from websocket headers or query params."""
    authorization = websocket.headers.get("authorization", "").strip()
    if authorization.lower().startswith("bearer "):
        return authorization[7:].strip() or None

    return (
        websocket.headers.get("x-api-key")
        or websocket.query_params.get("token")
        or None
    )


def validate_api_key(api_key: Optional[str]) -> str:
    """Validate that an API key is configured and accepted."""
    normalized = (api_key or "").strip()
    if not normalized or normalized not in SECURITY_CONFIG.api_keys:
        raise ValueError("Invalid or missing API key.")
    return normalized


async def require_api_key(request: Request) -> str:
    """FastAPI dependency for HTTP API key validation."""
    try:
        return validate_api_key(extract_api_key_from_request(request))
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=str(exc),
        ) from exc


def validate_vehicle_id(vehicle_id: str) -> str:
    """Validate a vehicle identifier to prevent spoofing and malformed IDs."""
    normalized = vehicle_id.strip()
    if not VEHICLE_ID_PATTERN.fullmatch(normalized):
        raise ValueError(
            "Vehicle id must be 3-64 chars and contain only letters, digits, '.', '_', ':', or '-'."
        )
    return normalized
