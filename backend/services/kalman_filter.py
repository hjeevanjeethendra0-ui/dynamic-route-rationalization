"""Kalman filtering utilities for smoothing GPS coordinates."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple


@dataclass
class ScalarKalmanFilter:
    """Simple scalar Kalman filter used per coordinate axis."""

    process_variance: float = 1e-5
    measurement_variance: float = 1e-4
    estimate: Optional[float] = None
    error_estimate: float = 1.0

    def update(self, measurement: float) -> float:
        """Update the scalar state estimate from a new measurement."""
        if self.estimate is None:
            self.estimate = measurement
            return self.estimate

        priori_estimate = self.estimate
        priori_error = self.error_estimate + self.process_variance
        kalman_gain = priori_error / (priori_error + self.measurement_variance)

        self.estimate = priori_estimate + kalman_gain * (measurement - priori_estimate)
        self.error_estimate = (1.0 - kalman_gain) * priori_error
        return self.estimate

    def reset(self) -> None:
        """Reset the filter state."""
        self.estimate = None
        self.error_estimate = 1.0


class LatLngKalmanFilter:
    """Two-dimensional Kalman filter for the [latitude, longitude] state."""

    def __init__(
        self,
        process_variance: float = 1e-5,
        measurement_variance: float = 1e-4,
    ) -> None:
        self.latitude = ScalarKalmanFilter(
            process_variance=process_variance,
            measurement_variance=measurement_variance,
        )
        self.longitude = ScalarKalmanFilter(
            process_variance=process_variance,
            measurement_variance=measurement_variance,
        )

    def update(self, latitude: float, longitude: float) -> Tuple[float, float]:
        """Update and return the smoothed lat/lng estimate."""
        return (
            self.latitude.update(latitude),
            self.longitude.update(longitude),
        )

    def reset(self) -> None:
        """Reset both coordinate filters."""
        self.latitude.reset()
        self.longitude.reset()
