"""Datum-invariant short-range stage forecasts for CREST M07 and M08."""

from dataclasses import dataclass
from math import isfinite, nan
from typing import Literal

HORIZONS = (1, 2, 3)
Regime = Literal["ALLUVIAL", "RESERVOIR"]
ForecastStatus = Literal["STALE", "PERSISTENCE", "SURGE", "RESERVOIR_LOCK", "RESERVOIR_ROUTING"]


@dataclass(frozen=True)
class CrestForecast:
    """Stage changes in millimeters, ordered by +1h, +2h, and +3h."""

    delta_mm: tuple[float, float, float] = (0.0, 0.0, 0.0)
    status: ForecastStatus = "PERSISTENCE"
    gamma: float | None = None
    precip_3h_mm: float = nan


def _fresh(age: float) -> bool:
    return 0.0 <= age <= 3.0


def _trend(velocity: float, gamma: float, rain: float = nan) -> CrestForecast:
    second = gamma + gamma**2
    return CrestForecast(
        (velocity * gamma, velocity * second, velocity * (second + gamma**3)),
        "SURGE", gamma, rain,
    )


class CrestM07Forecaster:
    """Frozen dual-threshold baseline with geometric damping."""

    def forecast(
        self, dH_1h_mm: float, dH_3h_mm: float, *, telemetry_age_hours: float
    ) -> CrestForecast:
        if not _fresh(telemetry_age_hours):
            return CrestForecast(status="STALE")
        if dH_1h_mm > 10.0 and dH_3h_mm > 15.0:
            return _trend(dH_1h_mm, 0.50)
        return CrestForecast()


class CrestM08Forecaster:
    """Rain-gated, curvature-adaptive forecasts with optional reservoir routing."""

    @staticmethod
    def compute_dynamic_gamma(d2H_mm_h2: float, dH_1h_mm: float | None = None) -> float:
        if d2H_mm_h2 < -2.0:
            return 0.30
        if d2H_mm_h2 > 2.0 and dH_1h_mm is not None and dH_1h_mm >= 25.0:
            return 0.65
        return 0.50

    def forecast(
        self,
        dH_1h_mm: float,
        dH_3h_mm: float,
        *,
        telemetry_age_hours: float,
        previous_dH_1h_mm: float | None = None,
        precip_3h_mm: float | None = None,
        regime: Regime = "ALLUVIAL",
        q_in_m3s: float | None = None,
        q_out_m3s: float | None = None,
        surface_area_m2: float | None = None,
    ) -> CrestForecast:
        rain = precip_3h_mm if precip_3h_mm is not None else nan
        if not _fresh(telemetry_age_hours):
            return CrestForecast(status="STALE", precip_3h_mm=rain)
        if regime == "RESERVOIR":
            if (
                q_in_m3s is not None and isfinite(q_in_m3s) and q_in_m3s >= 0.0
                and q_out_m3s is not None and isfinite(q_out_m3s) and q_out_m3s >= 0.0
                and surface_area_m2 is not None and isfinite(surface_area_m2)
                and surface_area_m2 > 0.0
            ):
                hourly_mm = (q_in_m3s - q_out_m3s) * 3600.0 / surface_area_m2 * 1000.0
                return CrestForecast(
                    (hourly_mm, 2 * hourly_mm, 3 * hourly_mm),
                    status="RESERVOIR_ROUTING", precip_3h_mm=rain,
                )
            return CrestForecast(status="RESERVOIR_LOCK", precip_3h_mm=rain)
        if regime != "ALLUVIAL":
            raise ValueError(f"Unknown station regime: {regime}")

        wet = isfinite(rain) and rain >= 20.0
        threshold_1h, threshold_3h = (5.0, 8.0) if wet else (10.0, 15.0)
        if dH_1h_mm > threshold_1h and dH_3h_mm > threshold_3h:
            acceleration = dH_1h_mm - previous_dH_1h_mm if previous_dH_1h_mm is not None else nan
            return _trend(dH_1h_mm, self.compute_dynamic_gamma(acceleration, dH_1h_mm), rain)
        return CrestForecast(precip_3h_mm=rain)
