"""Threshold, damping, and routing tests for the fixed CREST engines."""

from math import isnan, nan

import pytest

from river_forecasting.src.crest_m08 import CrestM07Forecaster, CrestM08Forecaster


@pytest.mark.parametrize("engine", [CrestM07Forecaster(), CrestM08Forecaster()])
@pytest.mark.parametrize("velocity,trend", [(10.0, 30.0), (30.0, 15.0), (0.0, 0.0)])
def test_tranquil_and_exact_dry_thresholds(engine, velocity, trend):
    result = engine.forecast(velocity, trend, telemetry_age_hours=0.0)
    assert result.status == "PERSISTENCE"
    assert result.delta_mm == (0.0, 0.0, 0.0)


def test_wet_gate_changes_confirmation_only():
    baseline = CrestM07Forecaster().forecast(7.0, 10.0, telemetry_age_hours=0.0)
    assert baseline.status == "PERSISTENCE"
    for rain in (20.0, 25.0):
        result = CrestM08Forecaster().forecast(
            7.0, 10.0, telemetry_age_hours=0.0, precip_3h_mm=rain,
        )
        assert result.status == "SURGE"
        assert result.delta_mm == pytest.approx((3.5, 5.25, 6.125))


@pytest.mark.parametrize("velocity,trend", [(5.0, 10.0), (7.0, 8.0)])
def test_wet_gate_strict_stage_thresholds(velocity, trend):
    result = CrestM08Forecaster().forecast(
        velocity, trend, telemetry_age_hours=0.0, precip_3h_mm=25.0,
    )
    assert result.status == "PERSISTENCE"


@pytest.mark.parametrize("rain", [None, nan, 19.99])
def test_dry_gate_with_missing_or_insufficient_rain(rain):
    engine = CrestM08Forecaster()
    locked = engine.forecast(7.0, 10.0, telemetry_age_hours=0.0, precip_3h_mm=rain)
    surge = engine.forecast(12.0, 16.0, telemetry_age_hours=0.0, precip_3h_mm=rain)
    assert locked.status == "PERSISTENCE"
    assert surge.status == "SURGE"
    if rain is None or isnan(rain):
        assert isnan(locked.precip_3h_mm)
        assert isnan(surge.precip_3h_mm)


@pytest.mark.parametrize(
    "current,previous,gamma", [(30.0, 33.0, 0.30), (25.0, 22.0, 0.65),
                               (24.0, 21.0, 0.50), (25.0, 23.0, 0.50),
                               (25.0, 27.0, 0.50), (25.0, None, 0.50)],
)
def test_curvature_geometric_weights(current, previous, gamma):
    result = CrestM08Forecaster().forecast(
        current, 65.0, telemetry_age_hours=0.0, previous_dH_1h_mm=previous,
    )
    assert result.gamma == gamma
    assert result.delta_mm == pytest.approx(
        tuple(current * sum(gamma**k for k in range(1, h + 1)) for h in (1, 2, 3)),
    )


@pytest.mark.parametrize(
    "inflow,outflow,area", [(None, 10.0, 1e6), (20.0, None, 1e6),
                           (20.0, 10.0, None), (20.0, 10.0, 0.0), (nan, 10.0, 1e6)],
)
def test_reservoir_lock_without_valid_routing_inputs(inflow, outflow, area):
    result = CrestM08Forecaster().forecast(
        100.0, 200.0, telemetry_age_hours=0.0, regime="RESERVOIR",
        precip_3h_mm=25.0, q_in_m3s=inflow, q_out_m3s=outflow, surface_area_m2=area,
    )
    assert result.status == "RESERVOIR_LOCK"
    assert result.delta_mm == (0.0, 0.0, 0.0)


@pytest.mark.parametrize("inflow,outflow", [(20.0, 10.0), (0.0, 10.0), (0.0, 0.0)])
def test_reservoir_routing(inflow, outflow):
    result = CrestM08Forecaster().forecast(
        100.0, 200.0, telemetry_age_hours=3.0, regime="RESERVOIR",
        q_in_m3s=inflow, q_out_m3s=outflow, surface_area_m2=1e6,
    )
    assert result.status == "RESERVOIR_ROUTING"
    assert result.delta_mm == pytest.approx(
        tuple((inflow - outflow) * 3600.0 * h / 1e6 * 1000.0 for h in (1, 2, 3)),
    )


@pytest.mark.parametrize("engine", [CrestM07Forecaster(), CrestM08Forecaster()])
def test_freshness_exact_boundary(engine):
    fresh = engine.forecast(20.0, 30.0, telemetry_age_hours=3.0)
    stale = engine.forecast(20.0, 30.0, telemetry_age_hours=3.0001)
    assert fresh.status == "SURGE"
    assert fresh.delta_mm == pytest.approx((10.0, 15.0, 17.5))
    assert stale.status == "STALE"
    assert stale.delta_mm == (0.0, 0.0, 0.0)


def test_stale_reservoir_discharge_cannot_enable_routing():
    result = CrestM08Forecaster().forecast(
        100.0, 200.0, telemetry_age_hours=3.1, regime="RESERVOIR",
        q_in_m3s=20.0, q_out_m3s=10.0, surface_area_m2=1e6,
    )
    assert result.status == "STALE"
    assert result.delta_mm == (0.0, 0.0, 0.0)


def test_benchmark_discovers_reservoir_and_scores_exact_hour_pairs(tmp_path):
    from scripts.evaluate_m08_vs_m07 import discover, evaluate, summarize, unique_values

    archive = tmp_path / "data"
    archive.mkdir()
    (archive / "multi_station.csv").write_text(
        "station_name,timestamp_ist,stage_m\n"
        "Suki Dam,2026-06-01 00:00:00,200.0\n"
        "Suki Dam,2026-06-01 01:00:00,200.0\n"
        "Suki Dam,2026-06-01 02:00:00,200.0\n"
        "Suki Dam,2026-06-01 03:00:00,200.1\n"
        "Suki Dam,2026-06-01 04:00:00,200.05\n"
        "Suki Dam,2026-06-01 06:00:00,200.0\n"
        "Shivade,2026-06-01 03:00:00,300.0\n",
        encoding="utf-8",
    )
    stages, rainfall, sources = discover(tmp_path)
    assert len(stages["Shivade"]) == 1
    assert sources["Suki Dam"] == {"data/multi_station.csv"}
    errors, rollover, rain_origins, _ = evaluate(
        unique_values(stages["Suki Dam"]), unique_values(rainfall["Suki Dam"]), "RESERVOIR",
    )
    metrics = summarize(errors, rollover)
    assert rain_origins == 0
    assert metrics["CREST-M08"] == metrics["M01"]
    assert metrics["M01"]["+1h"]["rollover_mae_mm"] == pytest.approx(50.0)
    assert metrics["M01"]["+2h"]["n"] == 1
    assert metrics["M01"]["+2h"]["rollover_n"] == 0
    assert metrics["M01"]["+3h"]["mae_mm"] == pytest.approx(100.0)
