"""Evaluate fixed CREST models against persistence on historical hourly stages."""

from __future__ import annotations

import csv
from collections import defaultdict
from datetime import datetime, timedelta, timezone
import json
from math import isfinite
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from river_forecasting.src.crest_m08 import (
    HORIZONS, CrestM07Forecaster, CrestM08Forecaster, Regime,
)

STATIONS: dict[str, tuple[str, Regime]] = {
    "Vishnupuri Barrage": ("Godavari", "ALLUVIAL"),
    "Shivade": ("Krishna", "ALLUVIAL"),
    "Shigaon": ("Krishna", "ALLUVIAL"),
    "Ankali Bridge": ("Krishna", "ALLUVIAL"),
    "Suki Dam": ("Tapi", "RESERVOIR"),
    "Gosekhurd Dam": ("Wainganga", "RESERVOIR"),
    "Pauni Bridge": ("Wainganga", "ALLUVIAL"),
}
MODELS = ("M01", "CREST-M07", "CREST-M08")
VISHNUPURI_COHORTS = {
    "July Surge Inception": ("2026-07-30 00:00", "2026-07-31 05:00"),
    "September Tranquil": ("2026-09-01 00:00", "2026-09-30 23:00"),
    "Full Monsoon": ("2026-06-15 00:00", "2026-09-30 23:00"),
}
HOUR = timedelta(hours=1)
IST = timezone(timedelta(hours=5, minutes=30))
TIMES = ("timestamp_ist", "datetime", "dt", "timestamp", "Data Acquisition Time")
STAGES = ("stage_m", "River Water Level Telemetry Hourly (meter)", "stage_vishnupuri")
VISHNUPURI_RAIN_ARCHIVES = {
    "data/historical/insat3ds_hem_catchment_hourly_2026.csv",
    "data/historical/insat3ds_hem_catchment_hourly_sep2026.csv",
}


def station_name(label: str) -> str | None:
    words = set(re.findall(r"[a-z]+", label.lower()))
    for name in STATIONS:
        if name.split()[0].lower() in words:
            return name
    return None


def parse_time(value: str) -> datetime | None:
    try:
        timestamp = datetime.fromisoformat(value)
    except ValueError:
        try:
            timestamp = datetime.strptime(value, "%d-%m-%Y %H:%M")
        except ValueError:
            return None
    if timestamp.tzinfo is not None:
        timestamp = timestamp.astimezone(IST).replace(tzinfo=None)
    return timestamp


def number(value: str | None) -> float | None:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if isfinite(parsed) else None


def discover(root: Path):
    stages = {name: defaultdict(set) for name in STATIONS}
    rainfall = {name: defaultdict(set) for name in STATIONS}
    hourly_rain = {name: defaultdict(set) for name in STATIONS}
    sources = {name: set() for name in STATIONS}
    for directory in ("river_forecasting", "data"):
        for path in sorted((root / directory).rglob("*.csv")):
            relative_path = path.relative_to(root).as_posix()
            with path.open(encoding="utf-8-sig", newline="") as stream:
                rows = csv.DictReader(stream)
                fields = rows.fieldnames or []
                time_col = next((key for key in TIMES if key in fields), None)
                stage_col = next((key for key in STAGES if key in fields), None)
                hourly_col = next((key for key in (
                    "hourly_depth_mm", "hourly_rainfall_depth_mm", "rain_depth_1h_mm",
                ) if key in fields), None)
                station_col = next(
                    (key for key in ("station_name", "station", "Station") if key in fields),
                    None,
                )
                inferred = (
                    "Vishnupuri Barrage" if stage_col == "stage_vishnupuri"
                    else station_name(path.stem)
                )
                if relative_path in VISHNUPURI_RAIN_ARCHIVES:
                    inferred = "Vishnupuri Barrage"
                if not time_col or not (station_col or inferred):
                    continue
                if not stage_col and relative_path not in VISHNUPURI_RAIN_ARCHIVES:
                    continue
                for row in rows:
                    station = station_name(row[station_col] or "") if station_col else inferred
                    timestamp = parse_time(row[time_col] or "")
                    if station is None or timestamp is None:
                        continue
                    stage = number(row.get(stage_col))
                    if stage is not None and row.get("quality_flag", "VALID") in ("VALID", ""):
                        stages[station][timestamp].add(stage)
                        sources[station].add(relative_path)

                    if hourly_col:
                        depth = number(row[hourly_col])
                        qc = row.get("rain_qc_flag") or row.get("completeness")
                        if depth is not None and depth >= 0.0 and qc == "COMPLETE":
                            # The 2024 event floors scan times. The 2026 archives
                            # label bins by their end, using the interval (t-1h, t].
                            available_at = timestamp + HOUR if hourly_col == "hourly_depth_mm" else timestamp
                            hourly_rain[station][available_at].add(depth)
                    else:
                        rain = number(row.get("precip_3h_mm") or row.get("rain_3h_mm"))
                        if rain is not None and rain >= 0.0:
                            rainfall[station][timestamp].add(rain)

    for name, observations in hourly_rain.items():
        depth = unique_values(observations)
        for t in depth:
            if t - HOUR in depth and t - 2 * HOUR in depth:
                rainfall[name][t].add(depth[t] + depth[t - HOUR] + depth[t - 2 * HOUR])

    return stages, rainfall, sources


def unique_values(observations):
    """Exclude conflicting duplicates while tolerating float serialization noise."""
    return {
        timestamp: min(values)
        for timestamp, values in observations.items()
        if max(values) - min(values) <= 1e-9
    }


def evaluate(stage, rain, regime: Regime, *, window: tuple[datetime, datetime] | None = None):
    m07, m08 = CrestM07Forecaster(), CrestM08Forecaster()
    errors = {model: {h: [] for h in HORIZONS} for model in MODELS}
    crest_errors = {model: {h: [] for h in HORIZONS} for model in MODELS}
    rain_origins = wet_origins = 0
    for t, current in sorted(stage.items()):
        if window is not None and not window[0] <= t <= window[1]:
            continue
        if t - HOUR not in stage or t - 3 * HOUR not in stage:
            continue
        targets = {
            h: stage[t + h * HOUR] for h in HORIZONS
            if t + h * HOUR in stage and (window is None or t + h * HOUR <= window[1])
        }
        if not targets:
            continue

        lag1 = stage[t - HOUR]
        # Round conversion noise so strict gate boundaries stay strict.
        velocity = round((current - lag1) * 1000.0, 9)
        trend = round((current - stage[t - 3 * HOUR]) * 1000.0, 9)
        lag2 = stage.get(t - 2 * HOUR)
        previous = None if lag2 is None else round((lag1 - lag2) * 1000.0, 9)
        precip = rain.get(t)
        rain_origins += precip is not None
        wet_origins += precip is not None and precip >= 20.0
        forecasts = (
            (0.0, 0.0, 0.0),
            m07.forecast(velocity, trend, telemetry_age_hours=0.0).delta_mm,
            m08.forecast(
                velocity, trend, telemetry_age_hours=0.0, previous_dH_1h_mm=previous,
                precip_3h_mm=precip, regime=regime,
            ).delta_mm,
        )
        # Identify observed turning points for scoring only.
        rollover = velocity > 0.0 and 1 in targets and targets[1] <= current
        for model, deltas in zip(MODELS, forecasts):
            for h, target in targets.items():
                error = abs(deltas[h - 1] - (target - current) * 1000.0)
                errors[model][h].append(error)
                if rollover:
                    crest_errors[model][h].append(error)
    return errors, crest_errors, rain_origins, wet_origins


def summarize(errors, crest_errors):
    return {
        model: {
            f"+{h}h": {
                "n": len(values),
                "mae_mm": sum(values) / len(values) if values else None,
                "rollover_n": len(crest),
                "rollover_mae_mm": sum(crest) / len(crest) if crest else None,
            }
            for h in HORIZONS
            for values, crest in [(errors[model][h], crest_errors[model][h])]
        }
        for model in MODELS
    }


def print_table(label, metrics):
    print(f"\n### {label}\n")
    print("| Model | Horizon | N | MAE (mm) | Roll-over N | Roll-over MAE (mm) |")
    print("|---|---:|---:|---:|---:|---:|")
    for model, horizons in metrics.items():
        for horizon, row in horizons.items():
            mae, crest = (
                "Unavailable" if row[key] is None else f"{row[key]:.3f}"
                for key in ("mae_mm", "rollover_mae_mm")
            )
            print(f"| {model} | {horizon} | {row['n']} | {mae} | {row['rollover_n']} | {crest} |")


def empty_errors():
    return tuple({model: {h: [] for h in HORIZONS} for model in MODELS} for _ in range(2))


def print_basin_table(basins):
    print("\n### Four-basin comparison across available station archives\n")
    print("| Basin | Model | Horizon | N | MAE (mm) | Roll-over N | Roll-over MAE (mm) |")
    print("|---|---|---:|---:|---:|---:|---:|")
    for basin, metrics in basins.items():
        for model, horizons in metrics.items():
            for horizon, row in horizons.items():
                mae, crest = (
                    "Unavailable" if row[key] is None else f"{row[key]:.3f}"
                    for key in ("mae_mm", "rollover_mae_mm")
                )
                print(f"| {basin} | {model} | {horizon} | {row['n']} | {mae} | {row['rollover_n']} | {crest} |")


def main():
    stages, rainfall, sources = discover(ROOT)
    stations = {}
    pooled = empty_errors()
    basin_errors = {basin: empty_errors() for basin in dict.fromkeys(b for b, _ in STATIONS.values())}
    cohorts = {}
    for name, (basin, regime) in STATIONS.items():
        stage = unique_values(stages[name])
        rain = unique_values(rainfall[name])
        errors, crest_errors, rain_origins, wet_origins = evaluate(stage, rain, regime)
        metrics = summarize(errors, crest_errors)
        has_pairs = any(row["n"] for row in metrics["M01"].values())
        stations[name] = {
            "basin": basin,
            "regime": regime,
            "stage_samples": len(stage),
            "first_sample_ist": min(stage).isoformat(sep=" ") if stage else None,
            "last_sample_ist": max(stage).isoformat(sep=" ") if stage else None,
            "conflicting_stage_timestamps": len(stages[name]) - len(stage),
            "origins_with_rainfall": rain_origins,
            "origins_with_wet_gate_rainfall": wet_origins,
            "sources": sorted(sources[name]),
            "metrics": metrics,
        }
        if has_pairs:
            print_table(f"{basin} / {name}", metrics)
        else:
            print(f"- {basin} / {name} has no eligible observation pairs.")
        if name == "Vishnupuri Barrage":
            for label, (start, end) in VISHNUPURI_COHORTS.items():
                window = (datetime.fromisoformat(start), datetime.fromisoformat(end))
                cohort_errors, cohort_crest, rain_count, wet_count = evaluate(stage, rain, regime, window=window)
                cohorts[label] = {
                    "start_ist": start,
                    "end_ist": end,
                    "origins_with_rainfall": rain_count,
                    "origins_with_wet_gate_rainfall": wet_count,
                    "metrics": summarize(cohort_errors, cohort_crest),
                }
                print_table(f"{name} / {label} ({start} through {end} IST)", cohorts[label]["metrics"])
        for overall, basin_pool, station_errors in zip(pooled, basin_errors[basin], (errors, crest_errors)):
            for model in MODELS:
                for h in HORIZONS:
                    overall[model][h].extend(station_errors[model][h])
                    basin_pool[model][h].extend(station_errors[model][h])
    result = {
        "settings": {
            "rollover_definition": "H(t-1) < H(t) and H(t+1) <= H(t), used for scoring only",
            "telemetry_age_hours": 0.0,
            "rainfall_availability": "Three complete consecutive hourly bins ending by the origin, or a supplied trailing 3h accumulation",
            "reservoir_discharge_available": False,
        },
        "stations": stations,
        "vishnupuri_cohorts": cohorts,
        "basins": {basin: summarize(*pools) for basin, pools in basin_errors.items()},
        "pooled": summarize(*pooled),
    }
    print_basin_table(result["basins"])
    print_table("Pooled across available stations", result["pooled"])
    output = ROOT / "river_forecasting/outputs/m08_benchmark_results.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
