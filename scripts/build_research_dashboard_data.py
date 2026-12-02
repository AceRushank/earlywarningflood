"""Build the static HydroNexus research and simulation bundle."""

import csv
from collections import defaultdict
from datetime import datetime, timedelta
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from river_forecasting.src.crest_m08 import CrestM07Forecaster, CrestM08Forecaster

BENCHMARK = ROOT / "river_forecasting/outputs/m08_benchmark_results.json"
POSTER = ROOT / "data/historical/comprehensive_model_comparison_results.json"
OUTPUT = ROOT / "ui/research_data.json"
THRESHOLDS = {
    "Vishnupuri Barrage": {"Warning": 353.0, "Danger": 354.0, "FRL": 355.0},
    "Suki Dam": {"FRL": 372.0},
}
SCENARIOS = {
    "Tranquil Pool": (-300, 1, 1, 1, None, 0.5),
    "Rising Surge (+45 mm/h)": (0, 22, 32, 45, None, 0.5),
    "Peak Roll-Over (-12 mm/h²)": (450, 48, 38, 26, None, 0.5),
    "Wet Catchment (P3h=28mm)": (-175, 3, 4, 6, 28, 0.5),
    "Regulated Reservoir Lock": (120, 22, 32, 45, None, 0.5),
    "Stale Telemetry Fault (>3h)": (0, 22, 32, 45, None, 3.5),
}


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def frame(history, rain, regime, age):
    stage = history[-1]
    velocity = stage - history[-2]
    previous = history[-2] - history[-3]
    trend = stage - history[-4]
    m07 = CrestM07Forecaster().forecast(velocity, trend, telemetry_age_hours=age)
    m08 = CrestM08Forecaster().forecast(
        velocity, trend, previous_dH_1h_mm=previous, precip_3h_mm=rain,
        regime=regime, telemetry_age_hours=age,
    )
    return {
        "stage_m": stage / 1000, "history_m": [value / 1000 for value in history],
        "dH_1h": velocity, "dH_3h": trend, "d2H": velocity - previous,
        "precip_3h": rain, "gamma": m08.gamma, "status": m08.status,
        "telemetry_age_hours": age,
        "predictions_m": {
            name: [(stage + delta) / 1000 for delta in deltas] if m08.status != "STALE" else None
            for name, deltas in {"M01": (0, 0, 0), "CREST-M07": m07.delta_mm, "CREST-M08": m08.delta_mm}.items()
        },
    }


def telemetry_audit(name):
    path = ROOT / "data/telemetry" / (name.lower().replace(" ", "_") + ".csv")
    if not path.is_file():
        return {"source": None, "max_hourly_jump_m": None}
    stages = defaultdict(set)
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            stages[datetime.fromisoformat(row["timestamp"])].add(float(row["stage_m"]))
    unique = {t: min(values) for t, values in stages.items() if len(values) == 1}
    jumps = [abs(stage - unique[t - timedelta(hours=1)]) for t, stage in unique.items()
             if t - timedelta(hours=1) in unique]
    return {
        "source": path.relative_to(ROOT).as_posix(),
        "max_hourly_jump_m": round(max(jumps), 3) if jumps else None,
        "latest_stage_m": unique[max(unique)] if unique else None,
    }


def build():
    benchmark = load_json(BENCHMARK)
    stations = {}
    for name, source in benchmark["stations"].items():
        thresholds = THRESHOLDS.get(name, {})
        audit = telemetry_audit(name)
        reference = 353.85 if name == "Vishnupuri Barrage" else thresholds.get("FRL", audit.get("latest_stage_m") or 200) - 0.25
        scenarios = {}
        for label, (offset, v1, v2, v3, rain, age) in SCENARIOS.items():
            end = round(reference * 1000) + offset
            history = [end - v3 - v2 - v1 - k for k in reversed(range(9))]
            history += [end - v3 - v2, end - v3, end]
            scenarios[label] = frame(history, rain, source["regime"], age)
        stations[name] = {
            "basin": source["basin"], "regime": source["regime"],
            "reach": "Barrage" if name == "Vishnupuri Barrage" else (
                "Regulated reservoir" if source["regime"] == "RESERVOIR" else "Alluvial mainstem"),
            "thresholds_m_msl": thresholds, "scenarios": scenarios, "telemetry_audit": audit,
        }

    # Synthetic stage trajectory in integer millimeters. Future values are used
    # only to score residuals after model forecasts have been computed.
    velocities = [1] * 8 + [6, 9, 13, 19, 27, 34, 45, 52, 58, 62, 57, 51, 39, 27, 14, 5, 1, -3]
    velocities += [-8, -14, -20, -23, -25, -23, -22, -19, -17, -14, -12, -10, -8, -6, -5, -4, -3, -2, -1, 0, 0, 0]
    stages = [353400] * 11
    for velocity in velocities:
        stages.append(stages[-1] + velocity)
    frames = []
    for hour in range(48):
        index = hour + 11
        row = frame(stages[index - 11:index + 1], 28 if 8 <= hour <= 16 else None, "ALLUVIAL", 0)
        actual = [stages[index + h] / 1000 if hour + h < 48 else None for h in (1, 2, 3)]
        row.update(hour=hour, actual_m=actual, residual_mm={
            model: [round((value - target) * 1000, 6) if target is not None else None
                    for value, target in zip(predictions, actual)]
            for model, predictions in row["predictions_m"].items()
        })
        frames.append(row)
    return {
        "benchmark": benchmark,
        "poster": load_json(POSTER)["evaluations"],
        "stations": stations,
        "replay": {"kind": "Synthetic demonstration", "events": {"Surge Onset": 8, "Peak Crest": 24, "Recession": 31}, "frames": frames},
    }


if __name__ == "__main__":
    OUTPUT.write_text(json.dumps(build(), indent=2, ensure_ascii=True, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Built {OUTPUT.relative_to(ROOT)}")
