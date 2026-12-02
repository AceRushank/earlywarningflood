"""Build the static HydroNexus historical research bundle."""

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
    from evaluate_m08_vs_m07 import discover, unique_values
    stages, rainfall, sources = discover(ROOT)
    benchmark = load_json(BENCHMARK)
    stations = {}
    for name, source in benchmark["stations"].items():
        measured = unique_values(stages[name])
        rain = unique_values(rainfall[name])
        hour = timedelta(hours=1)
        candidates = []
        for t in sorted(measured):
            times = [t + i * hour for i in range(-11, 48)]
            if all(time in measured for time in times):
                values = [measured[time] for time in times[11:]]
                context = [measured[time] for time in times]
                if any(abs(b-a) > 1.5 for a,b in zip(context, context[1:])):
                    continue
                peak = max(range(48), key=values.__getitem__)
                if 4 <= peak <= 43 and values[peak] > values[0] and values[peak] > values[-1]:
                    candidates.append((max(values) - min(values), t))
        if not candidates:
            raise ValueError(f"No complete measured 48-hour crest event for {name}")
        _, start = max(candidates)
        frames = []
        for i in range(48):
            t = start + i * hour
            history = [measured[t + j * hour] * 1000 for j in range(-11, 1)]
            item = frame(history, rain.get(t), source["regime"], 0)
            actual = [measured.get(t + h * hour) if i+h < 48 else None for h in (1,2,3)]
            item.update(hour=i, timestamp=t.isoformat(sep=" "), actual_m=actual,
                        residual_mm={model: [(v-target)*1000 if target is not None else None
                                            for v,target in zip(predictions,actual)]
                                     for model,predictions in item["predictions_m"].items()})
            frames.append(item)
        peak = max(range(48), key=lambda i: frames[i]["stage_m"])
        surge = max(range(peak+1), key=lambda i: frames[i]["dH_1h"])
        scenarios = {
            "Peak Surge": frames[surge],
            "Crest Roll-Over": frames[min(47,peak+1)],
            "Tranquil Baseflow": min(frames,key=lambda x:abs(x["dH_1h"])),
        }
        origin = frames[surge]
        stale = frame([v * 1000 for v in origin["history_m"]], origin["precip_3h"], source["regime"], 4.2)
        stale.update(timestamp=origin["timestamp"], actual_m=origin["actual_m"])
        scenarios["Stale Telemetry Fault (>3h)"] = stale
        wet = [item for item in frames if item["precip_3h"] is not None and item["precip_3h"] >= 20]
        if wet:
            scenarios["Wet Catchment Event"] = max(wet,key=lambda x:x["precip_3h"])
        if source["regime"] == "RESERVOIR":
            scenarios["Regulated Reservoir Lock"] = frames[surge]
        stations[name] = {
            "basin":source["basin"], "regime":source["regime"], "reach":source["regime"],
            "thresholds_m_msl":THRESHOLDS.get(name,{}), "telemetry_audit":telemetry_audit(name),
            "scenarios":scenarios, "replay":{"kind":"Historical event replay",
            "events":{"Surge Onset":surge,"Peak Crest":peak,"Recession":min(47,peak+4)},
            "frames":frames}, "sources":sorted(sources[name]),
        }
    return {"benchmark":benchmark,"poster":load_json(POSTER)["evaluations"],
            "stations":stations,"replay":stations["Vishnupuri Barrage"]["replay"]}


if __name__ == "__main__":
    OUTPUT.write_text(json.dumps(build(), indent=2, ensure_ascii=True, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Built {OUTPUT.relative_to(ROOT)}")
