"""Live ISRO MOSDAC + NWDP telemetry feed builder for HydroNexus Command Center."""

from __future__ import annotations

import csv
import json
import math
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests

REPO_ROOT = Path(__file__).resolve().parent.parent
CACHE_PATH = REPO_ROOT / "data" / "live_mosdac_cache.json"
RESEARCH_JSON = REPO_ROOT / "ui" / "research_data.json"
TELEMETRY_DIR = REPO_ROOT / "data" / "telemetry"
IST = timezone(timedelta(hours=5, minutes=30))

STATION_META = [
    ("Vishnupuri Barrage", "Vishnupuri", 19.12694, 77.28083, None),
    ("Shivade", "Shivade", 17.3400, 74.1600, "shivade.csv"),
    ("Shigaon", "Shigaon", 16.9500, 74.3800, "shigaon.csv"),
    ("Ankali Bridge", "Ankali", 16.8200, 74.6300, "ankali_bridge.csv"),
    ("Suki Dam", "Suki", 21.3100, 75.9200, "suki_dam.csv"),
    ("Gosekhurd Dam", "Gosekhurd", 20.8700, 79.6100, "gosekhurd_dam.csv"),
    ("Pauni Bridge", "Pauni", 20.7900, 79.6300, "pauni_bridge.csv"),
]


def _poll_mosdac_catalog(now_ist: datetime) -> Dict[str, Any]:
    """Query MOSDAC OpenSearch for today's INSAT-3DS HEM V01R00 granules."""
    day_str = now_ist.astimezone(timezone.utc).strftime("%Y-%m-%d")
    try:
        resp = requests.get(
            "https://mosdac.gov.in/apios/datasets.json",
            params={
                "datasetId": "3SIMG_L2B_HEM",
                "startTime": day_str,
                "endTime": day_str,
                "startIndex": 1,
                "count": 10,
            },
            timeout=5,
        )
        if resp.status_code == 200:
            entries = resp.json().get("entries", [])
            valid = [e.get("identifier", "") for e in entries if "_V01R00.h5" in e.get("identifier", "")]
            if valid:
                return {"connected": True, "granule": valid[-1]}
            return {"connected": True, "granule": "No V01R00 granule yet for current UTC day"}
    except Exception:
        pass
    return {"connected": False, "granule": "Offline / cached fallback"}


def _poll_station_rain(points: List[tuple]) -> Optional[Dict[str, Dict[str, float]]]:
    """Batch-fetch current hourly and 24h cumulative rainfall from Open-Meteo."""
    try:
        lats = ",".join(str(p[2]) for p in points)
        lons = ",".join(str(p[3]) for p in points)
        resp = requests.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": lats,
                "longitude": lons,
                "hourly": "precipitation",
                "past_days": 1,
                "forecast_days": 1,
                "timezone": "Asia/Kolkata",
            },
            timeout=6,
        )
        if resp.status_code != 200:
            return None
        payload = resp.json()
        items = payload if isinstance(payload, list) else [payload]
        out: Dict[str, Dict[str, float]] = {}
        for (full_name, *_), item in zip(points, items):
            precip = [float(v) if v is not None else 0.0 for v in item.get("hourly", {}).get("precipitation", [])]
            curr = precip[-25] if len(precip) >= 25 else (precip[-1] if precip else 0.0)
            cum24 = sum(precip[-24:]) if precip else 0.0
            out[full_name] = {"rain_mm_hr": round(curr, 2), "rain_24h_mm": round(cum24, 2)}
        return out
    except Exception:
        return None


def _latest_csv_reading(csv_name: Optional[str]) -> Optional[tuple[str, float, float, float]]:
    if not csv_name:
        return None
    path = TELEMETRY_DIR / csv_name
    if not path.exists():
        return None
    rows: List[tuple[str, float]] = []
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            try:
                rows.append((r["timestamp"], float(r["stage_m"])))
            except (KeyError, ValueError):
                continue
    if len(rows) < 4:
        return None
    ts, s0 = rows[-1]
    _, s1 = rows[-2]
    _, s3 = rows[-4]
    return ts, s0, (s0 - s1) * 1000.0, (s0 - s3) * 1000.0


def format_age(hours: float) -> str:
    if hours > 48.0:
        days = int(hours // 24)
        rem_h = int(round(hours % 24))
        return f"{days}d {rem_h}h (Archive)"
    return f"{hours:.1f}h"


def _refresh_nwdp_telemetry() -> bool:
    """Invoke fetch_nwdp_stations.py with a 15s timeout to pull fresh NWDP river stages."""
    script = REPO_ROOT / "scripts" / "fetch_nwdp_stations.py"
    if not script.exists():
        return False
    try:
        res = subprocess.run(
            [sys.executable, str(script)],
            cwd=str(REPO_ROOT),
            timeout=15,
            capture_output=True,
            text=True,
        )
        return res.returncode == 0
    except Exception:
        return False


def build_live_mosdac_payload(force_refresh: bool = False) -> Dict[str, Any]:
    """Return live or gracefully cached MOSDAC + 7-station operational payload."""
    now_ist = datetime.now(IST)
    if not force_refresh and CACHE_PATH.exists():
        try:
            cached = json.loads(CACHE_PATH.read_text(encoding="utf-8"))
            polled = datetime.fromisoformat(cached["polled_iso"])
            if (now_ist - polled).total_seconds() < 90:
                return cached
        except Exception:
            pass

    from river_forecasting.src.crest_m08 import CrestM08Forecaster

    nwdp_refreshed = _refresh_nwdp_telemetry() if force_refresh else False
    research = json.loads(RESEARCH_JSON.read_text(encoding="utf-8"))
    forecaster = CrestM08Forecaster()

    mosdac_info = _poll_mosdac_catalog(now_ist)
    rain_map = _poll_station_rain(STATION_META)
    is_live = bool(mosdac_info["connected"] or rain_map is not None)

    if not is_live and CACHE_PATH.exists():
        try:
            cached = json.loads(CACHE_PATH.read_text(encoding="utf-8"))
            cached["feed_status"] = "CACHED / OFFLINE"
            cached["mosdac_status"] = "OFFLINE / FALLBACK"
            return cached
        except Exception:
            pass

    stations_out: List[Dict[str, Any]] = []
    for full_name, short_name, _, _, csv_name in STATION_META:
        st = research["stations"][full_name]
        base_sc = st["scenarios"].get("Baseflow") or next(iter(st["scenarios"].values()))
        csv_obs = _latest_csv_reading(csv_name)

        if csv_obs:
            ts_str, stage_m, dh1, dh3 = csv_obs
        else:
            ts_str = base_sc["timestamp"]
            stage_m = float(base_sc["stage_m"])
            dh1 = float(base_sc.get("dH_1h", 0.0))
            dh3 = float(base_sc.get("dH_3h", 0.0))

        try:
            obs_dt = datetime.strptime(ts_str[:19], "%Y-%m-%d %H:%M:%S").replace(tzinfo=IST)
            age_h = round(max(0.0, (now_ist - obs_dt).total_seconds() / 3600.0), 1)
        except Exception:
            age_h = float(base_sc.get("telemetry_age_hours", 12.0))

        r_info = (rain_map or {}).get(full_name, {"rain_mm_hr": 0.0, "rain_24h_mm": 0.0})
        rain_3h = r_info["rain_mm_hr"] * 3.0

        fc = forecaster.forecast(
            dh1,
            dh3,
            telemetry_age_hours=age_h,
            precip_3h_mm=rain_3h,
            regime=st["regime"],
        )
        gamma_val = 0.0 if fc.gamma is None or not math.isfinite(fc.gamma) else float(fc.gamma)
        fc_m = (
            [round(stage_m + d / 1000.0, 3) for d in fc.delta_mm]
            if fc.status != "STALE"
            else None
        )

        thresholds = st.get("thresholds_m_msl", {})
        danger = thresholds.get("Danger")
        margin_mm = round((danger - stage_m) * 1000.0, 1) if danger is not None else None

        stations_out.append({
            "id": full_name,
            "short_name": short_name,
            "basin": st["basin"],
            "regime": st["regime"],
            "reach": st["reach"],
            "rain_mm_hr": r_info["rain_mm_hr"],
            "rain_24h_mm": r_info["rain_24h_mm"],
            "stage_m": round(stage_m, 3),
            "thresholds_m_msl": thresholds,
            "margin_to_danger_mm": margin_mm,
            "margin_label": f"{margin_mm:.1f} mm" if margin_mm is not None else "HO Gauge — No Statutory WL/DL",
            "timestamp_ist": ts_str,
            "telemetry_age_hours": age_h,
            "telemetry_age_label": format_age(age_h),
            "dH_1h_mm": round(dh1, 1),
            "dH_3h_mm": round(dh3, 1),
            "d2H_mm_h2": round(float(base_sc.get("d2H", 0.0)), 1),
            "gamma": round(gamma_val, 2),
            "gate_status": fc.status,
            "forecast_m": fc_m,
            "history_m": base_sc["history_m"],
        })

    max_age = max(s["telemetry_age_hours"] for s in stations_out)
    payload = {
        "feed_status": "LIVE" if is_live else "CACHED / OFFLINE",
        "mosdac_status": "CONNECTED" if mosdac_info["connected"] else "OFFLINE / FALLBACK",
        "nwdp_refreshed": nwdp_refreshed,
        "latest_mosdac_granule": mosdac_info["granule"],
        "polled_at_ist": now_ist.strftime("%Y-%m-%d %H:%M:%S IST"),
        "polled_iso": now_ist.isoformat(),
        "max_telemetry_age_hours": max_age,
        "max_telemetry_age_label": format_age(max_age),
        "explanation": (
            f"All 7 stations report telemetry age >3.0h (max {format_age(max_age)}) in the current archive/dry-season feed, "
            "so CREST-M08 automatically engages the stale-telemetry safety lock (gamma_t = 0.00) rather than extrapolating stale water levels."
            if max_age > 3.0
            else "Live gauge telemetry is within the 3.0h freshness gate; CREST-M08 active regime gating is enabled."
        ),
        "stations": stations_out,
    }

    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    CACHE_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload
