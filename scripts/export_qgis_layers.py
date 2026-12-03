"""Export QGIS-ready GeoJSON and CSV layers from ui/research_data.json."""

from __future__ import annotations

import csv
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_JSON = REPO_ROOT / "ui" / "research_data.json"
OUT_DIR = REPO_ROOT / "qgis_exports"

STATION_COORDS = {
    "Vishnupuri Barrage": ("ST01_VISHNUPURI", 19.12694, 77.28083),
    "Shivade": ("ST02_SHIVADE", 17.34000, 74.16000),
    "Shigaon": ("ST03_SHIGAON", 16.95000, 74.38000),
    "Ankali Bridge": ("ST04_ANKALI", 16.82000, 74.63000),
    "Suki Dam": ("ST05_SUKI", 21.31000, 75.92000),
    "Gosekhurd Dam": ("ST06_GOSEKHURD", 20.87000, 79.61000),
    "Pauni Bridge": ("ST07_PAUNI", 20.79000, 79.63000),
}


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    data = json.loads(DATA_JSON.read_text(encoding="utf-8"))
    stations = data["stations"]

    features = []
    csv_rows = []
    lats = []
    lons = []

    for name, st in stations.items():
        station_id, lat, lon = STATION_COORDS[name]
        regime_raw = st["regime"]
        regime = "Reservoir" if regime_raw == "RESERVOIR" else "Alluvial"
        gamma_mode = "Reservoir Lock (gamma = 0.00)" if regime == "Reservoir" else "Alluvial Gate (gamma = 0.65 / 0.30)"

        lats.append(lat)
        lons.append(lon)

        features.append({
            "type": "Feature",
            "geometry": {"type": "Point", "coordinates": [lon, lat]},
            "properties": {
                "station_id": station_id,
                "name": name,
                "basin": st["basin"],
                "regime": regime,
                "gamma_mode": gamma_mode,
                "lat": lat,
                "lon": lon,
            },
        })
        csv_rows.append({
            "station_id": station_id,
            "name": name,
            "basin": st["basin"],
            "regime": regime,
            "lat": lat,
            "lon": lon,
        })

    stations_geojson = OUT_DIR / "hydronexus_stations.geojson"
    stations_geojson.write_text(
        json.dumps({
            "type": "FeatureCollection",
            "name": "hydronexus_stations",
            "crs": {"type": "name", "properties": {"name": "urn:ogc:def:crs:OGC:1.3:CRS84"}},
            "features": features,
        }, indent=2),
        encoding="utf-8",
    )

    stations_csv = OUT_DIR / "hydronexus_stations.csv"
    with open(stations_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["station_id", "name", "basin", "regime", "lat", "lon"])
        writer.writeheader()
        writer.writerows(csv_rows)

    pad = 0.6
    min_lon, max_lon = round(min(lons) - pad, 5), round(max(lons) + pad, 5)
    min_lat, max_lat = round(min(lats) - pad, 5), round(max(lats) + pad, 5)
    bbox_geojson = OUT_DIR / "study_region_bbox.geojson"
    bbox_geojson.write_text(
        json.dumps({
            "type": "FeatureCollection",
            "name": "study_region_bbox",
            "crs": {"type": "name", "properties": {"name": "urn:ogc:def:crs:OGC:1.3:CRS84"}},
            "features": [{
                "type": "Feature",
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[
                        [min_lon, min_lat],
                        [max_lon, min_lat],
                        [max_lon, max_lat],
                        [min_lon, max_lat],
                        [min_lon, min_lat],
                    ]],
                },
                "properties": {
                    "name": "Maharashtra Study Region (+0.6 deg buffer)",
                    "min_lon": min_lon,
                    "max_lon": max_lon,
                    "min_lat": min_lat,
                    "max_lat": max_lat,
                },
            }],
        }, indent=2),
        encoding="utf-8",
    )

    print("Exported QGIS layers:")
    print(f"  - {stations_geojson}")
    print(f"  - {stations_csv}")
    print(f"  - {bbox_geojson}")
    print(f"\nPadded BBOX (EPSG:4326): lon=[{min_lon}, {max_lon}], lat=[{min_lat}, {max_lat}]")
    print("\nStations:")
    for r in csv_rows:
        print(f"  {r['station_id']:16s} | {r['name']:20s} | {r['basin']:10s} | {r['regime']:9s} | lat={r['lat']:.5f}, lon={r['lon']:.5f}")


if __name__ == "__main__":
    main()
