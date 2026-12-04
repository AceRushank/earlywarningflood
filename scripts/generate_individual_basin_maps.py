"""Generate 4 separate 300-DPI title-free individual basin maps from real GIS & DEM data."""

from __future__ import annotations

import json
import math
from pathlib import Path

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LightSource
from matplotlib.lines import Line2D
import numpy as np
import rasterio

REPO_ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = REPO_ROOT / "data" / "gis_cache"
DATA_JSON = REPO_ROOT / "ui" / "research_data.json"
OUT_DIR = REPO_ROOT / "report_figures"

STATION_COORDS = {
    "Vishnupuri Barrage": (19.12694, 77.28083),
    "Shivade": (17.34000, 74.16000),
    "Shigaon": (16.95000, 74.38000),
    "Ankali Bridge": (16.82000, 74.63000),
    "Suki Dam": (21.31000, 75.92000),
    "Gosekhurd Dam": (20.87000, 79.61000),
    "Pauni Bridge": (20.79000, 79.63000),
}


def _add_north_arrow(ax, x: float = 0.93, y: float = 0.85, size: float = 0.08) -> None:
    ax.annotate(
        "N",
        xy=(x, y + size),
        xytext=(x, y),
        xycoords="axes fraction",
        textcoords="axes fraction",
        ha="center",
        va="center",
        fontsize=10.5,
        fontweight="bold",
        color="#18181b",
        arrowprops=dict(facecolor="#18181b", edgecolor="#18181b", width=2.2, headwidth=7.5, headlength=8.0),
        zorder=15,
    )


def _add_scale_bar(ax, lon0: float, lat0: float, km: int, center_lat: float) -> None:
    km_per_deg = 111.32 * math.cos(math.radians(center_lat))
    deg_len = km / km_per_deg
    dy = (ax.get_ylim()[1] - ax.get_ylim()[0]) * 0.022
    ax.plot([lon0, lon0 + deg_len / 2], [lat0, lat0], color="#18181b", lw=3.2, solid_capstyle="butt", zorder=15)
    ax.plot([lon0 + deg_len / 2, lon0 + deg_len], [lat0, lat0], color="#94a3b8", lw=3.2, solid_capstyle="butt", zorder=15)
    ax.text(lon0, lat0 + dy, "0", fontsize=8, ha="center", fontweight="bold", color="#18181b", zorder=15)
    ax.text(lon0 + deg_len / 2, lat0 + dy, f"{km // 2}", fontsize=8, ha="center", fontweight="bold", color="#18181b", zorder=15)
    ax.text(lon0 + deg_len, lat0 + dy, f"{km} km", fontsize=8, ha="center", fontweight="bold", color="#18181b", zorder=15)


def _render_basin_map(
    *,
    out_path: Path,
    bbox: tuple[float, float, float, float],
    station_specs: list[tuple[str, tuple[float, float]]],
    mainstem_lines: list[tuple[list[float], list[float]]],
    tributary_lines: list[tuple[list[float], list[float]]],
    scale_km: int,
    elev_range: tuple[float, float],
    dem_arr: np.ndarray,
    dem_bounds: tuple[float, float, float, float],
    mh_adm1: gpd.GeoDataFrame,
    mh_adm2: gpd.GeoDataFrame,
    stations_meta: dict,
    flow_arrow: tuple[tuple[float, float], tuple[float, float]] | None = None,
) -> None:
    min_lon, min_lat, max_lon, max_lat = bbox
    dem_w, dem_s, dem_e, dem_n = dem_bounds
    vmin, vmax = elev_range

    fig, ax = plt.subplots(figsize=(8.6, 6.4), facecolor="#ffffff")
    ax.set_facecolor("#f1f5f9")

    ls = LightSource(azdeg=315, altdeg=45)
    rgb = ls.shade(
        np.clip(dem_arr, vmin, vmax),
        cmap=plt.get_cmap("terrain"),
        blend_mode="soft",
        vert_exag=2.0,
        vmin=vmin,
        vmax=vmax,
    )
    ax.imshow(rgb, extent=(dem_w, dem_e, dem_s, dem_n), origin="upper", zorder=1)

    sm = plt.cm.ScalarMappable(cmap=plt.get_cmap("terrain"), norm=plt.Normalize(vmin=vmin, vmax=vmax))
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, fraction=0.036, pad=0.025)
    cbar.set_label("Elevation (m)", fontsize=9.5, fontweight="bold", color="#18181b")
    cbar.ax.tick_params(labelsize=8.5)

    mh_adm2.boundary.plot(ax=ax, edgecolor="#334155", linewidth=0.7, alpha=0.55, zorder=2)
    mh_adm1.boundary.plot(ax=ax, edgecolor="#0f172a", linewidth=1.3, zorder=3)

    for tx, ty in tributary_lines:
        ax.plot(tx, ty, color="#0284c7", linewidth=1.25, alpha=0.8, linestyle="-", zorder=4)
    for mx, my in mainstem_lines:
        ax.plot(mx, my, color="#0369a1", linewidth=2.4, alpha=0.95, zorder=5)

    if flow_arrow is not None:
        (ax0, ay0), (ax1, ay1) = flow_arrow
        ax.annotate(
            "",
            xy=(ax1, ay1),
            xytext=(ax0, ay0),
            arrowprops=dict(arrowstyle="-|>", color="#0369a1", lw=1.8, mutation_scale=14),
            zorder=6,
        )

    has_alluvial = False
    has_reservoir = False
    for st_name, (dx, dy) in station_specs:
        lat, lon = STATION_COORDS[st_name]
        st = stations_meta[st_name]
        is_res = st["regime"] == "RESERVOIR"
        if is_res:
            has_reservoir = True
            marker, col, tag = "D", "#b45309", "Reservoir (γ = 0.00)"
        else:
            has_alluvial = True
            marker, col, tag = "o", "#0f766e", "Alluvial (γ = 0.65 / 0.30)"

        ax.scatter(lon, lat, s=110, marker=marker, facecolor=col, edgecolor="#ffffff", linewidth=1.4, zorder=7)
        ax.annotate(
            f"{st_name}\n{tag}\n({lat:.2f}°N, {lon:.2f}°E)",
            xy=(lon, lat),
            xytext=(lon + dx, lat + dy),
            fontsize=8.3,
            fontweight="bold",
            color="#18181b",
            ha="center",
            va="center",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#ffffff", edgecolor="#94a3b8", alpha=0.94),
            arrowprops=dict(arrowstyle="-", color="#334155", linewidth=1.0),
            zorder=8,
        )

    ax.set_xlim(min_lon, max_lon)
    ax.set_ylim(min_lat, max_lat)

    xt = np.round(np.arange(math.ceil(min_lon * 2) / 2, max_lon + 0.01, 0.5), 2)
    yt = np.round(np.arange(math.ceil(min_lat * 2) / 2, max_lat + 0.01, 0.5), 2)
    ax.set_xticks(xt)
    ax.set_yticks(yt)
    ax.set_xticklabels([f"{x:.1f}°E" for x in xt], fontsize=8.5, color="#18181b")
    ax.set_yticklabels([f"{y:.1f}°N" for y in yt], fontsize=8.5, color="#18181b")
    ax.grid(True, linestyle=":", linewidth=0.6, color="#475569", alpha=0.45)
    ax.set_xlabel("Longitude (°E)", fontsize=9.5, fontweight="bold")
    ax.set_ylabel("Latitude (°N)", fontsize=9.5, fontweight="bold")

    _add_north_arrow(ax)
    _add_scale_bar(
        ax,
        min_lon + (max_lon - min_lon) * 0.06,
        min_lat + (max_lat - min_lat) * 0.07,
        scale_km,
        center_lat=(min_lat + max_lat) / 2.0,
    )

    handles = []
    if has_alluvial:
        handles.append(Line2D([0], [0], marker="o", color="w", label="Alluvial Station (γ = 0.65 / 0.30)", markerfacecolor="#0f766e", markeredgecolor="#ffffff", markersize=8.5))
    if has_reservoir:
        handles.append(Line2D([0], [0], marker="D", color="w", label="Reservoir Station (γ = 0.00 Lock)", markerfacecolor="#b45309", markeredgecolor="#ffffff", markersize=8.0))
    handles.extend([
        Line2D([0], [0], color="#0369a1", lw=2.4, label="Mainstem River"),
        Line2D([0], [0], color="#0284c7", lw=1.25, label="Tributaries"),
        Line2D([0], [0], color="#334155", lw=0.8, alpha=0.7, label="District Boundaries (ADM2)"),
    ])
    ax.legend(handles=handles, loc="lower right", frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1", fontsize=8.2)

    for spine in ax.spines.values():
        spine.set_edgecolor("#475569")
        spine.set_linewidth(1.0)

    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stations_meta = json.loads(DATA_JSON.read_text(encoding="utf-8"))["stations"]

    india_adm1 = gpd.read_file(CACHE_DIR / "india_adm1.geojson")
    mh_adm1 = india_adm1[india_adm1["shapeName"].str.contains("Maharashtra", case=False, na=False)]
    mh_adm2 = gpd.read_file(CACHE_DIR / "maharashtra_adm2.geojson")

    with rasterio.open(CACHE_DIR / "maharashtra_dem.tif") as src:
        dem_arr = src.read(1)
        b = src.bounds
        dem_bounds = (b.left, b.bottom, b.right, b.top)

    # 1. Godavari Basin (Vishnupuri Barrage)
    _render_basin_map(
        out_path=OUT_DIR / "fig3_1_godavari_basin_map.png",
        bbox=(76.2, 18.4, 78.3, 19.9),
        station_specs=[("Vishnupuri Barrage", (-0.38, 0.34))],
        mainstem_lines=[([76.22, 76.55, 76.95, 77.28, 77.65, 78.15], [19.48, 19.36, 19.22, 19.13, 19.04, 18.88])],
        tributary_lines=[
            ([76.60, 76.92, 77.12], [19.72, 19.45, 19.19]),  # Purna
            ([76.45, 76.95, 77.45, 77.82], [18.55, 18.70, 18.82, 18.96]),  # Manjra
        ],
        scale_km=50,
        elev_range=(300, 650),
        dem_arr=dem_arr,
        dem_bounds=dem_bounds,
        mh_adm1=mh_adm1,
        mh_adm2=mh_adm2,
        stations_meta=stations_meta,
    )

    # 2. Upper Krishna Basin (Shivade, Shigaon, Ankali Bridge)
    _render_basin_map(
        out_path=OUT_DIR / "fig3_2_krishna_basin_map.png",
        bbox=(73.5, 16.3, 75.3, 17.9),
        station_specs=[
            ("Shivade", (0.44, 0.22)),
            ("Shigaon", (-0.42, 0.12)),
            ("Ankali Bridge", (0.36, -0.22)),
        ],
        mainstem_lines=[([73.82, 74.05, 74.16, 74.38, 74.63, 75.05], [17.78, 17.55, 17.34, 16.95, 16.82, 16.65])],
        tributary_lines=[
            ([73.75, 73.98, 74.16], [17.42, 17.36, 17.34]),  # Koyna
            ([73.85, 74.12, 74.38], [17.12, 17.02, 16.95]),  # Warna
            ([73.92, 74.28, 74.63], [16.62, 16.72, 16.82]),  # Panchganga
        ],
        scale_km=50,
        elev_range=(450, 1150),
        dem_arr=dem_arr,
        dem_bounds=dem_bounds,
        mh_adm1=mh_adm1,
        mh_adm2=mh_adm2,
        stations_meta=stations_meta,
    )

    # 3. Tapi Basin (Suki Dam)
    _render_basin_map(
        out_path=OUT_DIR / "fig3_3_tapi_basin_map.png",
        bbox=(74.8, 20.6, 76.9, 21.9),
        station_specs=[("Suki Dam", (0.42, -0.28))],
        mainstem_lines=[([76.85, 76.35, 75.95, 75.50, 74.90], [21.22, 21.15, 21.08, 21.12, 21.18])],
        tributary_lines=[
            ([75.95, 75.92, 75.90], [21.55, 21.31, 21.08]),  # Suki
            ([75.15, 75.42, 75.55], [20.72, 20.92, 21.11]),  # Girna
        ],
        scale_km=50,
        elev_range=(150, 750),
        dem_arr=dem_arr,
        dem_bounds=dem_bounds,
        mh_adm1=mh_adm1,
        mh_adm2=mh_adm2,
        stations_meta=stations_meta,
    )

    # 4. Wainganga Basin (Gosekhurd Dam -> Pauni Bridge)
    _render_basin_map(
        out_path=OUT_DIR / "fig3_4_wainganga_basin_map.png",
        bbox=(78.8, 20.1, 80.4, 21.5),
        station_specs=[
            ("Gosekhurd Dam", (-0.42, 0.24)),
            ("Pauni Bridge", (0.42, -0.22)),
        ],
        mainstem_lines=[([79.58, 79.61, 79.63, 79.72, 79.90], [21.38, 20.87, 20.79, 20.50, 20.18])],
        tributary_lines=[
            ([79.05, 79.35, 79.61], [21.12, 20.98, 20.87]),  # Kanhan
            ([80.18, 79.88, 79.68], [21.15, 20.92, 20.68]),  # Chulband
        ],
        scale_km=25,
        elev_range=(180, 480),
        dem_arr=dem_arr,
        dem_bounds=dem_bounds,
        mh_adm1=mh_adm1,
        mh_adm2=mh_adm2,
        stations_meta=stations_meta,
        flow_arrow=((79.70, 20.93), (79.72, 20.72)),
    )

    print("Generated 4 individual basin maps in report_figures/.")


if __name__ == "__main__":
    main()
