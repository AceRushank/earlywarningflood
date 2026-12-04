"""Generate 4 separate 2-panel 300-DPI Maharashtra -> Basin DEM inset maps."""

from __future__ import annotations

import json
import math
from pathlib import Path

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as patches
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


def _add_north_arrow(ax, x: float = 0.91, y: float = 0.82, size: float = 0.09) -> None:
    ax.annotate(
        "N",
        xy=(x, y + size),
        xytext=(x, y),
        xycoords="axes fraction",
        textcoords="axes fraction",
        ha="center",
        va="center",
        fontsize=9.5,
        fontweight="bold",
        color="#18181b",
        arrowprops=dict(facecolor="#18181b", edgecolor="#18181b", width=2.0, headwidth=6.5, headlength=7.0),
        zorder=15,
    )


def _add_scale_bar(ax, lon0: float, lat0: float, km: int, center_lat: float) -> None:
    km_per_deg = 111.32 * math.cos(math.radians(center_lat))
    deg_len = km / km_per_deg
    dy = (ax.get_ylim()[1] - ax.get_ylim()[0]) * 0.025
    ax.plot([lon0, lon0 + deg_len / 2], [lat0, lat0], color="#18181b", lw=3.0, solid_capstyle="butt", zorder=15)
    ax.plot([lon0 + deg_len / 2, lon0 + deg_len], [lat0, lat0], color="#94a3b8", lw=3.0, solid_capstyle="butt", zorder=15)
    ax.text(lon0, lat0 + dy, "0", fontsize=7.5, ha="center", fontweight="bold", color="#18181b", zorder=15)
    ax.text(lon0 + deg_len, lat0 + dy, f"{km} km", fontsize=7.5, ha="center", fontweight="bold", color="#18181b", zorder=15)


def _render_inset(
    *,
    out_path: Path,
    basin_label: str,
    station_offsets: list[tuple[str, tuple[float, float]]],
    elev_range: tuple[float, float],
    scale_km: int,
    dem_arr: np.ndarray,
    dem_bounds: tuple[float, float, float, float],
    mh_adm1: gpd.GeoDataFrame,
    mh_adm2: gpd.GeoDataFrame,
    stations_meta: dict,
) -> None:
    lats = [STATION_COORDS[n][0] for n, _ in station_offsets]
    lons = [STATION_COORDS[n][1] for n, _ in station_offsets]
    pad = 0.65
    s_w, s_e = min(lons) - pad, max(lons) + pad
    s_s, s_n = min(lats) - pad, max(lats) + pad

    fig = plt.figure(figsize=(10.5, 4.8), facecolor="#ffffff")
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.0, 1.38], wspace=0.16)
    ax_mh = fig.add_subplot(gs[0, 0])
    ax_main = fig.add_subplot(gs[0, 1])

    # ------------------------------------------------------------------
    # Left Panel: MAHARASHTRA
    # ------------------------------------------------------------------
    ax_mh.set_facecolor("#f8fafc")
    mh_adm2.plot(ax=ax_mh, facecolor="#f1f5f9", edgecolor="#94a3b8", linewidth=0.45, zorder=1)
    mh_adm1.boundary.plot(ax=ax_mh, edgecolor="#0f766e", linewidth=1.3, zorder=2)

    pts_gdf = gpd.GeoDataFrame(
        [{"name": n} for n, _ in station_offsets],
        geometry=gpd.points_from_xy(lons, lats),
        crs="EPSG:4326",
    )
    hit_districts = gpd.sjoin(mh_adm2, pts_gdf, how="inner", predicate="contains")
    if len(hit_districts) > 0:
        hit_districts.plot(ax=ax_mh, facecolor="#99f6e4", edgecolor="#0f766e", linewidth=0.85, alpha=0.8, zorder=2)

    ax_mh.add_patch(patches.Rectangle((s_w, s_s), s_e - s_w, s_n - s_s, fill=False, edgecolor="#0f766e", linestyle="--", linewidth=1.3, zorder=4))
    ax_mh.set_xlim(72.3, 81.2)
    ax_mh.set_ylim(15.4, 22.4)
    ax_mh.set_xticks([74, 76, 78, 80])
    ax_mh.set_yticks([16, 18, 20, 22])
    ax_mh.set_xticklabels([f"{x}°E" for x in (74, 76, 78, 80)], fontsize=8)
    ax_mh.set_yticklabels([f"{y}°N" for y in (16, 18, 20, 22)], fontsize=8)
    ax_mh.grid(True, linestyle=":", lw=0.5, color="#cbd5e1")
    ax_mh.text(0.04, 0.92, "MAHARASHTRA", transform=ax_mh.transAxes, fontsize=9, fontweight="bold", color="#18181b", bbox=dict(facecolor="#ffffff", edgecolor="#cbd5e1", pad=2.5), zorder=6)
    _add_north_arrow(ax_mh, 0.91, 0.80, size=0.09)
    _add_scale_bar(ax_mh, 72.7, 15.85, 100, center_lat=19.0)

    # ------------------------------------------------------------------
    # Right Main Panel: ZOOMED BASIN & ELEVATION
    # ------------------------------------------------------------------
    dem_w, dem_s, dem_e, dem_n = dem_bounds
    vmin, vmax = elev_range
    ax_main.set_facecolor("#f1f5f9")
    ls = LightSource(azdeg=315, altdeg=45)
    rgb = ls.shade(np.clip(dem_arr, vmin, vmax), cmap=plt.get_cmap("terrain"), blend_mode="soft", vert_exag=2.0, vmin=vmin, vmax=vmax)
    ax_main.imshow(rgb, extent=(dem_w, dem_e, dem_s, dem_n), origin="upper", zorder=1)

    sm = plt.cm.ScalarMappable(cmap=plt.get_cmap("terrain"), norm=plt.Normalize(vmin=vmin, vmax=vmax))
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax_main, fraction=0.036, pad=0.025)
    cbar.set_label("Elevation (m MSL)", fontsize=9, fontweight="bold", color="#18181b")
    cbar.ax.tick_params(labelsize=8)

    mh_adm2.boundary.plot(ax=ax_main, edgecolor="#334155", linewidth=0.55, alpha=0.55, zorder=2)
    mh_adm1.boundary.plot(ax=ax_main, edgecolor="#0f172a", linewidth=1.2, zorder=3)

    has_alluvial = False
    has_reservoir = False
    for name, (dx, dy) in station_offsets:
        lat, lon = STATION_COORDS[name]
        st = stations_meta[name]
        is_res = st["regime"] == "RESERVOIR"
        if is_res:
            has_reservoir = True
            marker, col = "^", "#b45309"
        else:
            has_alluvial = True
            marker, col = "o", "#0f766e"
        ax_main.scatter(lon, lat, s=95, marker=marker, facecolor=col, edgecolor="#ffffff", linewidth=1.3, zorder=6)
        ax_main.annotate(
            f"{name}\n({lat:.2f}°N, {lon:.2f}°E)",
            xy=(lon, lat),
            xytext=(lon + dx, lat + dy),
            fontsize=8.2,
            fontweight="bold",
            color="#18181b",
            ha="center",
            va="center",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#ffffff", edgecolor="#94a3b8", alpha=0.94),
            arrowprops=dict(arrowstyle="-", color="#334155", linewidth=0.95),
            zorder=7,
        )

    ax_main.set_xlim(s_w, s_e)
    ax_main.set_ylim(s_s, s_n)
    xt = np.round(np.arange(math.ceil(s_w * 2) / 2, s_e + 0.01, 0.5), 2)
    yt = np.round(np.arange(math.ceil(s_s * 2) / 2, s_n + 0.01, 0.5), 2)
    ax_main.set_xticks(xt)
    ax_main.set_yticks(yt)
    ax_main.set_xticklabels([f"{x:.1f}°E" for x in xt], fontsize=8)
    ax_main.set_yticklabels([f"{y:.1f}°N" for y in yt], fontsize=8)
    ax_main.grid(True, linestyle=":", lw=0.5, color="#475569", alpha=0.4)
    ax_main.text(0.03, 0.92, f"{basin_label.upper()} BASIN & ELEVATION", transform=ax_main.transAxes, fontsize=9, fontweight="bold", color="#18181b", bbox=dict(facecolor="#ffffff", edgecolor="#cbd5e1", pad=2.5), zorder=8)
    _add_north_arrow(ax_main, 0.93, 0.82, size=0.09)
    _add_scale_bar(ax_main, s_w + (s_e - s_w) * 0.06, s_s + (s_n - s_s) * 0.08, scale_km, center_lat=(s_s + s_n) / 2.0)

    handles = []
    if has_alluvial:
        handles.append(Line2D([0], [0], marker="o", color="w", label="Alluvial Station (γ = 0.65 / 0.30)", markerfacecolor="#0f766e", markeredgecolor="#ffffff", markersize=8))
    if has_reservoir:
        handles.append(Line2D([0], [0], marker="^", color="w", label="Reservoir Station (γ = 0.00 Lock)", markerfacecolor="#b45309", markeredgecolor="#ffffff", markersize=8))
    handles.append(Line2D([0], [0], color="#334155", lw=0.7, alpha=0.7, label="District Boundaries (ADM2)"))
    ax_main.legend(handles=handles, loc="lower right", frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1", fontsize=7.8)

    # ------------------------------------------------------------------
    # Dashed Teal Connector Lines
    # ------------------------------------------------------------------
    for xy_a, xy_b in [
        ((s_e, s_n), (0.0, 1.0)),
        ((s_e, s_s), (0.0, 0.0)),
    ]:
        fig.add_artist(patches.ConnectionPatch(
            xyA=xy_a, coordsA=ax_mh.transData,
            xyB=xy_b, coordsB=ax_main.transAxes,
            color="#0f766e", linestyle="--", linewidth=1.0, alpha=0.85,
        ))

    fig.savefig(out_path, dpi=300, bbox_inches="tight")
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

    configs = [
        {
            "out": OUT_DIR / "fig3_1_godavari_inset.png",
            "basin": "Godavari",
            "stations": [("Vishnupuri Barrage", (-0.22, -0.24))],
            "elev": (300, 650),
            "scale_km": 25,
        },
        {
            "out": OUT_DIR / "fig3_2_krishna_inset.png",
            "basin": "Krishna",
            "stations": [
                ("Shivade", (0.36, 0.22)),
                ("Shigaon", (-0.34, 0.05)),
                ("Ankali Bridge", (0.32, -0.24)),
            ],
            "elev": (450, 1150),
            "scale_km": 25,
        },
        {
            "out": OUT_DIR / "fig3_3_tapi_inset.png",
            "basin": "Tapi",
            "stations": [("Suki Dam", (0.0, -0.28))],
            "elev": (150, 750),
            "scale_km": 25,
        },
        {
            "out": OUT_DIR / "fig3_4_wainganga_inset.png",
            "basin": "Wainganga",
            "stations": [
                ("Gosekhurd Dam", (-0.28, 0.24)),
                ("Pauni Bridge", (0.28, -0.24)),
            ],
            "elev": (180, 480),
            "scale_km": 25,
        },
    ]

    for cfg in configs:
        _render_inset(
            out_path=cfg["out"],
            basin_label=cfg["basin"],
            station_offsets=cfg["stations"],
            elev_range=cfg["elev"],
            scale_km=cfg["scale_km"],
            dem_arr=dem_arr,
            dem_bounds=dem_bounds,
            mh_adm1=mh_adm1,
            mh_adm2=mh_adm2,
            stations_meta=stations_meta,
        )
        print(f"Saved: {cfg['out']}")


if __name__ == "__main__":
    main()
