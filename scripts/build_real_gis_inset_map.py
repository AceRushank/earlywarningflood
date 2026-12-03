"""Build a 3-panel 300-DPI QGIS-style cartographic inset map from real GIS & DEM data."""

from __future__ import annotations

import json
import math
from io import BytesIO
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
from PIL import Image
import rasterio
from rasterio.transform import from_bounds
import requests

REPO_ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = REPO_ROOT / "data" / "gis_cache"
DATA_JSON = REPO_ROOT / "ui" / "research_data.json"
OUT_PNG = REPO_ROOT / "report_figures" / "fig3_1_qgis_style_study_area.png"

STATION_COORDS = {
    "Vishnupuri Barrage": (19.12694, 77.28083, (0.42, 0.36)),
    "Shivade": (17.34000, 74.16000, (0.55, 0.35)),
    "Shigaon": (16.95000, 74.38000, (0.62, -0.02)),
    "Ankali Bridge": (16.82000, 74.63000, (0.58, -0.45)),
    "Suki Dam": (21.31000, 75.92000, (0.45, 0.25)),
    "Gosekhurd Dam": (20.87000, 79.61000, (-1.25, 0.35)),
    "Pauni Bridge": (20.79000, 79.63000, (-1.20, -0.42)),
}

STUDY_BBOX = (73.5, 16.0, 80.5, 21.8)  # min_lon, min_lat, max_lon, max_lat


def _fetch_geoboundaries(adm_level: str, out_path: Path) -> gpd.GeoDataFrame:
    if out_path.exists():
        return gpd.read_file(out_path)
    api_url = f"https://www.geoboundaries.org/api/current/gbOpen/IND/{adm_level}/"
    meta = requests.get(api_url, timeout=30).json()
    gj_url = meta.get("simplifiedGeometryGeoJSON") or meta["gjDownloadURL"]
    resp = requests.get(gj_url, timeout=60)
    resp.raise_for_status()
    out_path.write_bytes(resp.content)
    return gpd.read_file(out_path)


def _deg2num(lat_deg: float, lon_deg: float, zoom: int) -> tuple[int, int]:
    lat_rad = math.radians(lat_deg)
    n = 2.0**zoom
    xtile = int((lon_deg + 180.0) / 360.0 * n)
    ytile = int((1.0 - math.asinh(math.tan(lat_rad)) / math.pi) / 2.0 * n)
    return xtile, ytile


def _num2deg(xtile: int, ytile: int, zoom: int) -> tuple[float, float]:
    n = 2.0**zoom
    lon_deg = xtile / n * 360.0 - 180.0
    lat_rad = math.atan(math.sinh(math.pi * (1 - 2 * ytile / n)))
    lat_deg = math.degrees(lat_rad)
    return lat_deg, lon_deg


def _fetch_dem_geotiff(out_tif: Path) -> tuple[np.ndarray, tuple[float, float, float, float]]:
    """Fetch AWS Terrarium elevation tiles (z=8) and save GeoTIFF in EPSG:4326."""
    if out_tif.exists():
        with rasterio.open(out_tif) as src:
            arr = src.read(1)
            b = src.bounds
            return arr, (b.left, b.bottom, b.right, b.top)

    zoom = 8
    min_lon, min_lat, max_lon, max_lat = 72.4, 15.4, 81.2, 22.3
    x0, y1 = _deg2num(min_lat, min_lon, zoom)
    x1, y0 = _deg2num(max_lat, max_lon, zoom)

    cols = x1 - x0 + 1
    rows = y1 - y0 + 1
    stitched = np.zeros((rows * 256, cols * 256), dtype=np.float32)

    for ix, tx in enumerate(range(x0, x1 + 1)):
        for iy, ty in enumerate(range(y0, y1 + 1)):
            url = f"https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{zoom}/{tx}/{ty}.png"
            r = requests.get(url, timeout=20)
            r.raise_for_status()
            rgb = np.asarray(Image.open(BytesIO(r.content)).convert("RGB"), dtype=np.float32)
            elev = (rgb[:, :, 0] * 256.0 + rgb[:, :, 1] + rgb[:, :, 2] / 256.0) - 32768.0
            stitched[iy * 256 : (iy + 1) * 256, ix * 256 : (ix + 1) * 256] = elev

    north_lat, west_lon = _num2deg(x0, y0, zoom)
    south_lat, east_lon = _num2deg(x1 + 1, y1 + 1, zoom)
    transform = from_bounds(west_lon, south_lat, east_lon, north_lat, stitched.shape[1], stitched.shape[0])

    with rasterio.open(
        out_tif,
        "w",
        driver="GTiff",
        height=stitched.shape[0],
        width=stitched.shape[1],
        count=1,
        dtype="float32",
        crs="EPSG:4326",
        transform=transform,
    ) as dst:
        dst.write(stitched, 1)

    return stitched, (west_lon, south_lat, east_lon, north_lat)


def _add_north_arrow(ax, x: float, y: float, size: float = 0.08) -> None:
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


def _add_scale_bar(ax, lon0: float, lat0: float, km: int, deg_per_100km: float = 0.95) -> None:
    deg_len = (km / 100.0) * deg_per_100km
    ax.plot([lon0, lon0 + deg_len / 2], [lat0, lat0], color="#18181b", lw=3.0, solid_capstyle="butt", zorder=15)
    ax.plot([lon0 + deg_len / 2, lon0 + deg_len], [lat0, lat0], color="#94a3b8", lw=3.0, solid_capstyle="butt", zorder=15)
    ax.text(lon0, lat0 + (ax.get_ylim()[1] - ax.get_ylim()[0]) * 0.02, "0", fontsize=7.5, ha="center", fontweight="bold", color="#18181b", zorder=15)
    ax.text(lon0 + deg_len, lat0 + (ax.get_ylim()[1] - ax.get_ylim()[0]) * 0.02, f"{km} km", fontsize=7.5, ha="center", fontweight="bold", color="#18181b", zorder=15)


def main() -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)

    print("1/3 Loading real India ADM1 & ADM2 boundaries...")
    india_adm1 = _fetch_geoboundaries("ADM1", CACHE_DIR / "india_adm1.geojson")
    mh_adm1 = india_adm1[india_adm1["shapeName"].str.contains("Maharashtra", case=False, na=False)]

    mh_adm2_path = CACHE_DIR / "maharashtra_adm2.geojson"
    if mh_adm2_path.exists():
        mh_adm2 = gpd.read_file(mh_adm2_path)
    else:
        india_adm2 = _fetch_geoboundaries("ADM2", CACHE_DIR / "india_adm2.geojson")
        mh_geom = mh_adm1.geometry.unary_union
        mh_adm2 = india_adm2[india_adm2.geometry.representative_point().within(mh_geom)].copy()
        mh_adm2.to_file(mh_adm2_path, driver="GeoJSON")

    print("2/3 Loading real AWS Terrarium DEM elevation raster...")
    dem_arr, (dem_w, dem_s, dem_e, dem_n) = _fetch_dem_geotiff(CACHE_DIR / "maharashtra_dem.tif")
    dem_masked = np.ma.masked_where(dem_arr < -50, np.clip(dem_arr, 0, 1500))

    print("3/3 Rendering 3-panel 300-DPI cartographic figure...")
    research = json.loads(DATA_JSON.read_text(encoding="utf-8"))
    stations = research["stations"]

    fig = plt.figure(figsize=(13.5, 8.2), facecolor="#ffffff")
    gs = gridspec.GridSpec(2, 2, width_ratios=[1.0, 1.55], height_ratios=[1.0, 1.0], wspace=0.18, hspace=0.24)

    ax_ind = fig.add_subplot(gs[0, 0])
    ax_mh = fig.add_subplot(gs[1, 0])
    ax_main = fig.add_subplot(gs[:, 1])

    # ------------------------------------------------------------------
    # Panel 1 (Top-Left): INDIA
    # ------------------------------------------------------------------
    ax_ind.set_facecolor("#f8fafc")
    india_adm1.plot(ax=ax_ind, facecolor="#e2e8f0", edgecolor="#94a3b8", linewidth=0.45, zorder=1)
    mh_adm1.plot(ax=ax_ind, facecolor="#ccfbf1", edgecolor="#0f766e", linewidth=1.8, zorder=2)
    ax_ind.set_xlim(67.5, 97.8)
    ax_ind.set_ylim(6.5, 37.5)
    ax_ind.set_xticks([70, 80, 90])
    ax_ind.set_yticks([10, 20, 30])
    ax_ind.set_xticklabels([f"{x}°E" for x in (70, 80, 90)], fontsize=8)
    ax_ind.set_yticklabels([f"{y}°N" for y in (10, 20, 30)], fontsize=8)
    ax_ind.grid(True, linestyle=":", lw=0.5, color="#cbd5e1")
    ax_ind.text(0.04, 0.92, "INDIA", transform=ax_ind.transAxes, fontsize=9.5, fontweight="bold", color="#18181b", bbox=dict(facecolor="#ffffff", edgecolor="#cbd5e1", pad=2.5))
    _add_north_arrow(ax_ind, 0.91, 0.80, size=0.09)
    _add_scale_bar(ax_ind, 69.0, 8.2, 500, deg_per_100km=0.92)

    # ------------------------------------------------------------------
    # Panel 2 (Bottom-Left): MAHARASHTRA
    # ------------------------------------------------------------------
    ax_mh.set_facecolor("#f8fafc")
    mh_adm2.plot(ax=ax_mh, facecolor="#f1f5f9", edgecolor="#94a3b8", linewidth=0.45, zorder=1)
    mh_adm1.boundary.plot(ax=ax_mh, edgecolor="#0f766e", linewidth=1.4, zorder=2)

    # Highlight districts containing our 7 stations
    pts_gdf = gpd.GeoDataFrame(
        [{"name": k} for k in stations],
        geometry=gpd.points_from_xy([STATION_COORDS[k][1] for k in stations], [STATION_COORDS[k][0] for k in stations]),
        crs="EPSG:4326",
    )
    hit_districts = gpd.sjoin(mh_adm2, pts_gdf, how="inner", predicate="contains")
    if len(hit_districts) > 0:
        hit_districts.plot(ax=ax_mh, facecolor="#99f6e4", edgecolor="#0f766e", linewidth=0.8, alpha=0.75, zorder=2)

    # Study extent box in Panel 2
    s_w, s_s, s_e, s_n = STUDY_BBOX
    ax_mh.add_patch(patches.Rectangle((s_w, s_s), s_e - s_w, s_n - s_s, fill=False, edgecolor="#0f766e", linestyle="--", linewidth=1.3, zorder=4))

    ax_mh.set_xlim(72.3, 81.2)
    ax_mh.set_ylim(15.4, 22.4)
    ax_mh.set_xticks([74, 76, 78, 80])
    ax_mh.set_yticks([16, 18, 20, 22])
    ax_mh.set_xticklabels([f"{x}°E" for x in (74, 76, 78, 80)], fontsize=8)
    ax_mh.set_yticklabels([f"{y}°N" for y in (16, 18, 20, 22)], fontsize=8)
    ax_mh.grid(True, linestyle=":", lw=0.5, color="#cbd5e1")
    ax_mh.text(0.04, 0.92, "MAHARASHTRA", transform=ax_mh.transAxes, fontsize=9.5, fontweight="bold", color="#18181b", bbox=dict(facecolor="#ffffff", edgecolor="#cbd5e1", pad=2.5))
    _add_north_arrow(ax_mh, 0.91, 0.80, size=0.09)
    _add_scale_bar(ax_mh, 72.7, 15.85, 100, deg_per_100km=0.95)

    # ------------------------------------------------------------------
    # Panel 3 (Right Main): STUDY BASINS & REAL DEM ELEVATION
    # ------------------------------------------------------------------
    ax_main.set_facecolor("#f1f5f9")
    ls = LightSource(azdeg=315, altdeg=45)
    rgb_dem = ls.shade(dem_masked.filled(0), cmap=plt.get_cmap("terrain"), blend_mode="soft", vert_exag=2.0, vmin=0, vmax=1250)
    ax_main.imshow(rgb_dem, extent=(dem_w, dem_e, dem_s, dem_n), origin="upper", zorder=1)

    # Colorbar via ScalarMappable
    sm = plt.cm.ScalarMappable(cmap=plt.get_cmap("terrain"), norm=plt.Normalize(vmin=0, vmax=1250))
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax_main, fraction=0.032, pad=0.025)
    cbar.set_label("Elevation (m MSL)", fontsize=9.5, fontweight="bold", color="#18181b")
    cbar.ax.tick_params(labelsize=8.5)

    mh_adm2.boundary.plot(ax=ax_main, edgecolor="#334155", linewidth=0.45, alpha=0.45, zorder=2)
    mh_adm1.boundary.plot(ax=ax_main, edgecolor="#0f172a", linewidth=1.2, zorder=3)

    # Plot 7 exact stations from ui/research_data.json
    for name, st in stations.items():
        lat, lon, (dx, dy) = STATION_COORDS[name]
        is_res = st["regime"] == "RESERVOIR"
        marker = "^" if is_res else "o"
        col = "#b45309" if is_res else "#0f766e"
        ax_main.scatter(lon, lat, s=95, marker=marker, facecolor=col, edgecolor="#ffffff", linewidth=1.3, zorder=6)
        ax_main.annotate(
            f"{name}\n({st['basin']})",
            xy=(lon, lat),
            xytext=(lon + dx, lat + dy),
            fontsize=8.2,
            fontweight="bold",
            color="#18181b",
            ha="center",
            va="center",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#ffffff", edgecolor="#94a3b8", alpha=0.92),
            arrowprops=dict(arrowstyle="-", color="#334155", linewidth=0.9),
            zorder=7,
        )

    ax_main.set_xlim(s_w, s_e)
    ax_main.set_ylim(s_s, s_n)
    ax_main.set_xticks([74, 75, 76, 77, 78, 79, 80])
    ax_main.set_yticks([16, 17, 18, 19, 20, 21])
    ax_main.set_xticklabels([f"{x}°E" for x in range(74, 81)], fontsize=8.5)
    ax_main.set_yticklabels([f"{y}°N" for y in range(16, 22)], fontsize=8.5)
    ax_main.grid(True, linestyle=":", lw=0.5, color="#475569", alpha=0.4)
    ax_main.text(0.02, 0.955, "STUDY BASINS & ELEVATION", transform=ax_main.transAxes, fontsize=10, fontweight="bold", color="#18181b", bbox=dict(facecolor="#ffffff", edgecolor="#cbd5e1", pad=3.0), zorder=8)
    _add_north_arrow(ax_main, 0.94, 0.87, size=0.06)
    _add_scale_bar(ax_main, 73.75, 16.25, 100, deg_per_100km=0.95)

    legend_handles = [
        Line2D([0], [0], marker="o", color="w", label="Alluvial Station (γ = 0.65 / 0.30)", markerfacecolor="#0f766e", markeredgecolor="#ffffff", markersize=8.5),
        Line2D([0], [0], marker="^", color="w", label="Reservoir Station (γ = 0.00 Lock)", markerfacecolor="#b45309", markeredgecolor="#ffffff", markersize=8.5),
        Line2D([0], [0], color="#0f172a", lw=1.2, label="Maharashtra State Boundary"),
        Line2D([0], [0], color="#334155", lw=0.6, alpha=0.6, label="District Boundaries (ADM2)"),
    ]
    ax_main.legend(handles=legend_handles, loc="lower right", frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1", fontsize=8.2)

    # ------------------------------------------------------------------
    # Dashed Teal Callout Connector Lines
    # ------------------------------------------------------------------
    mh_b = mh_adm1.total_bounds  # minx, miny, maxx, maxy
    for xy_a, xy_b in [
        ((mh_b[0], mh_b[1]), (0.0, 1.0)),
        ((mh_b[2], mh_b[1]), (1.0, 1.0)),
    ]:
        fig.add_artist(patches.ConnectionPatch(
            xyA=xy_a, coordsA=ax_ind.transData,
            xyB=xy_b, coordsB=ax_mh.transAxes,
            color="#0f766e", linestyle="--", linewidth=1.0, alpha=0.85,
        ))

    for xy_a, xy_b in [
        ((s_e, s_n), (0.0, 1.0)),
        ((s_e, s_s), (0.0, 0.0)),
    ]:
        fig.add_artist(patches.ConnectionPatch(
            xyA=xy_a, coordsA=ax_mh.transData,
            xyB=xy_b, coordsB=ax_main.transAxes,
            color="#0f766e", linestyle="--", linewidth=1.0, alpha=0.85,
        ))

    fig.savefig(OUT_PNG, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {OUT_PNG}")


if __name__ == "__main__":
    main()
