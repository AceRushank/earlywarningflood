"""Generate 300-DPI title-free Maharashtra study area & LULC cartographic map."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.lines import Line2D
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_JSON = REPO_ROOT / "ui" / "research_data.json"
REPORT_OUT = REPO_ROOT / "report_figures" / "fig3_1_study_area_lulc_map.png"
UI_OUT = REPO_ROOT / "ui" / "assets" / "study_area_lulc_map.png"

# Verified station coordinates (lat, lon) and non-overlapping label offsets (dx, dy in degrees)
STATION_COORDS = {
    "Vishnupuri Barrage": (19.12694, 77.28083, (0.35, 0.35)),
    "Shivade": (17.3400, 74.1600, (-1.15, 0.42)),
    "Shigaon": (16.9500, 74.3800, (-1.20, -0.05)),
    "Ankali Bridge": (16.8200, 74.6300, (0.35, -0.48)),
    "Suki Dam": (21.3100, 75.9200, (0.35, 0.30)),
    "Gosekhurd Dam": (20.8700, 79.6100, (-1.65, 0.38)),
    "Pauni Bridge": (20.7900, 79.6300, (-1.55, -0.45)),
}


def main() -> None:
    REPORT_OUT.parent.mkdir(parents=True, exist_ok=True)
    UI_OUT.parent.mkdir(parents=True, exist_ok=True)

    data = json.loads(DATA_JSON.read_text(encoding="utf-8"))
    stations = data["stations"]

    fig, ax = plt.subplots(figsize=(10.2, 7.2))
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#f8fafc")

    # Domain: Maharashtra + adjoining basin headwaters
    ax.set_xlim(72.5, 81.2)
    ax.set_ylim(15.6, 22.2)

    # Subtle graticule
    ax.set_xticks(np.arange(73, 82, 1))
    ax.set_yticks(np.arange(16, 23, 1))
    ax.set_xticklabels([f"{x}°E" for x in range(73, 82)], fontsize=9, color="#334155")
    ax.set_yticklabels([f"{y}°N" for y in range(16, 23)], fontsize=9, color="#334155")
    ax.grid(True, linestyle=":", linewidth=0.7, color="#cbd5e1", zorder=0)

    # Stylized Maharashtra State Outline
    mh_poly = np.array([
        [72.75, 20.15], [73.15, 21.10], [74.15, 21.85], [75.80, 21.55],
        [77.50, 21.55], [79.10, 21.45], [80.55, 21.20], [80.85, 19.60],
        [79.95, 18.80], [78.20, 19.00], [77.40, 18.55], [76.50, 17.65],
        [75.10, 16.95], [74.20, 15.85], [73.65, 15.75], [73.15, 17.20],
        [72.85, 18.95], [72.75, 20.15],
    ])
    ax.add_patch(patches.Polygon(mh_poly, closed=True, facecolor="#fefce8", edgecolor="#64748b", linewidth=1.2, zorder=1))

    # Shaded LULC / Physiographic Zones
    # 1. Western Ghats Forested Spine
    ghats = np.array([[73.10, 20.2], [73.85, 20.2], [74.35, 16.0], [73.55, 16.0]])
    ax.add_patch(patches.Polygon(ghats, closed=True, facecolor="#bbf7d0", alpha=0.55, edgecolor="none", zorder=2))
    # 2. Satpura Forested Foothills (Tapi)
    satpura = np.array([[74.1, 21.25], [77.6, 21.25], [77.6, 21.85], [74.1, 21.85]])
    ax.add_patch(patches.Polygon(satpura, closed=True, facecolor="#a7f3d0", alpha=0.50, edgecolor="none", zorder=2))
    # 3. Wainganga / Vidarbha Mixed Forest-Alluvial Zone
    vidarbha = np.array([[78.9, 19.3], [80.7, 19.3], [80.5, 21.35], [78.9, 21.35]])
    ax.add_patch(patches.Polygon(vidarbha, closed=True, facecolor="#dcfce7", alpha=0.55, edgecolor="none", zorder=2))
    # 4. Rain-Shadow Barren / Scrub Belt (Central Deccan / Marathwada)
    scrub = np.array([[74.6, 17.6], [76.6, 17.6], [76.9, 19.1], [74.8, 19.2]])
    ax.add_patch(patches.Polygon(scrub, closed=True, facecolor="#e7e5e4", alpha=0.55, edgecolor="none", zorder=2))
    # 5. Major Built-up / Impervious Urban Clusters (Mumbai, Pune, Nashik, Nagpur)
    for ux, uy, ur in [(72.88, 19.08, 0.14), (73.85, 18.52, 0.12), (73.79, 19.99, 0.10), (79.09, 21.15, 0.12)]:
        ax.add_patch(patches.Circle((ux, uy), ur, facecolor="#64748b", alpha=0.55, edgecolor="none", zorder=2))

    # Four River Basin Corridors (stylized boundaries)
    basins = [
        ("Tapi Basin", [[74.2, 20.85], [77.6, 20.85], [77.6, 21.65], [74.2, 21.65]], "#b45309", (75.0, 21.48)),
        ("Godavari Basin", [[73.6, 19.95], [77.9, 19.75], [77.9, 18.65], [74.2, 18.65]], "#0f766e", (75.6, 19.45)),
        ("Krishna Basin", [[73.7, 17.95], [75.4, 17.85], [75.3, 16.35], [73.8, 16.45]], "#1e40af", (74.55, 17.55)),
        ("Wainganga Basin", [[79.0, 21.35], [80.4, 21.35], [80.3, 19.75], [79.1, 19.75]], "#15803d", (79.75, 20.25)),
    ]
    for b_name, coords, b_col, (lx, ly) in basins:
        poly = patches.Polygon(coords, closed=True, facecolor="none", edgecolor=b_col, linestyle="--", linewidth=1.1, alpha=0.8, zorder=3)
        ax.add_patch(poly)
        ax.text(lx, ly, b_name, color=b_col, fontsize=8.8, fontweight="bold", ha="center", zorder=4)

    # Stylized Mainstem River Corridors
    rivers = [
        ([73.6, 74.8, 76.0, 77.28, 77.8], [19.95, 19.65, 19.35, 19.13, 18.95]),  # Godavari
        ([73.75, 74.16, 74.38, 74.63, 75.2], [17.90, 17.34, 16.95, 16.82, 16.65]),  # Krishna
        ([77.4, 76.5, 75.92, 74.8, 73.5], [21.35, 21.15, 21.31, 21.22, 21.15]),    # Tapi
        ([79.55, 79.61, 79.63, 79.85], [21.30, 20.87, 20.79, 19.85]),              # Wainganga
    ]
    for rx, ry in rivers:
        ax.plot(rx, ry, color="#0284c7", linewidth=2.0, alpha=0.85, zorder=4)

    # Plot 7 Stations from ui/research_data.json
    for name, st in stations.items():
        lat, lon, (dx, dy) = STATION_COORDS[name]
        is_res = st["regime"] == "RESERVOIR"
        marker = "^" if is_res else "o"
        color = "#b45309" if is_res else "#0f766e"
        ax.scatter(
            lon, lat, s=95, marker=marker, facecolor=color, edgecolor="#ffffff",
            linewidth=1.3, zorder=6,
        )
        ax.annotate(
            f"{name}\n({st['basin']})",
            xy=(lon, lat),
            xytext=(lon + dx, lat + dy),
            fontsize=8.3,
            fontweight="bold",
            color="#18181b",
            ha="center",
            va="center",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#ffffff", edgecolor="#cbd5e1", alpha=0.92),
            arrowprops=dict(arrowstyle="-", color="#475569", linewidth=0.9),
            zorder=7,
        )

    # Scale Bar (bottom-left: ~1.90 deg lon = 200 km at 19 deg N)
    sb_x, sb_y = 72.85, 15.95
    deg_200km = 200.0 / 105.2
    ax.plot([sb_x, sb_x + deg_200km / 2], [sb_y, sb_y], color="#18181b", linewidth=3.5, solid_capstyle="butt", zorder=8)
    ax.plot([sb_x + deg_200km / 2, sb_x + deg_200km], [sb_y, sb_y], color="#94a3b8", linewidth=3.5, solid_capstyle="butt", zorder=8)
    ax.text(sb_x, sb_y + 0.14, "0", fontsize=8, ha="center", color="#18181b", fontweight="bold", zorder=8)
    ax.text(sb_x + deg_200km / 2, sb_y + 0.14, "100", fontsize=8, ha="center", color="#18181b", fontweight="bold", zorder=8)
    ax.text(sb_x + deg_200km, sb_y + 0.14, "200 km", fontsize=8, ha="center", color="#18181b", fontweight="bold", zorder=8)

    # North Arrow (top-right)
    na_x, na_y = 80.75, 21.55
    ax.annotate(
        "N", xy=(na_x, na_y + 0.42), xytext=(na_x, na_y - 0.10),
        ha="center", va="center", fontsize=11, fontweight="bold", color="#18181b",
        arrowprops=dict(facecolor="#18181b", edgecolor="#18181b", width=2.5, headwidth=8, headlength=9),
        zorder=8,
    )

    # Legend (bottom-right)
    legend_handles = [
        Line2D([0], [0], marker="o", color="w", label="Alluvial Station (γ = 0.65 / 0.30)", markerfacecolor="#0f766e", markeredgecolor="#ffffff", markersize=8.5),
        Line2D([0], [0], marker="^", color="w", label="Reservoir Station (γ = 0.00 Lock)", markerfacecolor="#b45309", markeredgecolor="#ffffff", markersize=8.5),
        Line2D([0], [0], color="#0284c7", lw=2.0, label="Water / Mainstem Corridor"),
        patches.Patch(facecolor="#fefce8", edgecolor="#64748b", label="Cropland / Deccan Plateau"),
        patches.Patch(facecolor="#bbf7d0", edgecolor="none", label="Forest / Vegetation"),
        patches.Patch(facecolor="#e7e5e4", edgecolor="none", label="Barren / Scrub"),
        patches.Patch(facecolor="#64748b", edgecolor="none", alpha=0.6, label="Built-up / Urban"),
    ]
    ax.legend(handles=legend_handles, loc="lower right", frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1", fontsize=8.2)

    ax.set_xlabel("Longitude (°E)")
    ax.set_ylabel("Latitude (°N)")
    for spine in ax.spines.values():
        spine.set_edgecolor("#64748b")
        spine.set_linewidth(1.0)

    fig.tight_layout()
    fig.savefig(REPORT_OUT, dpi=300)
    plt.close(fig)

    shutil.copy2(REPORT_OUT, UI_OUT)


if __name__ == "__main__":
    main()
