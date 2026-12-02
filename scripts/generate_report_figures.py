"""Generate 300-DPI publication-ready report figures directly from ui/research_data.json."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_JSON = REPO_ROOT / "ui" / "research_data.json"
OUT_DIR = REPO_ROOT / "report_figures"

TEAL = "#0f766e"
CRIMSON = "#991b1b"
SLATE = "#475569"
INDIGO = "#4338ca"
EMERALD = "#15803d"
AMBER = "#b45309"


def _apply_clean_style() -> None:
    plt.rcParams.update({
        "figure.facecolor": "#ffffff",
        "axes.facecolor": "#ffffff",
        "axes.edgecolor": "#cbd5e1",
        "axes.linewidth": 0.9,
        "axes.grid": True,
        "grid.color": "#e2e8f0",
        "grid.linestyle": "--",
        "grid.linewidth": 0.7,
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "xtick.color": "#18181b",
        "ytick.color": "#18181b",
    })


def plot_fig4_1_model_comparison(data: dict) -> None:
    pooled = data["benchmark"]["pooled"]
    models = ["M01", "CREST-M07", "CREST-M08"]
    overall = [pooled[m]["+3h"]["mae_mm"] for m in models]
    rollover = [pooled[m]["+3h"]["rollover_mae_mm"] for m in models]

    x = np.arange(len(models))
    width = 0.34

    fig, ax = plt.subplots(figsize=(7.6, 4.8))
    ax.set_axisbelow(True)
    ax.grid(axis="x", visible=False)

    # Highlight callout box around CREST-M08
    box = patches.FancyBboxPatch(
        (2 - 0.45, 0),
        0.90,
        max(overall + rollover) * 1.16,
        boxstyle="round,pad=0.02,rounding_size=0.04",
        linewidth=1.3,
        edgecolor=TEAL,
        facecolor="#f0fdfa",
        zorder=0,
    )
    ax.add_patch(box)

    bars1 = ax.bar(x - width / 2, overall, width, label="Overall MAE (mm)", color=TEAL, zorder=3)
    bars2 = ax.bar(x + width / 2, rollover, width, label="Roll-over MAE (mm)", color=CRIMSON, zorder=3)

    for b in list(bars1) + list(bars2):
        h = b.get_height()
        ax.annotate(
            f"{h:.2f}",
            xy=(b.get_x() + b.get_width() / 2, h),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9.2,
            fontweight="bold",
            color="#18181b",
        )

    ax.text(
        2.0,
        max(overall + rollover) * 1.11,
        "CREST-M08 (Adaptive Gate)",
        ha="center",
        va="center",
        fontsize=9,
        fontweight="bold",
        color=TEAL,
    )

    ax.set_xticks(x)
    ax.set_xticklabels(models, fontweight="bold")
    ax.set_ylabel("Mean Absolute Error (mm)")
    ax.set_ylim(0, max(overall + rollover) * 1.24)
    ax.set_title("Fig 4.1 — +3h Pooled Overall vs. Roll-over MAE (N = 119,606 pairs)")
    ax.legend(frameon=True, facecolor="#ffffff", edgecolor="#e2e8f0", loc="upper left")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig4_1_model_comparison.png", dpi=300)
    plt.close(fig)


def plot_fig4_2_station_by_station(data: dict) -> None:
    stations = data["benchmark"]["stations"]
    names = list(stations.keys())
    m01_vals = [stations[n]["metrics"]["M01"]["+3h"]["mae_mm"] for n in names]
    m08_vals = [stations[n]["metrics"]["CREST-M08"]["+3h"]["mae_mm"] for n in names]
    regimes = [stations[n]["regime"] for n in names]

    y = np.arange(len(names))
    height = 0.35

    fig, ax = plt.subplots(figsize=(8.8, 5.4))
    ax.set_axisbelow(True)
    ax.grid(axis="y", visible=False)

    ax.barh(y + height / 2, m01_vals, height, label="M01 Persistence", color="#94a3b8", zorder=3)
    ax.barh(y - height / 2, m08_vals, height, label="CREST-M08", color=TEAL, zorder=3)

    max_v = max(m01_vals + m08_vals)
    for idx, (m01, m08, reg) in enumerate(zip(m01_vals, m08_vals, regimes)):
        pct = ((m08 / m01) - 1.0) * 100.0 if m01 else 0.0
        anchor = max(m01, m08)
        if reg == "RESERVOIR":
            note = "0.0% (Reservoir Lock)"
            c = AMBER
        else:
            note = f"{pct:+.1f}% Δ"
            c = TEAL if pct < 0 else CRIMSON
        ax.text(
            anchor + max_v * 0.02,
            idx,
            note,
            va="center",
            ha="left",
            fontsize=9,
            fontweight="bold",
            color=c,
        )

    ax.set_yticks(y)
    ax.set_yticklabels(names, fontweight="bold")
    ax.invert_yaxis()
    ax.set_xlabel("+3h Mean Absolute Error (mm)")
    ax.set_xlim(0, max_v * 1.28)
    ax.set_title("Fig 4.2 — +3h Station-by-Station MAE: M01 Persistence vs. CREST-M08")
    ax.legend(frameon=True, facecolor="#ffffff", edgecolor="#e2e8f0", loc="lower right")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig4_2_station_by_station.png", dpi=300)
    plt.close(fig)


def plot_fig4_3_lead_time_scaling(data: dict) -> None:
    horizons = ["+1h", "+2h", "+3h"]
    hx = np.array([1, 2, 3])
    pooled = data["benchmark"]["pooled"]
    krishna = data["benchmark"]["basins"]["Krishna"]
    poster_full = data["poster"]["Full_Season_Monitored"]["horizons"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.6))
    for ax in (ax1, ax2):
        ax.set_axisbelow(True)
        ax.grid(axis="x", visible=False)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.set_xticks(hx)
        ax.set_xticklabels(horizons, fontweight="bold")
        ax.set_xlabel("Forecast Lead Time")

    # Panel A: Pooled & Alluvial Krishna Benchmark Scaling
    series_a = [
        ("Pooled M01", [pooled["M01"][h]["mae_mm"] for h in horizons], SLATE, "--", "o"),
        ("Pooled CREST-M07", [pooled["CREST-M07"][h]["mae_mm"] for h in horizons], INDIGO, "-.", "s"),
        ("Pooled CREST-M08", [pooled["CREST-M08"][h]["mae_mm"] for h in horizons], TEAL, "-", "D"),
        ("Krishna M01", [krishna["M01"][h]["mae_mm"] for h in horizons], "#94a3b8", ":", "^"),
        ("Krishna CREST-M08", [krishna["CREST-M08"][h]["mae_mm"] for h in horizons], EMERALD, "-", "o"),
    ]
    for label, vals, col, ls, mk in series_a:
        ax1.plot(hx, vals, label=label, color=col, linestyle=ls, marker=mk, linewidth=2.1, markersize=5.5)
        ax1.annotate(f"{vals[-1]:.1f}", (3, vals[-1]), xytext=(5, 0), textcoords="offset points", va="center", fontsize=8.5, color=col, fontweight="bold")

    ax1.set_xlim(0.85, 3.35)
    ax1.set_ylabel("MAE (mm)")
    ax1.set_title("A. Multi-Basin & Krishna Alluvial Scaling")
    ax1.legend(frameon=True, facecolor="#ffffff", edgecolor="#e2e8f0", fontsize=8.5, loc="upper left")

    # Panel B: Vishnupuri Full-Season ML Baselines (poster)
    ml_map = [
        ("A. Persistence Baseline", "M01 Persistence", SLATE, "--", "o"),
        ("B. Stage-Only Ridge (Level)", "Stage-Only Ridge", INDIGO, "-.", "s"),
        ("D. Model D: Stage-Change + Rainfall Ridge (dH)", "Model D (Rain Ridge)", AMBER, ":", "^"),
        ("E. Random Forest Regressor (dH)", "Random Forest", EMERALD, "-", "v"),
        ("F. XGBoost Regressor (dH)", "XGBoost", TEAL, "-", "D"),
    ]
    for raw_key, label, col, ls, mk in ml_map:
        vals = [poster_full[h]["models"][raw_key]["mae_m"] * 1000.0 for h in horizons]
        ax2.plot(hx, vals, label=label, color=col, linestyle=ls, marker=mk, linewidth=2.0, markersize=5.5)
        ax2.annotate(f"{vals[-1]:.2f}", (3, vals[-1]), xytext=(5, 0), textcoords="offset points", va="center", fontsize=8.5, color=col, fontweight="bold")

    ax2.set_xlim(0.85, 3.38)
    ax2.set_ylabel("MAE (mm)")
    ax2.set_title("B. Vishnupuri Full-Season ML Baselines")
    ax2.legend(frameon=True, facecolor="#ffffff", edgecolor="#e2e8f0", fontsize=8.5, loc="upper left")

    fig.suptitle("Fig 4.3 — Forecast Error Scaling Across +1h, +2h, and +3h Lead Times", fontweight="bold", fontsize=12.5, y=1.01)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig4_3_lead_time_scaling.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def print_summary_tables(data: dict) -> None:
    pooled = data["benchmark"]["pooled"]
    print("=== TABLE 4.1: POOLED +3h MODEL COMPARISON ===")
    for m in ("M01", "CREST-M07", "CREST-M08"):
        r = pooled[m]["+3h"]
        print(f"{m:10s} | N={r['n']:6d} | Overall MAE={r['mae_mm']:.3f} mm | Roll-over MAE={r['rollover_mae_mm']:.3f} mm")

    print("\n=== TABLE 4.2: STATION-BY-STATION +3h MAE (M01 vs CREST-M08) ===")
    for name, st in data["benchmark"]["stations"].items():
        m01 = st["metrics"]["M01"]["+3h"]["mae_mm"]
        m08 = st["metrics"]["CREST-M08"]["+3h"]["mae_mm"]
        pct = ((m08 / m01) - 1.0) * 100.0
        print(f"{name:20s} | {st['regime']:9s} | M01={m01:7.3f} mm | CREST-M08={m08:7.3f} mm | Delta={pct:+6.2f}%")

    print("\n=== TABLE 4.3: LEAD-TIME SCALING (+1h / +2h / +3h MAE mm) ===")
    for m in ("M01", "CREST-M07", "CREST-M08"):
        vals = [pooled[m][h]["mae_mm"] for h in ("+1h", "+2h", "+3h")]
        print(f"Pooled {m:10s} | +1h={vals[0]:6.3f} | +2h={vals[1]:6.3f} | +3h={vals[2]:6.3f}")
    kr = data["benchmark"]["basins"]["Krishna"]
    for m in ("M01", "CREST-M08"):
        vals = [kr[m][h]["mae_mm"] for h in ("+1h", "+2h", "+3h")]
        print(f"Krishna {m:9s} | +1h={vals[0]:6.3f} | +2h={vals[1]:6.3f} | +3h={vals[2]:6.3f}")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    _apply_clean_style()
    data = json.loads(DATA_JSON.read_text(encoding="utf-8"))
    plot_fig4_1_model_comparison(data)
    plot_fig4_2_station_by_station(data)
    plot_fig4_3_lead_time_scaling(data)
    print_summary_tables(data)


if __name__ == "__main__":
    main()
