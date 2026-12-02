"""Generate 300-DPI title-free report figures directly from ui/research_data.json."""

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

INK = "#1e293b"
TEAL = "#0f766e"
CRIMSON = "#991b1b"
SLATE = "#64748b"
SLATE_LIGHT = "#94a3b8"
AMBER = "#b45309"


def _apply_style() -> None:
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
        "axes.labelsize": 10.5,
        "xtick.color": "#18181b",
        "ytick.color": "#18181b",
    })


def plot_fig4_actual_vs_crest_vs_persistence(data: dict) -> None:
    replay = data["stations"]["Vishnupuri Barrage"]["replay"]
    crest_hour = replay["events"]["Peak Crest"]
    frame = replay["frames"][crest_hour]

    t_hist = np.arange(-11, 1)
    t_fut = np.arange(0, 4)
    t_all = np.arange(-11, 4)

    actual_all = frame["history_m"] + frame["actual_m"]
    m08_fut = [frame["stage_m"]] + frame["predictions_m"]["CREST-M08"]
    m01_fut = [frame["stage_m"]] + frame["predictions_m"]["M01"]

    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    ax.set_axisbelow(True)
    ax.grid(axis="x", visible=False)

    ax.axvline(0, color=SLATE, linestyle=":", linewidth=1.3, zorder=1)
    ax.text(0.12, min(actual_all) + 0.04, "Forecast Origin (t=0)", color=SLATE, fontsize=9, fontweight="bold")

    ax.plot(t_all, actual_all, color=INK, linewidth=2.2, marker="o", markersize=5.0, label="Actual Level (Observed)", zorder=3)
    ax.plot(t_fut, m08_fut, color=TEAL, linewidth=2.4, marker="^", markersize=6.5, label="CREST-M08 (Proposed Model)", zorder=4)
    ax.plot(t_fut, m01_fut, color=SLATE, linewidth=2.0, linestyle="--", label="M01 Persistence", zorder=2)

    ax.set_xticks(t_all)
    ax.set_xticklabels([f"{h:+d}h" if h != 0 else "0h" for h in t_all], fontsize=8.8)
    ax.set_xlabel("Time relative to Forecast Origin (hours)")
    ax.set_ylabel("Water Level / Stage (m MSL)")
    ax.legend(frameon=True, facecolor="#ffffff", edgecolor="#e2e8f0", loc="upper left")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig4_actual_vs_crest_vs_persistence.png", dpi=300)
    plt.close(fig)


def plot_fig5_all_models_error_comparison(data: dict) -> None:
    pooled = data["benchmark"]["pooled"]
    p_models = ["M01", "CREST-M07", "CREST-M08"]
    p_overall = [pooled[m]["+3h"]["mae_mm"] for m in p_models]
    p_rollover = [pooled[m]["+3h"]["rollover_mae_mm"] for m in p_models]

    poster_models = data["poster"]["Full_Season_Monitored"]["horizons"]["+3h"]["models"]
    short_names = [
        ("A. Persistence Baseline", "M01 Persistence"),
        ("B. Stage-Only Ridge (Level)", "Ridge (Level)"),
        ("C. Stage-Change Ridge (dH, Stage-Only)", "Ridge (dH)"),
        ("D. Model D: Stage-Change + Rainfall Ridge (dH)", "Model D (Rain)"),
        ("E. Random Forest Regressor (dH)", "Random Forest"),
        ("F. Gradient Boosting Regressor (dH)", "Grad. Boosting"),
        ("F. XGBoost Regressor (dH)", "XGBoost"),
    ]
    m_labels = [lbl for _, lbl in short_names]
    m_mae = [poster_models[k]["mae_m"] * 1000.0 for k, _ in short_names]
    m_rmse = [poster_models[k]["rmse_m"] * 1000.0 for k, _ in short_names]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.9), gridspec_kw={"width_ratios": [1.0, 1.45]})
    for ax in (ax1, ax2):
        ax.set_axisbelow(True)
        ax.grid(axis="x", visible=False)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    # Panel A: 7-Station Pooled Overall +3h MAE vs Crest Roll-Over MAE
    x1 = np.arange(len(p_models))
    w1 = 0.34
    b1 = ax1.bar(x1 - w1 / 2, p_overall, w1, label="Overall +3h MAE (mm)", color=TEAL, zorder=3)
    b2 = ax1.bar(x1 + w1 / 2, p_rollover, w1, label="Crest Roll-Over MAE (mm)", color=CRIMSON, zorder=3)
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax1.annotate(f"{h:.1f}", (bar.get_x() + bar.get_width() / 2, h), xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#18181b")
    ax1.set_xticks(x1)
    ax1.set_xticklabels(["M01\nPersistence", "CREST-M07", "CREST-M08\n(Proposed)"], fontweight="bold", fontsize=9)
    ax1.set_ylabel("Error (mm)")
    ax1.set_ylim(0, max(p_overall + p_rollover) * 1.18)
    ax1.legend(frameon=True, facecolor="#ffffff", edgecolor="#e2e8f0", loc="upper left", fontsize=8.5)

    # Panel B: All 7 Vishnupuri Evaluated Models (+3h MAE vs RMSE)
    x2 = np.arange(len(m_labels))
    w2 = 0.36
    b3 = ax2.bar(x2 - w2 / 2, m_mae, w2, label="+3h MAE (mm)", color=TEAL, zorder=3)
    b4 = ax2.bar(x2 + w2 / 2, m_rmse, w2, label="+3h RMSE (mm)", color=SLATE_LIGHT, zorder=3)
    for bar in list(b3) + list(b4):
        h = bar.get_height()
        ax2.annotate(f"{h:.1f}", (bar.get_x() + bar.get_width() / 2, h), xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#18181b")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(m_labels, rotation=20, ha="right", fontsize=8.5, fontweight="bold")
    ax2.set_ylabel("Error (mm)")
    ax2.set_ylim(0, max(m_mae + m_rmse) * 1.18)
    ax2.legend(frameon=True, facecolor="#ffffff", edgecolor="#e2e8f0", loc="upper right", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig5_all_models_error_comparison.png", dpi=300)
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    _apply_style()
    data = json.loads(DATA_JSON.read_text(encoding="utf-8"))
    plot_fig4_actual_vs_crest_vs_persistence(data)
    plot_fig5_all_models_error_comparison(data)


if __name__ == "__main__":
    main()
