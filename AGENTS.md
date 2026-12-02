# AGENTS.md — Early Warning Flood Forecasting Workspace

## 1. Repository & Phase State
- **Git Branch / Commit**: `main` at `1b45fb5` (*feat: complete Phase 1-6 river forecasting experiments, audits, and research verification*), preceded by `68e3a0e` (*feat: replace repository with Mumbai 500m micro-level flood forecasting system*).
- **Implemented Phases**: **Phases 1–6** are implemented and audited (`phase1_ml_pipeline.py` through `phase6_medium_range.py`, plus `phase6_1_audit`).
- **Not Present in This Checkout**: `phase7_stability_aware.py`, `crest_m08.py`, `ui/research_data.json`, `ui/research.css`, `ui/research.js`, `scripts/verify_ui_numbers.py`.

## 2. Directory Map
- `river_forecasting/src/` (38 modules): Core Godavari / Vishnupuri Barrage stage forecasting pipeline, MOSDAC & stage ingestion, feature engineering, evaluation, live inference (`live_inference.py`, `live_weather.py`), and Phase 1–6 model pipelines.
- `river_forecasting/tests/` (27 test files): Automated unit and audit verification suite.
- `river_forecasting/outputs/`: Saved Phase 1–6 artifacts (`phase1/`, `phase2/`, `phase3/`, `phase4_ra_ag_v2/`, `phase4_1_audit/`, `phase5_upstream_telemetry/`, `phase6_medium_range/`, `phase6_1_audit/`), baseline results, and QC reports.
- `scripts/` (53 scripts): Experiment runners (`run_phase2_*` through `run_phase6_1_audit.py`), `run_final_research_verification.py`, telemetry/MOSDAC audits, and Mumbai 500m spatial/historical scripts.
- `ui/`: Vishnupuri Monsoon Timeline Dashboard (`index.html`, `app.js`, `style.css`, `server.py`, `build_dashboard_data.py`, `dashboard_data.json`).
- `docs/`: Model comparison, integrity audit, and research reports.

## 3. Core Models, Thresholds & Operational Invariants

### Station & Hydrological Context
- **Target Gauge**: Vishnupuri Barrage (Shankar Sagar Jalashay), Godavari River, Nanded, Maharashtra (`19.126944° N, 77.280833° E`), catchment area `51,390.78 km²`, gauge zero `0.0 m`, reference datum `366.50 m` MSL.
- **Upstream Gauge**: Mudgal Barrage (~105 km upstream), strictly lagged `>= 1h` at forecast origin `t` for operational telemetry latency.
- **Thresholds**:
  - Warning Level: `354.00 m`
  - Danger / Peak-Stage Threshold: `354.80 m`
  - Full Reservoir Level (FRL): `355.00 m` MSL
  - Rapid-Rise Threshold (`evaluate.py`): `0.15 m/hr`
  - Causal Regime Detector (`phase4_ra_ag_v2.py`): `theta_rise = 0.010`, `theta_fall = -0.010`, `rain_threshold = 1.0`

### Horizons & Chronological Splits (Asia/Kolkata IST)
- **Short-Range**: `+1h`, `+2h`, `+3h` (Phases 1–5)
- **Medium-Range**: `+18h`, `+24h`, `+36h` (Phase 6)
- **2026 Full-Season Splits** (`phase1_ml_pipeline.py`):
  - `TRAIN`: `2026-06-15 00:00` to `2026-08-09 23:00`
  - `VAL`: `2026-08-10 00:00` to `2026-08-31 23:00`
  - `TEST`: `2026-09-01 00:00` to `2026-09-30 23:00`
  - `PHASE_A`: `2026-07-30 00:00` to `2026-07-31 05:00`

### Key Forecasting Models
- **Phase 1 (`phase1_ml_pipeline.py`)**: 12 benchmark configurations (`M01`–`M12`) spanning Persistence, Ridge, LinearRegression, RandomForest, ExtraTrees, GradientBoosting, HistGradientBoosting, and XGBoost.
- **Phases 2–4 (`phase2_model_development.py`, `phase3_finalist_comparison.py`, `phase4_ra_ag_v2.py`)**: Persistence, Stage-Change Ridge, Model D (Ridge + contemporary rainfall), tuned XGBoost, and **RA-AG / RA-AG v2** (Causal Regime-Aware Adaptive Gating with horizon-dependent stable gating, XGBoost rising expert, regularized Ridge falling expert, and bounded Ridge outage fallback).
- **Phases 5–6 (`phase5_upstream_telemetry.py`, `phase6_medium_range.py`)**: Controlled upstream Mudgal telemetry ablation and `SimpleLaggedUpstreamBaseline` (Config F kinematic wave proxy).

### Non-Negotiable Operational Invariants
1. **3.0-Hour Live Freshness Gate (`river_forecasting/src/live_inference.py`)**: Stage telemetry must be `<= 3.0` hours old (`STAGE FRESH`). If `> 3.0` hours old (`STAGE STALE`), live operational model inference is strictly `BLOCKED`. Never bypass this gate or mix present-day rainfall with stale gauge readings.
2. **Zero Future Lookahead**: All features at forecast origin `t` must strictly use data `<= t`. `StandardScaler` and hyperparameter tuning are fitted on `TRAIN`/`VAL` only; `TEST` is evaluated out-of-sample.
3. **Missing-Data Preservation (No Silent Zero-Imputation)**: Missing rainfall or upstream telemetry must remain `NaN` (never silently zero-filled or replaced with NWP values) and must route to explicit stage-only fallback experts. Raw `stage_m` observations must never be altered or fabricated (`feature_pipeline.py` only uses `ffill(limit=3)` on an internal feature-computation copy).
4. **Spatial Catchment Integrity**: Rectangular BBOX approximations and single-pixel satellite queries are prohibited; catchment rainfall must use the delineated `51,390.78 km²` basin mask.

## 4. Verification Commands
Run these from the repository root (`earlywarningflood/`) after any code or data changes:
```powershell
# Core unit & audit test suite (27 test files)
python -m pytest river_forecasting/tests/ -q

# Full Phase A/B research verification (when modifying benchmark/statistical pipelines)
python scripts/run_final_research_verification.py

# Rebuild unified dashboard JSON (when modifying UI data inputs or model outputs)
python ui/build_dashboard_data.py
```
