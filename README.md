# HydroNexus — Multi-Basin Short-Range River Stage Forecasting & Early Warning System (`CREST-M08`)

**HydroNexus** is a short-range (`+1h`, `+2h`, `+3h`) hydro-kinematic river stage forecasting, explainability, and operational early-warning platform evaluated across **7 gauging stations in 4 Maharashtra river basins**. It pairs causal regime-gated stage extrapolation (**`CREST-M08`**) with ISRO INSAT-3DS MOSDAC satellite precipitation, India-WRIS/NWDP gauge telemetry, and a 6-tab scientific command center.

---

## 1. System Overview

- **`CREST-M08` (Crest-Regime-Gated Extrapolation)**:
  - Datum-invariant short-range forecaster (`river_forecasting/src/crest_m08.py`) using curvature-adaptive geometric damping with $\gamma_t \in \{0.65, 0.30, 0.00\}$:
    - **Rising-Limb Surge ($\gamma_t = 0.65$)**: Opens during accelerating alluvial inflows ($d^2H/dt^2 > 2.0\text{ mm/h}^2$, $dH/dt \ge 25.0\text{ mm/h}$) to capture flood wave buildup ahead of persistence.
    - **Crest-Brake Regime ($\gamma_t = 0.30$)**: Engages upon crest roll-over inflection ($d^2H/dt^2 < -2.0\text{ mm/h}^2$) to damp peak overshoot relative to unconstrained linear/ML baselines.
    - **Hard Safety Lock ($\gamma_t = 0.00$)**: Enforces zero-extrapolation parity with `M01` Persistence at regulated reservoirs (`RESERVOIR_LOCK`) and whenever telemetry age exceeds **`3.0 hours`** (`STALE`).
- **Explainable AI (XAI) & What-If Decision Support**:
  - Decomposes `+3h` stage change ($\Delta H$) into `Current Momentum (dH/dt)`, `Upstream Rainfall Impulse`, and `Regime Gate Damping (γ_t)` alongside plain-English physical rationales, a 3D Three.js river channel view, and an interactive counterfactual simulator.
- **ISRO INSAT-3DS MOSDAC & India-WRIS/NWDP Telemetry**:
  - Integrates live/cached MOSDAC `3SIMG_L2B_HEM` catalog checks, Open-Meteo basin rainfall, and NWDP hourly river levels (`ui/live_mosdac_feed.py`, `/api/live-mosdac`) guarded by the `3.0h` freshness lock.
  - Builds upon the repository's foundational Copernicus DEM, JRC Global Surface Water, IMD gridded rainfall, and INSAT-3DS HEM extraction pipelines.

### Evaluated Stations & Basins (Maharashtra)

| Basin | Station(s) | Regime | `CREST-M08` Gate Mode |
| :--- | :--- | :--- | :--- |
| **Godavari** | `Vishnupuri Barrage` | Alluvial | Adaptive Alluvial Gate ($\gamma_t \in \{0.65, 0.50, 0.30\}$) |
| **Krishna** | `Shivade`, `Shigaon`, `Ankali Bridge` | Alluvial | Adaptive Alluvial Gate ($\gamma_t \in \{0.65, 0.50, 0.30\}$) |
| **Tapi** | `Suki Dam` | Reservoir | Reservoir Lock ($\gamma_t = 0.00$) |
| **Wainganga** | `Gosekhurd Dam` (upstream), `Pauni Bridge` (downstream) | Reservoir / Alluvial | Reservoir Lock at Dam ($\gamma_t = 0.00$); Alluvial Gate at Pauni |

---

## 2. Repository Structure

```text
├── river_forecasting/
│   ├── src/                # Core CrestM08Forecaster, live inference/weather, MOSDAC, Phase 1–6 pipelines
│   ├── tests/              # Automated unit & audit tests (test_crest_m08.py, test_research_dashboard_data.py, etc.)
│   └── outputs/            # Benchmark metrics (m08_benchmark_results.json) and Phase 1–6 experiment artifacts
├── ui/
│   ├── index.html          # 6-tab HydroNexus Command Center (Hydrograph & XAI, Replay, Research, Stations, Quality, Live MOSDAC)
│   ├── server.py           # Local HTTP server with /api/live-mosdac and no-store cache headers
│   ├── live_mosdac_feed.py # Live MOSDAC + NWDP telemetry aggregator with offline cache fallback
│   ├── research.js         # Interactive hydrographs, Three.js 3D channel, XAI waterfall, What-If simulator, LULC & global XAI
│   ├── research.css        # Scientific hairline control-room stylesheet
│   ├── research_data.json  # Verified 7-station benchmark & replay bundle
│   ├── assets/             # Web-ready Maharashtra LULC & basin map
│   └── vendor/             # Offline Three.js bundle (three.min.js)
├── scripts/                # Verification (verify_ui_numbers.py), NWDP/MOSDAC fetchers, GIS & 300-DPI figure generators
├── data/                   # Historical aligned datasets, MOSDAC rainfall series, spatial grids, and NWDP telemetry CSVs
├── report_figures/         # 300-DPI publication figures and 2-panel Maharashtra-to-basin DEM inset maps
├── qgis_exports/           # EPSG:4326 GeoJSON & CSV layers (hydronexus_stations, study_region_bbox)
├── docs/                   # Model comparison and benchmark integrity audit reports
├── config.json
└── requirements.txt
```

---

## 3. Quickstart & Verification

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Launch the HydroNexus Dashboard
```bash
python ui/server.py --port 8000
```
Open **`http://127.0.0.1:8000`** in your browser to inspect all 6 tabs (`Hydrograph & XAI`, `Forecast & Replay`, `Research Results`, `Stations & Basins`, `Data Quality & Limits`, and `Live MOSDAC`).

### 3. Verify Numerical Parity & Run Unit Tests
```bash
# Verify exact parity between ui/research_data.json and benchmark JSON outputs
python scripts/verify_ui_numbers.py

# Run the CREST-M08 and dashboard data parity test suite (32 tests)
pytest river_forecasting/tests/test_crest_m08.py river_forecasting/tests/test_research_dashboard_data.py -q
```
