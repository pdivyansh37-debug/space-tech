# DriftShield — Satellite Ephemeris & Navigation Drift Correction

> **Aligned with SIH25176 & SIH26168** | **Live Demo:** https://pdivyansh37-debug.github.io/space-tech/ | **Repository:** https://github.com/pdivyansh37-debug/space-tech

---

## 1. Aim & Core Problem

Low-Earth Orbit (LEO) spacecraft experience significant orbital propagation drift when relying on standard **SGP4 + Two-Line Elements (TLEs)**—especially under fluctuating atmospheric drag ($B^*$), solar/geomagnetic activity, and **GNSS or ground-tracking blackouts**. Uncompensated along-track (In-Track) drift grows super-linearly over `6h–72h` horizons, forcing operators to maintain overly wide **95% uncertainty corridors** and conservative collision-avoidance margins.

**DriftShield** solves this by:
1. **Predicting Radial, In-Track, and Cross-Track (RIC) drift errors** ahead of time using orbital mechanics features and recent drift history.
2. **Shrinking 95% orbital uncertainty corridors** during both nominal SGP4 propagation (`6h–72h`) and GNSS/tracking blackouts (`15m–360m`).
3. **Providing a mission-control UI** (CesiumJS 3D Earth + analytical corridor & RMSE benchmarks) for operators.

> **Scope Guardrail:** DriftShield is strictly focused on **orbital/navigation drift prediction and uncertainty corridor reduction** (no unrelated remote-sensing or asteroid modules).

---

## 2. Needed Outcomes & Verified Benchmarks

Evaluated on a **strictly chronological test split** (`train=980 | val=245 | test=315` future epochs across 7 LEO satellites: `ISS`, `HST`, `STARLINK-1007`, `SENTINEL-2A`, `TERRA`, `NOAA 19`, `LANDSAT 8`):

| Model | Radial RMSE | In-Track RMSE | Cross-Track RMSE | Total 3D RMSE | Total MAE | 95% Corridor |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Raw SGP4 (Baseline)** | 17.37 m | 1500.55 m | 26.59 m | **1500.89 m** | 561.22 m | Baseline |
| **XGBoost (Point + Quantile)** | 13.43 m | 882.85 m | 26.16 m | **883.34 m** (-41.1%) | 291.04 m | **-55.0% narrower** |
| **PyTorch LSTM (Sequence)** | 13.18 m | 1017.60 m | 25.34 m | **1018.00 m** (-32.2%) | 310.54 m | **-57.6% narrower** |

### Key Operational Outcomes
- **Multi-horizon drift forecasting (`6h–72h`):** Quantifies expected RIC bias and residual uncertainty bounds.
- **GNSS blackout resilience (`15m, 60m, 180m, 360m`):** Compares naive dead-reckoning drift against ML-assisted drift compensation.
- **Offline & GitHub Pages reliability:** Frontend automatically falls back to `frontend/public/demo-snapshot.json` when no live FastAPI backend is reachable.

---

## 3. System Architecture & File Map

```text
├── data/
│   ├── collect_tle_history.py   # CelesTrak + optional Space-Track TLE archiver, SGP4 + Astropy RIC math
│   ├── export_demo_snapshot.py  # Exports static demo-snapshot.json for GitHub Pages offline mode
│   ├── tle_archive/             # Archived TLE snapshots per NORAD ID
│   └── drift_dataset.csv        # Multi-horizon dataset tagged with source_type & maneuver_flag
├── models/
│   ├── train_models.py          # Chronological train/val/test split; XGBoost & PyTorch LSTM training
│   ├── blackout_sim.py          # GNSS blackout simulator (15m, 60m, 180m, 360m)
│   └── artifacts/               # Saved XGBoost joblib, PyTorch .pt weights, scaler, evaluation_summary.json
├── api/
│   └── main.py                  # Typed FastAPI backend (/health, /satellites, /predict-drift, /blackout-sim, /metrics)
├── frontend/                    # React + Vite + TypeScript + CesiumJS (resium) mission-control UI
│   ├── src/App.tsx              # Primary dashboard, horizon/blackout controls, RIC tables, static fallback
│   ├── src/components/
│   │   ├── OrbitGlobe.tsx       # 3D Dark-Mode CesiumJS Earth, SGP4 orbit track, 3D corridor envelopes
│   │   └── CorridorChart.tsx    # Interactive 2D SVG uncertainty corridor envelope chart
│   └── public/demo-snapshot.json
├── .github/workflows/
│   └── deploy-pages.yml         # Builds frontend/dist & deploys to GitHub Pages
├── tests/
│   └── test_driftshield.py      # Unit & API smoke tests (Astropy RIC, XGBoost+LSTM, blackout, FastAPI)
└── requirements.txt
```

---

## 4. Setup & Running Locally

### 1. Install Python Dependencies
```bash
pip install -r requirements.txt
```

### 2. Collect TLEs & Build RIC Drift Dataset
```bash
# Live CelesTrak (or Space-Track if SPACETRACK_USER & SPACETRACK_PASS are set):
python data/collect_tle_history.py

# Deterministic offline mode:
python data/collect_tle_history.py --offline
```
Outputs `data/drift_dataset.csv`, `data/satellites_catalog.json`, and `data/tle_archive/*.tle`.

### 3. Train & Benchmark XGBoost + PyTorch LSTM
```bash
python models/train_models.py
```
Saves `xgb_ric_models.joblib`, `lstm_ric_model.pt`, `feature_scaler.joblib`, and `evaluation_summary.json`.

### 4. Start the Typed FastAPI Backend
```bash
python -m uvicorn api.main:app --reload --port 8000
```
Endpoints: `GET /health`, `GET /satellites`, `GET /metrics`, `POST /predict-drift`, `POST /blackout-sim`.

### 5. Start the React + TypeScript + CesiumJS Frontend
```bash
cd frontend
npm install
npm run dev
```
Open `http://localhost:5173`.

### 6. Run Verification Tests
```bash
pytest -v
cd frontend && npx tsc --noEmit && npm run build
```

---

## 5. Modeling Trade-offs & Known Limitations

- **TLE vs. POD Ground Truth:** TLEs are mean-element SGP4 fits with ~100 m–1 km epoch uncertainty, whereas Precision Orbit Determination (POD) / GNSS ephemerides achieve sub-decimeter accuracy. Paired TLE propagation measures *self-consistent SGP4 drift* rather than absolute POD truth.
- **Historical Archive Access & Bootstrap Tagging:** Public unauthenticated CelesTrak GP endpoints only return the latest TLE per NORAD ID; historical GP archives require Space-Track credentials (`SPACETRACK_USER` / `SPACETRACK_PASS`). Every row in `data/drift_dataset.csv` is explicitly tagged with `source_type` (`real_pair` vs. `bootstrap_synthetic`).
- **Maneuver & Outlier Jumps:** Active spacecraft (e.g., `ISS`, `STARLINK-1007`, `SENTINEL-2A`) execute drag-makeup or collision-avoidance burns that violate ballistic drag assumptions. `collect_tle_history.py` flags impulsive jumps via `maneuver_flag`.

---

## 6. Roadmap — What More Can Be Done

1. **Live Space-Weather Ingestion (NOAA SWPC):** Fetch real-time $F_{10.7}$ solar flux and $K_p$/$A_p$ geomagnetic indices as dynamic model features to predict sudden thermospheric drag spikes.
2. **Real Space-Track Historical GP Pairs:** Configure `SPACETRACK_USER` / `SPACETRACK_PASS` in CI or local `.env` to train on multi-month `real_pair` TLE epochs instead of `bootstrap_synthetic`.
3. **Cloud-Hosted FastAPI Backend:** Deploy `api/main.py` to Render/Railway/Fly.io and set `VITE_API_BASE` in `.github/workflows/deploy-pages.yml` so the GitHub Pages UI queries live predictions instead of `demo-snapshot.json`.
4. **Maneuver Detection & Isolation:** Add a dedicated classifier/filter for `maneuver_flag == 1` epochs so station-keeping burns do not skew ballistic drag error bounds.
5. **Conjunction Screening ($P_c$ Metric):** Use the ML-shrunk 3D RIC covariance ellipsoid to compute false-alarm reduction in conjunction probability ($P_c$) against cataloged debris.
