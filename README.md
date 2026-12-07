# DriftShield — Satellite Ephemeris & Navigation Drift Correction

Production-grade prototype for **SIH25176 & SIH26168** focused on predicting LEO orbital/navigation drift errors in the **Radial, In-Track, Cross-Track (RIC)** frame and shrinking 95% uncertainty corridors across nominal propagation and GNSS/tracking blackouts.

## Architecture

```text
├── data/
│   ├── collect_tle_history.py   # CelesTrak + optional Space-Track TLE archiver, SGP4 + Astropy RIC math
│   ├── tle_archive/             # Archived TLE snapshots per NORAD ID
│   └── drift_dataset.csv        # Multi-horizon dataset with source_type & maneuver_flag
├── models/
│   ├── train_models.py          # Chronological train/val/test split; XGBoost & PyTorch LSTM models
│   ├── blackout_sim.py          # GNSS blackout simulator (15m, 60m, 180m, 360m)
│   └── artifacts/               # Saved XGBoost joblib, PyTorch .pt weights, scaler, evaluation_summary.json
├── api/
│   └── main.py                  # Typed FastAPI backend (/health, /satellites, /predict-drift, /blackout-sim, /metrics)
├── frontend/                    # React + Vite + TypeScript + CesiumJS (resium) mission-control UI
├── tests/
│   └── test_driftshield.py      # Unit & API smoke tests
└── requirements.txt
```

## Setup & Execution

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
Uses a strict chronological split (`65%` train / `15%` validation / `20%` test per satellite) and saves `xgb_ric_models.joblib`, `lstm_ric_model.pt`, `feature_scaler.joblib`, and `evaluation_summary.json`.

### 4. Start the Typed FastAPI Backend
```bash
uvicorn api.main:app --reload --port 8000
```
Endpoints: `GET /health`, `GET /satellites`, `GET /metrics`, `POST /predict-drift`, `POST /blackout-sim`.

### 5. Start the React + TypeScript + CesiumJS Frontend
```bash
cd frontend
npm install
npm run dev
```
Open `http://localhost:5173`.

## Verification
```bash
pytest -v
cd frontend && npx tsc --noEmit && npm run build
```

## Modeling Trade-offs & Limitations
- **TLE vs. POD Ground Truth:** Two-Line Elements (TLEs) are mean-element SGP4 fits with ~100 m–1 km baseline epoch uncertainty, whereas Precision Orbit Determination (POD) / GNSS ephemerides achieve sub-decimeter accuracy. Without POD truth, paired TLE propagation measures *self-consistent SGP4 drift* rather than absolute meter-level POD truth.
- **Historical Archive Access & Bootstrap Tagging:** Public CelesTrak GP endpoints only expose the latest TLE per NORAD ID; historical multi-epoch GP archives require Space-Track credentials (`SPACETRACK_USER`/`SPACETRACK_PASS`). Every row in `data/drift_dataset.csv` is explicitly tagged with `source_type` (`real_pair` vs. `bootstrap_synthetic`).
- **Maneuver & Outlier Jumps:** Active LEO spacecraft (e.g., ISS, Starlink, Sentinel-2A) perform drag-makeup and collision-avoidance burns that violate ballistic propagation assumptions. `collect_tle_history.py` flags potential maneuver/outlier jumps via `maneuver_flag` so downstream models and operators can treat impulsive burns separately from secular drag drift.
