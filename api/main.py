"""
DriftShield — Typed FastAPI Backend.

Endpoints:
- GET  /health
- GET  /satellites
- GET  /metrics
- POST /predict-drift  (and GET /predict-drift)
- POST /blackout-sim   (and GET /blackout-sim)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from core.cdm_engine import optimize_avoidance_maneuver, parse_ccsds_cdm
from data.collect_tle_history import (
    CATALOG_PATH,
    HORIZONS_HOURS,
    collect_all,
    propagate_orbit_geodetic,
)
from models.blackout_sim import simulate_blackout
from models.train_models import (
    SUMMARY_PATH,
    load_artifacts,
    predict_drift_for_features,
    train_and_evaluate,
)

app = FastAPI(
    title="DriftShield API",
    description="Satellite Ephemeris & Navigation Drift Correction API (SIH25176 & SIH26168)",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class HealthResponse(BaseModel):
    status: str
    service: str
    version: str


class PredictDriftRequest(BaseModel):
    norad_id: int = Field(..., description="NORAD catalog ID")
    horizon_hours: float = Field(24.0, ge=6.0, le=72.0, description="Prediction horizon in hours (6-72)")


class BlackoutSimRequest(BaseModel):
    norad_id: int = Field(..., description="NORAD catalog ID")
    duration_minutes: int = Field(60, ge=5, le=720, description="GNSS outage duration in minutes (5-720)")


class PlanManeuverRequest(BaseModel):
    cdm_text: str = Field(..., description="Raw CCSDS 508.0-B-1 CDM KVN content")
    hard_body_radius_m: float = Field(20.0, ge=1.0, le=500.0)
    pc_target: float = Field(1e-4, gt=1e-9, lt=1.0)
    spacecraft_mass_kg: float = Field(450.0, ge=1.0, le=500000.0)
    isp_s: float = Field(220.0, ge=10.0, le=5000.0)


class OrbitPoint(BaseModel):
    t_hours: float
    lat_deg: float
    lon_deg: float
    alt_km: float


class DriftPrediction(BaseModel):
    predicted_radial_m: float
    predicted_in_track_m: float
    predicted_cross_track_m: float
    predicted_magnitude_m: float
    lstm_magnitude_m: float
    lower_bound_m: float
    upper_bound_m: float
    baseline_corridor_m: float
    ml_corridor_m: float
    corridor_shrinkage_pct: float


class PredictDriftResponse(BaseModel):
    satellite: dict[str, Any]
    horizon_hours: float
    prediction: DriftPrediction
    corridor_curve: list[dict[str, Any]]
    orbit_track: list[OrbitPoint]
    evaluation_summary: dict[str, Any]


def _ensure_artifacts() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    if not CATALOG_PATH.exists():
        collect_all(use_live=False)
    catalog = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
    artifacts = load_artifacts()
    if SUMMARY_PATH.exists():
        summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    else:
        summary = train_and_evaluate()
    return catalog, artifacts, summary


def _find_satellite(catalog: dict[str, Any], norad_id: int) -> dict[str, Any]:
    for sat in catalog.get("satellites", []):
        if int(sat["norad_id"]) == int(norad_id):
            return sat
    raise HTTPException(status_code=404, detail=f"Satellite NORAD {norad_id} not found in catalog.")


def _build_drift_response(norad_id: int, horizon_hours: float) -> dict[str, Any]:
    catalog, artifacts, summary = _ensure_artifacts()
    sat = _find_satellite(catalog, norad_id)

    recent_24h = float(sat.get("recent_drift_24h_m", 250.0))
    sw = catalog.get("space_weather", {"f107_flux": 152.0, "kp_index": 2.33, "source": "fallback_nominal"})
    base_features = {
        "alt_km": float(sat["alt_km"]),
        "inc_deg": float(sat["inc_deg"]),
        "ecc": float(sat["ecc"]),
        "mean_motion": float(sat["mean_motion"]),
        "bstar": float(sat["bstar"]),
        "horizon_hours": float(horizon_hours),
        "f107_flux": float(sat.get("f107_flux", sw.get("f107_flux", 152.0))),
        "kp_index": float(sat.get("kp_index", sw.get("kp_index", 2.33))),
        "recent_drift_6h_m": recent_24h * 0.28,
        "recent_drift_12h_m": recent_24h * 0.52,
        "recent_drift_24h_m": recent_24h,
        "station_keeping": 1.0 if sat.get("station_keeping", True) else 0.0,
    }
    prediction = predict_drift_for_features(base_features, artifacts=artifacts)

    curve_horizons = sorted(set(HORIZONS_HOURS + [round(float(horizon_hours), 1)]))
    corridor_curve: list[dict[str, Any]] = []
    for h in curve_horizons:
        h_pred = predict_drift_for_features({**base_features, "horizon_hours": float(h)}, artifacts=artifacts)
        corridor_curve.append(
            {
                "horizon_hours": float(h),
                "predicted_radial_m": h_pred["predicted_radial_m"],
                "predicted_in_track_m": h_pred["predicted_in_track_m"],
                "predicted_cross_track_m": h_pred["predicted_cross_track_m"],
                "predicted_magnitude_m": h_pred["predicted_magnitude_m"],
                "lstm_magnitude_m": h_pred["lstm_magnitude_m"],
                "baseline_corridor_m": h_pred["baseline_corridor_m"],
                "ml_corridor_m": h_pred["ml_corridor_m"],
                "corridor_shrinkage_pct": h_pred["corridor_shrinkage_pct"],
            }
        )

    orbit_track = propagate_orbit_geodetic(sat["tle_line1"], sat["tle_line2"], duration_hours=2.0, steps=64)

    return {
        "satellite": {
            "norad_id": sat["norad_id"],
            "name": sat["name"],
            "regime": sat["regime"],
            "alt_km": sat["alt_km"],
            "inc_deg": sat["inc_deg"],
            "ecc": sat["ecc"],
            "bstar": sat["bstar"],
            "tle_source": sat["tle_source"],
            "epoch_utc": sat["epoch_utc"],
            "f107_flux": base_features["f107_flux"],
            "kp_index": base_features["kp_index"],
        },
        "space_weather": sw,
        "horizon_hours": float(horizon_hours),
        "prediction": prediction,
        "corridor_curve": corridor_curve,
        "orbit_track": orbit_track,
        "evaluation_summary": summary,
    }


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(status="ok", service="DriftShield API", version="2.0.0")


@app.get("/satellites")
def get_satellites() -> dict[str, Any]:
    catalog, _, summary = _ensure_artifacts()
    return {
        "generated_at_utc": catalog.get("generated_at_utc"),
        "space_weather": catalog.get("space_weather", {"f107_flux": 152.0, "kp_index": 2.33, "source": "fallback_nominal"}),
        "live_tle_count": catalog.get("live_tle_count", 0),
        "fallback_tle_count": catalog.get("fallback_tle_count", 0),
        "real_pair_rows": catalog.get("real_pair_rows", 0),
        "bootstrap_synthetic_rows": catalog.get("bootstrap_synthetic_rows", 0),
        "historical_epoch_note": catalog.get("historical_epoch_note", ""),
        "satellites": catalog.get("satellites", []),
        "evaluation_summary": summary,
    }


@app.get("/metrics")
def get_metrics() -> dict[str, Any]:
    _, _, summary = _ensure_artifacts()
    return summary


@app.post("/predict-drift", response_model=PredictDriftResponse)
def post_predict_drift(payload: PredictDriftRequest) -> dict[str, Any]:
    return _build_drift_response(payload.norad_id, payload.horizon_hours)


@app.get("/predict-drift", response_model=PredictDriftResponse)
def get_predict_drift(
    norad_id: int = Query(..., description="NORAD catalog ID"),
    horizon_hours: float = Query(24.0, ge=6.0, le=72.0),
) -> dict[str, Any]:
    return _build_drift_response(norad_id, horizon_hours)


@app.post("/blackout-sim")
def post_blackout_sim(payload: BlackoutSimRequest) -> dict[str, Any]:
    catalog, _, _ = _ensure_artifacts()
    sat = _find_satellite(catalog, payload.norad_id)
    return simulate_blackout(sat, duration_minutes=payload.duration_minutes)


@app.get("/blackout-sim")
def get_blackout_sim(
    norad_id: int = Query(..., description="NORAD catalog ID"),
    duration_minutes: int = Query(60, ge=5, le=720),
) -> dict[str, Any]:
    catalog, _, _ = _ensure_artifacts()
    sat = _find_satellite(catalog, norad_id)
    return simulate_blackout(sat, duration_minutes=duration_minutes)


@app.get("/cdm-samples")
def get_cdm_samples() -> dict[str, Any]:
    sample_dir = ROOT_DIR / "data" / "cdm_samples"
    samples = []
    if sample_dir.exists():
        for path in sorted(sample_dir.glob("*.cdm")):
            samples.append({"filename": path.name, "content": path.read_text(encoding="utf-8")})
    return {"samples": samples}


@app.post("/plan-maneuver")
def post_plan_maneuver(payload: PlanManeuverRequest) -> dict[str, Any]:
    try:
        event = parse_ccsds_cdm(payload.cdm_text)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return optimize_avoidance_maneuver(
        event,
        hard_body_radius_m=payload.hard_body_radius_m,
        pc_target=payload.pc_target,
        spacecraft_mass_kg=payload.spacecraft_mass_kg,
        isp_s=payload.isp_s,
    )
