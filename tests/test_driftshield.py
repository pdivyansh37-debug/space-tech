"""Unit and smoke tests for DriftShield v2 (Astropy RIC, XGBoost + PyTorch LSTM, Blackout, FastAPI)."""

from __future__ import annotations

import numpy as np
from fastapi.testclient import TestClient

from api.main import app
from core.cdm_engine import optimize_avoidance_maneuver, parse_ccsds_cdm
from data.collect_tle_history import collect_all, eci_to_ric, propagate_orbit_geodetic
from models.blackout_sim import simulate_blackout
from models.train_models import train_and_evaluate


def test_astropy_eci_to_ric_orthogonality() -> None:
    r_ref = np.array([6800.0, 0.0, 0.0])
    v_ref = np.array([0.0, 7.6, 0.0])
    r_pred = np.array([6801.0, 2.0, -0.5])
    ric = eci_to_ric(r_ref, v_ref, r_pred)
    assert np.allclose(ric, [1000.0, 2000.0, -500.0], atol=1e-6)


def test_collect_and_train_models() -> None:
    df, catalog = collect_all(use_live=False, num_epochs=20)
    assert len(df) > 0
    assert "source_type" in df.columns
    assert "maneuver_flag" in df.columns
    assert "f107_flux" in df.columns
    assert "kp_index" in df.columns
    assert len(catalog["satellites"]) == 7

    summary = train_and_evaluate()
    m = summary["models"]
    assert m["xgboost"]["total_rmse_m"] < m["raw_sgp4"]["total_rmse_m"]
    assert m["pytorch_lstm"]["total_rmse_m"] < m["raw_sgp4"]["total_rmse_m"]
    assert m["xgboost"]["corridor_shrinkage_pct"] > 0
    assert summary["conjunction_analysis"]["cov_volume_reduction_pct"] > 0
    assert summary["conformal_calibration"]["empirical_coverage_95_pct"] >= 80.0


def test_blackout_sim_360m() -> None:
    _, catalog = collect_all(use_live=False, num_epochs=20)
    sat = catalog["satellites"][0]
    res = simulate_blackout(sat, duration_minutes=360)
    assert res["duration_minutes"] == 360
    assert res["summary"]["rmse_ml_m"] < res["summary"]["rmse_naive_m"]
    assert res["summary"]["corridor_shrinkage_pct"] > 0


def test_geodetic_orbit_track() -> None:
    _, catalog = collect_all(use_live=False, num_epochs=10)
    sat = catalog["satellites"][0]
    pts = propagate_orbit_geodetic(sat["tle_line1"], sat["tle_line2"], duration_hours=1.5, steps=16)
    assert len(pts) == 17
    assert -90.0 <= pts[0]["lat_deg"] <= 90.0
    assert 150.0 <= pts[0]["alt_km"] <= 2000.0


def test_api_endpoints() -> None:
    client = TestClient(app)

    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"

    r_sats = client.get("/satellites")
    assert r_sats.status_code == 200
    sats = r_sats.json()["satellites"]
    assert len(sats) == 7

    r_metrics = client.get("/metrics")
    assert r_metrics.status_code == 200
    assert "xgboost" in r_metrics.json()["models"]
    assert "pytorch_lstm" in r_metrics.json()["models"]

    norad_id = sats[0]["norad_id"]
    r_pred = client.post("/predict-drift", json={"norad_id": norad_id, "horizon_hours": 24})
    assert r_pred.status_code == 200
    pred_json = r_pred.json()
    assert pred_json["prediction"]["ml_corridor_m"] < pred_json["prediction"]["baseline_corridor_m"]
    assert len(pred_json["orbit_track"]) > 10

    r_blk = client.post("/blackout-sim", json={"norad_id": norad_id, "duration_minutes": 180})
    assert r_blk.status_code == 200
    assert r_blk.json()["summary"]["final_ml_drift_m"] < r_blk.json()["summary"]["final_naive_drift_m"]

    r_samples = client.get("/cdm-samples")
    assert r_samples.status_code == 200
    samples = r_samples.json()["samples"]
    assert len(samples) >= 3

    iss_sample = next(s for s in samples if "iss_debris" in s["filename"])
    r_plan = client.post(
        "/plan-maneuver",
        json={"cdm_text": iss_sample["content"], "hard_body_radius_m": 20.0, "pc_target": 1e-4},
    )
    assert r_plan.status_code == 200
    plan = r_plan.json()
    assert plan["baseline"]["pc"] > 1e-4
    assert plan["recommended_burn"]["post_burn_pc"] <= 1e-4
    assert plan["recommended_burn"]["propellant_savings_vs_1h_pct"] > 0


def test_cdm_parser_and_foster_pc() -> None:
    from pathlib import Path

    cdm_text = Path("data/cdm_samples/iss_debris_high_risk.cdm").read_text(encoding="utf-8")
    ev = parse_ccsds_cdm(cdm_text)
    assert ev.object1.name == "ISS (ZARYA)"
    res = optimize_avoidance_maneuver(ev, hard_body_radius_m=20.0, pc_target=1e-4)
    assert res["maneuver_required"] is True
    assert res["recommended_burn"]["required_dv_m_s"] > 0
