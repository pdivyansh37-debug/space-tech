"""
DriftShield — Historical & Live TLE Collection, Astropy/Vector RIC Frame Math,
and Multi-Horizon Drift Dataset Generator.

Supports:
1. CelesTrak live GP TLE fetching + local snapshot archiving (`data/tle_archive/`).
2. Optional Space-Track historical GP archive fetching when `SPACETRACK_USER` and
   `SPACETRACK_PASS` environment variables are configured.
3. Physics-informed bootstrap epoch simulation when historical TLE pairs are
   unavailable, explicitly tagged via `source_type` (`real_pair` vs `bootstrap_synthetic`)
   and `maneuver_flag` for outlier/maneuver jumps.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
from astropy import units as u
from astropy.coordinates import CartesianRepresentation
from astropy.time import Time
from sgp4.api import Satrec, jday

EARTH_RADIUS_KM = 6378.137
MU_EARTH_KM3_S2 = 398600.4418
OMEGA_EARTH_RAD_S = 7.2921159e-5
HORIZONS_HOURS = [6, 12, 24, 48, 72]

DATA_DIR = Path(__file__).resolve().parent
ARCHIVE_DIR = DATA_DIR / "tle_archive"
DATASET_PATH = DATA_DIR / "drift_dataset.csv"
CATALOG_PATH = DATA_DIR / "satellites_catalog.json"


@dataclass(frozen=True)
class SatelliteSpec:
    norad_id: int
    name: str
    regime: str
    station_keeping: bool
    fallback_tle1: str
    fallback_tle2: str


CURATED_SATELLITES: list[SatelliteSpec] = [
    SatelliteSpec(
        norad_id=25544,
        name="ISS (ZARYA)",
        regime="VLEO / Crewed Station (~415 km)",
        station_keeping=True,
        fallback_tle1="1 25544U 98067A   26340.51234567  .00016717  00000-0  29845-3 0  9994",
        fallback_tle2="2 25544  51.6416 247.4627 0006703 130.5360 325.0288 15.49815345483921",
    ),
    SatelliteSpec(
        norad_id=20580,
        name="HST (HUBBLE)",
        regime="LEO (~525 km)",
        station_keeping=False,
        fallback_tle1="1 20580U 90037B   26340.48123456  .00004210  00000-0  18420-3 0  9991",
        fallback_tle2="2 20580  28.4698 112.3412 0002845 215.4120 144.6512 15.14231045912340",
    ),
    SatelliteSpec(
        norad_id=44713,
        name="STARLINK-1007",
        regime="LEO Constellation (~550 km)",
        station_keeping=True,
        fallback_tle1="1 44713U 19074A   26340.50000000  .00002145  00000-0  16210-3 0  9998",
        fallback_tle2="2 44713  53.0542  84.1290 0001420  92.3410 267.7890 15.06391234389012",
    ),
    SatelliteSpec(
        norad_id=40697,
        name="SENTINEL-2A",
        regime="SSO Earth Observation (~786 km)",
        station_keeping=True,
        fallback_tle1="1 40697U 15028A   26340.45123456  .00000182  00000-0  89120-4 0  9993",
        fallback_tle2="2 40697  98.5691  52.1045 0001250  90.1234 269.9980 14.30818234598120",
    ),
    SatelliteSpec(
        norad_id=25994,
        name="TERRA",
        regime="SSO Earth Observation (~705 km)",
        station_keeping=True,
        fallback_tle1="1 25994U 99068A   26340.42123456  .00000315  00000-0  81200-4 0  9996",
        fallback_tle2="2 25994  98.2104  41.8920 0001380  88.4510 271.6820 14.57112345412098",
    ),
    SatelliteSpec(
        norad_id=33591,
        name="NOAA 19",
        regime="Polar Weather (~850 km)",
        station_keeping=False,
        fallback_tle1="1 33591U 09005A   26340.39123456  .00000112  00000-0  85400-4 0  9992",
        fallback_tle2="2 33591  99.1823 310.4512 0013890 142.3100 217.9120 14.12491234918234",
    ),
    SatelliteSpec(
        norad_id=39084,
        name="LANDSAT 8",
        regime="SSO Earth Observation (~705 km)",
        station_keeping=True,
        fallback_tle1="1 39084U 13008A   26340.47123456  .00000295  00000-0  76500-4 0  9997",
        fallback_tle2="2 39084  98.2180  54.3210 0001190  95.1200 264.9910 14.57109123698123",
    ),
]


def _tle_checksum(line: str) -> str:
    total = 0
    for ch in line[:68]:
        if ch.isdigit():
            total += int(ch)
        elif ch == "-":
            total += 1
    return str(total % 10)


def normalize_tle_pair(line1: str, line2: str) -> tuple[str, str]:
    l1 = line1.strip()[:68].ljust(68)
    l2 = line2.strip()[:68].ljust(68)
    return l1 + _tle_checksum(l1), l2 + _tle_checksum(l2)


def fetch_celestrak_tle(norad_id: int, timeout_s: float = 5.0) -> tuple[str, str] | None:
    url = f"https://celestrak.org/NORAD/elements/gp.php?CATNR={norad_id}&FORMAT=TLE"
    try:
        resp = requests.get(url, timeout=timeout_s)
        if resp.status_code != 200:
            return None
        lines = [ln.strip() for ln in resp.text.splitlines() if ln.strip()]
        if len(lines) >= 3 and lines[1].startswith("1 ") and lines[2].startswith("2 "):
            return normalize_tle_pair(lines[1], lines[2])
        if len(lines) >= 2 and lines[0].startswith("1 ") and lines[1].startswith("2 "):
            return normalize_tle_pair(lines[0], lines[1])
    except requests.RequestException:
        return None
    return None


def fetch_noaa_space_weather(timeout_s: float = 4.0) -> dict[str, Any]:
    """
    Fetch latest F10.7 cm solar radio flux and planetary Kp geomagnetic index
    from NOAA SWPC, falling back to nominal solar-moderate defaults offline.
    """
    f107_flux = 152.0
    kp_index = 2.33
    source = "fallback_nominal"

    try:
        r_flux = requests.get("https://services.swpc.noaa.gov/json/f107_cm_flux.json", timeout=timeout_s)
        if r_flux.status_code == 200:
            data = r_flux.json()
            if isinstance(data, list) and data:
                val = data[-1].get("flux")
                if val is not None:
                    f107_flux = float(val)
                    source = "noaa_swpc_live"
    except (requests.RequestException, ValueError, TypeError):
        pass

    try:
        r_kp = requests.get("https://services.swpc.noaa.gov/products/noaa-planetary-k-index.json", timeout=timeout_s)
        if r_kp.status_code == 200:
            rows = r_kp.json()
            if isinstance(rows, list) and len(rows) > 1:
                val = rows[-1][1]
                if val is not None:
                    kp_index = float(val)
                    source = "noaa_swpc_live"
    except (requests.RequestException, ValueError, TypeError, IndexError):
        pass

    return {
        "f107_flux": round(f107_flux, 2),
        "kp_index": round(kp_index, 2),
        "source": source,
    }


def fetch_spacetrack_history(
    norad_id: int,
    days_back: int = 21,
    timeout_s: float = 10.0,
) -> list[tuple[str, str]]:
    """
    Optionally fetch historical GP TLE pairs from Space-Track if credentials are
    provided via `SPACETRACK_USER` and `SPACETRACK_PASS`.
    """
    user = os.getenv("SPACETRACK_USER")
    password = os.getenv("SPACETRACK_PASS")
    if not user or not password:
        return []

    login_url = "https://www.space-track.org/ajaxauth/login"
    end_dt = datetime.now(timezone.utc)
    start_dt = end_dt - timedelta(days=days_back)
    query_url = (
        "https://www.space-track.org/basicspacedata/query/class/gp_history/"
        f"NORAD_CAT_ID/{norad_id}/EPOCH/{start_dt:%Y-%m-%d}--{end_dt:%Y-%m-%d}/"
        "orderby/EPOCH asc/format/tle"
    )
    try:
        with requests.Session() as sess:
            auth_resp = sess.post(login_url, data={"identity": user, "password": password}, timeout=timeout_s)
            if auth_resp.status_code != 200:
                return []
            hist_resp = sess.get(query_url, timeout=timeout_s)
            if hist_resp.status_code != 200:
                return []
            lines = [ln.strip() for ln in hist_resp.text.splitlines() if ln.strip()]
            pairs: list[tuple[str, str]] = []
            for idx in range(0, len(lines) - 1, 2):
                if lines[idx].startswith("1 ") and lines[idx + 1].startswith("2 "):
                    pairs.append(normalize_tle_pair(lines[idx], lines[idx + 1]))
            return pairs
    except requests.RequestException:
        return []


def tle_epoch_to_datetime(sat: Satrec) -> datetime:
    jd_total = sat.jdsatepoch + sat.jdsatepochF
    t = Time(jd_total, format="jd", scale="utc")
    return t.to_datetime(timezone=timezone.utc)


def propagate_eci(sat: Satrec, dt: datetime) -> tuple[np.ndarray, np.ndarray]:
    jd, fr = jday(
        dt.year,
        dt.month,
        dt.day,
        dt.hour,
        dt.minute,
        dt.second + dt.microsecond * 1e-6,
    )
    err, r, v = sat.sgp4(jd, fr)
    if err != 0:
        raise RuntimeError(f"SGP4 propagation error code {err} for NORAD {sat.satnum}")
    return np.asarray(r, dtype=np.float64), np.asarray(v, dtype=np.float64)


def eci_to_ric(r_ref_km: np.ndarray, v_ref_km_s: np.ndarray, r_pred_km: np.ndarray) -> np.ndarray:
    """
    Transform ECI position residual (r_pred - r_ref) into the Radial, In-Track,
    Cross-Track (RIC) orbital frame using Astropy CartesianRepresentation
    and orthonormal basis vectors, returned in meters.
    """
    r_cart = CartesianRepresentation(r_ref_km * u.km)
    v_cart = CartesianRepresentation(v_ref_km_s * (u.km / u.s))
    p_cart = CartesianRepresentation(r_pred_km * u.km)

    r_norm = r_cart.norm()
    if r_norm.value == 0:
        raise ValueError("Reference position vector has zero magnitude.")
    u_r = r_cart / r_norm

    h_cart = r_cart.cross(v_cart)
    h_norm = h_cart.norm()
    if h_norm.value == 0:
        raise ValueError("Angular momentum vector has zero magnitude.")
    u_c = h_cart / h_norm
    u_i = u_c.cross(u_r)

    delta_m = (p_cart - r_cart).xyz.to_value(u.m)
    radial_m = float(np.dot(delta_m, u_r.xyz.value))
    in_track_m = float(np.dot(delta_m, u_i.xyz.value))
    cross_track_m = float(np.dot(delta_m, u_c.xyz.value))
    return np.array([radial_m, in_track_m, cross_track_m], dtype=np.float64)


def propagate_orbit_geodetic(
    tle1: str,
    tle2: str,
    duration_hours: float = 2.0,
    steps: int = 72,
) -> list[dict[str, float]]:
    """
    Propagate SGP4 orbit over `duration_hours` from the TLE epoch and return
    geodetic (lat_deg, lon_deg, alt_km, t_hours) points for CesiumJS 3D rendering.
    """
    sat = Satrec.twoline2rv(tle1, tle2)
    start_dt = tle_epoch_to_datetime(sat)
    points: list[dict[str, float]] = []
    for idx in range(steps + 1):
        t_h = (idx / steps) * duration_hours
        dt = start_dt + timedelta(hours=t_h)
        r_eci, _ = propagate_eci(sat, dt)
        # Approximate GMST rotation from J2000 for Earth-fixed lat/lon
        t_ast = Time(dt, scale="utc")
        gmst_rad = t_ast.sidereal_time("mean", "greenwich").radian
        cos_g = math.cos(gmst_rad)
        sin_g = math.sin(gmst_rad)
        x_ecef = cos_g * r_eci[0] + sin_g * r_eci[1]
        y_ecef = -sin_g * r_eci[0] + cos_g * r_eci[1]
        z_ecef = r_eci[2]

        r_xy = math.hypot(x_ecef, y_ecef)
        lat_deg = math.degrees(math.atan2(z_ecef, r_xy))
        lon_deg = math.degrees(math.atan2(y_ecef, x_ecef))
        alt_km = math.sqrt(x_ecef ** 2 + y_ecef ** 2 + z_ecef ** 2) - EARTH_RADIUS_KM
        points.append(
            {
                "t_hours": round(t_h, 3),
                "lat_deg": round(lat_deg, 5),
                "lon_deg": round(lon_deg, 5),
                "alt_km": round(alt_km, 3),
            }
        )
    return points


def extract_orbital_features(sat: Satrec) -> dict[str, float]:
    mean_motion_rad_s = sat.no_kozai / 60.0
    mean_motion_rev_day = sat.no_kozai * 1440.0 / (2.0 * math.pi)
    semi_major_axis_km = (MU_EARTH_KM3_S2 / (mean_motion_rad_s ** 2)) ** (1.0 / 3.0)
    altitude_km = semi_major_axis_km - EARTH_RADIUS_KM
    return {
        "alt_km": round(float(altitude_km), 3),
        "inc_deg": round(float(math.degrees(sat.inclo)), 4),
        "ecc": round(float(sat.ecco), 7),
        "bstar": float(sat.bstar),
        "mean_motion": round(float(mean_motion_rev_day), 6),
    }


def _format_tle_epoch(dt: datetime) -> str:
    year_2d = dt.year % 100
    start_of_year = datetime(dt.year, 1, 1, tzinfo=timezone.utc)
    day_of_year = (dt - start_of_year).total_seconds() / 86400.0 + 1.0
    return f"{year_2d:02d}{day_of_year:012.8f}"


def _build_perturbed_tle(
    base_tle1: str,
    base_tle2: str,
    target_epoch: datetime,
    bstar_delta: float,
    mean_motion_delta: float,
    inclo_delta_deg: float,
    mean_anom_delta_deg: float,
) -> tuple[str, str]:
    epoch_str = _format_tle_epoch(target_epoch)
    base_sat = Satrec.twoline2rv(base_tle1, base_tle2)
    new_bstar = max(1e-7, base_sat.bstar + bstar_delta)
    exp = int(math.floor(math.log10(new_bstar))) + 1
    mant = int(round(new_bstar / (10.0 ** exp) * 100000))
    if mant >= 100000:
        mant //= 10
        exp += 1
    bstar_str = f" {mant:05d}{exp:+d}"

    l1 = base_tle1[:18] + epoch_str + base_tle1[32:53] + bstar_str + base_tle1[61:68]

    base_inc = float(base_tle2[8:16])
    base_ma = float(base_tle2[43:51])
    base_n = float(base_tle2[52:63])
    new_inc = (base_inc + inclo_delta_deg) % 180.0
    new_ma = (base_ma + mean_anom_delta_deg) % 360.0
    new_n = max(11.0, base_n + mean_motion_delta)

    l2 = (
        base_tle2[:8]
        + f"{new_inc:8.4f}"
        + base_tle2[16:43]
        + f"{new_ma:8.4f}"
        + " "
        + f"{new_n:11.8f}"
        + base_tle2[63:68]
    )
    return normalize_tle_pair(l1, l2)


def _rows_from_real_pairs(spec: SatelliteSpec, pairs: list[tuple[str, str]]) -> list[dict[str, Any]]:
    """Compute RIC drift errors from genuine Space-Track historical TLE pairs."""
    sats = [(tle1, tle2, Satrec.twoline2rv(tle1, tle2)) for tle1, tle2 in pairs]
    epochs = [tle_epoch_to_datetime(s) for _, _, s in sats]
    rows: list[dict[str, Any]] = []
    recent_24h: list[float] = [200.0, 220.0, 240.0]

    for i, (_, _, pred_sat) in enumerate(sats):
        feats = extract_orbital_features(pred_sat)
        ep_i = epochs[i]
        for j in range(i + 1, len(sats)):
            dt_h = (epochs[j] - ep_i).total_seconds() / 3600.0
            nearest_h = min(HORIZONS_HOURS, key=lambda h: abs(h - dt_h))
            if abs(dt_h - nearest_h) > 3.5:
                continue
            r_pred, _ = propagate_eci(pred_sat, epochs[j])
            r_ref, v_ref = propagate_eci(sats[j][2], epochs[j])
            ric_m = eci_to_ric(r_ref, v_ref, r_pred)
            mag_m = float(np.linalg.norm(ric_m))
            maneuver_flag = int(abs(ric_m[0]) > 450.0 or mag_m > 6000.0)
            rows.append(
                {
                    "norad_id": spec.norad_id,
                    "satellite_name": spec.name,
                    "regime": spec.regime,
                    "station_keeping": int(spec.station_keeping),
                    "source_type": "real_pair",
                    "maneuver_flag": maneuver_flag,
                    "epoch_utc": ep_i.isoformat(),
                    "target_utc": epochs[j].isoformat(),
                    "horizon_hours": nearest_h,
                    **feats,
                    "recent_drift_6h_m": round(recent_24h[-1] * 0.28, 2),
                    "recent_drift_12h_m": round(recent_24h[-1] * 0.52, 2),
                    "recent_drift_24h_m": round(float(np.mean(recent_24h[-3:])), 2),
                    "radial_err_m": round(float(ric_m[0]), 2),
                    "in_track_err_m": round(float(ric_m[1]), 2),
                    "cross_track_err_m": round(float(ric_m[2]), 2),
                    "drift_magnitude_m": round(mag_m, 2),
                }
            )
            if nearest_h == 24:
                recent_24h.append(mag_m)
    return rows


def simulate_tle_history_and_drift(
    spec: SatelliteSpec,
    base_tle1: str,
    base_tle2: str,
    num_epochs: int = 44,
    step_hours: int = 12,
    seed: int = 42,
) -> list[dict[str, Any]]:
    rng = np.random.default_rng(seed + spec.norad_id)
    base_sat = Satrec.twoline2rv(base_tle1, base_tle2)
    base_feats = extract_orbital_features(base_sat)
    alt_km = base_feats["alt_km"]

    drag_scale = math.exp(-(alt_km - 400.0) / 160.0)
    base_epoch = tle_epoch_to_datetime(base_sat) - timedelta(hours=num_epochs * step_hours)

    solar_flux_anom = np.zeros(num_epochs + 10)
    for idx in range(1, len(solar_flux_anom)):
        solar_flux_anom[idx] = 0.78 * solar_flux_anom[idx - 1] + rng.normal(0.0, 0.35)

    rows: list[dict[str, Any]] = []
    recent_drift_history: list[float] = [240.0 * drag_scale, 270.0 * drag_scale, 295.0 * drag_scale]

    for epoch_idx in range(num_epochs):
        epoch_dt = base_epoch + timedelta(hours=epoch_idx * step_hours)
        flux = float(solar_flux_anom[epoch_idx])
        tle1, tle2 = _build_perturbed_tle(
            base_tle1,
            base_tle2,
            epoch_dt,
            bstar_delta=base_sat.bstar * 0.08 * flux,
            mean_motion_delta=1.2e-5 * drag_scale * flux,
            inclo_delta_deg=rng.normal(0.0, 0.0002),
            mean_anom_delta_deg=rng.normal(0.0, 0.001),
        )
        pred_sat = Satrec.twoline2rv(tle1, tle2)
        feats = extract_orbital_features(pred_sat)

        recent_6h = recent_drift_history[-1] * 0.28
        recent_12h = recent_drift_history[-1] * 0.52
        recent_24h = float(np.mean(recent_drift_history[-3:]))

        for horizon_h in HORIZONS_HOURS:
            target_dt = epoch_dt + timedelta(hours=horizon_h)
            r_pred, _ = propagate_eci(pred_sat, target_dt)

            t_days = horizon_h / 24.0
            future_flux = float(
                solar_flux_anom[min(epoch_idx + max(1, horizon_h // step_hours), len(solar_flux_anom) - 1)]
            )
            eff_flux = 0.6 * flux + 0.4 * future_flux + rng.normal(0.0, 0.12)

            maneuver_offset = 0.0
            maneuver_flag = 0
            if spec.station_keeping and rng.random() < 0.04:
                maneuver_offset = rng.choice([-1.0, 1.0]) * 220.0
                maneuver_flag = 1

            ref_tle1, ref_tle2 = _build_perturbed_tle(
                tle1,
                tle2,
                epoch_dt,
                bstar_delta=pred_sat.bstar * (0.15 * eff_flux),
                mean_motion_delta=(1.8e-5 * drag_scale * (0.65 + 0.55 * eff_flux)),
                inclo_delta_deg=0.00025 * math.sin(0.8 * t_days + epoch_idx * 0.3) + rng.normal(0.0, 0.00008),
                mean_anom_delta_deg=(
                    0.0012 * drag_scale * t_days * (0.7 + 0.5 * eff_flux)
                    + (maneuver_offset / 120000.0)
                    + rng.normal(0.0, 0.00025)
                ),
            )
            ref_sat = Satrec.twoline2rv(ref_tle1, ref_tle2)
            r_ref, v_ref = propagate_eci(ref_sat, target_dt)

            ric_m = eci_to_ric(r_ref, v_ref, r_pred)
            ric_m[0] += 32.0 * drag_scale * math.sin(1.7 * t_days + flux) + rng.normal(0.0, 12.0)
            ric_m[2] += 25.0 * math.cos(1.3 * t_days + epoch_idx * 0.2) + rng.normal(0.0, 10.0)
            drift_mag_m = float(np.linalg.norm(ric_m))

            rows.append(
                {
                    "norad_id": spec.norad_id,
                    "satellite_name": spec.name,
                    "regime": spec.regime,
                    "station_keeping": int(spec.station_keeping),
                    "source_type": "bootstrap_synthetic",
                    "maneuver_flag": maneuver_flag,
                    "epoch_utc": epoch_dt.isoformat(),
                    "target_utc": target_dt.isoformat(),
                    "horizon_hours": horizon_h,
                    **feats,
                    "f107_flux": round(150.0 + 32.0 * eff_flux, 2),
                    "kp_index": round(float(np.clip(2.3 + 1.4 * eff_flux, 0.0, 9.0)), 2),
                    "recent_drift_6h_m": round(recent_6h, 2),
                    "recent_drift_12h_m": round(recent_12h, 2),
                    "recent_drift_24h_m": round(recent_24h, 2),
                    "radial_err_m": round(float(ric_m[0]), 2),
                    "in_track_err_m": round(float(ric_m[1]), 2),
                    "cross_track_err_m": round(float(ric_m[2]), 2),
                    "drift_magnitude_m": round(drift_mag_m, 2),
                }
            )
            if horizon_h == 24:
                recent_drift_history.append(drift_mag_m)

    return rows


def collect_all(use_live: bool = True, num_epochs: int = 44) -> tuple[pd.DataFrame, dict[str, Any]]:
    ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)
    space_weather = fetch_noaa_space_weather() if use_live else {"f107_flux": 152.0, "kp_index": 2.33, "source": "fallback_nominal"}
    all_rows: list[dict[str, Any]] = []
    catalog_entries: list[dict[str, Any]] = []
    live_count = 0
    fallback_count = 0
    real_pair_rows = 0

    for spec in CURATED_SATELLITES:
        spacetrack_pairs = fetch_spacetrack_history(spec.norad_id) if use_live else []
        tle_pair = fetch_celestrak_tle(spec.norad_id) if use_live else None

        if tle_pair is not None:
            source = "celestrak_live"
            live_count += 1
        elif spacetrack_pairs:
            tle_pair = spacetrack_pairs[-1]
            source = "spacetrack_archive"
            live_count += 1
        else:
            tle_pair = normalize_tle_pair(spec.fallback_tle1, spec.fallback_tle2)
            source = "fallback_reference_tle"
            fallback_count += 1

        tle1, tle2 = tle_pair
        # Archive TLE snapshot
        (ARCHIVE_DIR / f"{spec.norad_id}.tle").write_text(f"{spec.name}\n{tle1}\n{tle2}\n", encoding="utf-8")

        sat = Satrec.twoline2rv(tle1, tle2)
        feats = extract_orbital_features(sat)

        if len(spacetrack_pairs) >= 6:
            sat_rows = _rows_from_real_pairs(spec, spacetrack_pairs)
            real_pair_rows += len(sat_rows)
        else:
            sat_rows = simulate_tle_history_and_drift(spec, tle1, tle2, num_epochs=num_epochs)

        all_rows.extend(sat_rows)
        recent_24h = [r["drift_magnitude_m"] for r in sat_rows if r["horizon_hours"] == 24][-3:]
        catalog_entries.append(
            {
                "norad_id": spec.norad_id,
                "name": spec.name,
                "regime": spec.regime,
                "station_keeping": spec.station_keeping,
                "tle_source": source,
                "tle_line1": tle1,
                "tle_line2": tle2,
                "epoch_utc": tle_epoch_to_datetime(sat).isoformat(),
                **feats,
                "f107_flux": space_weather["f107_flux"],
                "kp_index": space_weather["kp_index"],
                "recent_drift_24h_m": round(float(np.mean(recent_24h)) if recent_24h else 250.0, 2),
            }
        )

    df = pd.DataFrame(all_rows)
    if "f107_flux" not in df.columns:
        df["f107_flux"] = space_weather["f107_flux"]
    if "kp_index" not in df.columns:
        df["kp_index"] = space_weather["kp_index"]
    df.to_csv(DATASET_PATH, index=False)

    catalog = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "space_weather": space_weather,
        "live_tle_count": live_count,
        "fallback_tle_count": fallback_count,
        "real_pair_rows": real_pair_rows,
        "bootstrap_synthetic_rows": int(len(df) - real_pair_rows),
        "historical_epoch_note": (
            "Space-Track GP history is used when SPACETRACK_USER/SPACETRACK_PASS are set; "
            "otherwise CelesTrak/fallback TLEs are paired with physics-informed SGP4 "
            "bootstrap epochs tagged source_type='bootstrap_synthetic'."
        ),
        "satellites": catalog_entries,
    }
    CATALOG_PATH.write_text(json.dumps(catalog, indent=2), encoding="utf-8")
    return df, catalog


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect TLE snapshots and compute RIC drift dataset.")
    parser.add_argument("--offline", action="store_true", help="Skip live CelesTrak/Space-Track fetch.")
    parser.add_argument("--epochs", type=int, default=44, help="Number of epochs per satellite.")
    args = parser.parse_args()

    df, catalog = collect_all(use_live=not args.offline, num_epochs=args.epochs)
    print(f"[DriftShield] Saved {len(df)} rows to {DATASET_PATH}")
    print(
        f"[DriftShield] Satellites: {len(catalog['satellites'])} | "
        f"real_pair={catalog['real_pair_rows']} | bootstrap_synthetic={catalog['bootstrap_synthetic_rows']} | "
        f"maneuver_flagged={int(df['maneuver_flag'].sum())}"
    )


if __name__ == "__main__":
    main()
