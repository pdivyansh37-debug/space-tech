"""
DriftShield — CCSDS Conjunction Data Message (CDM) Parser, Foster 2D Pc
Quadrature, and Clohessy-Wiltshire / Tsiolkovsky Maneuver Optimizer.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

MU_EARTH_M3_S2 = 3.986004418e14
G0_M_S2 = 9.80665


@dataclass
class CdmObjectState:
    name: str
    object_designator: str
    r_eci_m: np.ndarray  # [X, Y, Z] in meters
    v_eci_m_s: np.ndarray  # [X_DOT, Y_DOT, Z_DOT] in m/s
    cov_rtn_3x3: np.ndarray  # 3x3 position covariance in RTN (m^2)


@dataclass
class CdmEvent:
    message_id: str
    tca_utc: str
    miss_distance_m: float
    rel_pos_rtn_m: np.ndarray
    rel_vel_rtn_m_s: np.ndarray
    object1: CdmObjectState
    object2: CdmObjectState


def _parse_kv_lines(text: str) -> tuple[dict[str, str], dict[str, str], dict[str, str]]:
    """Parse CCSDS KVN text into (header_meta, obj1_kv, obj2_kv)."""
    header: dict[str, str] = {}
    obj1: dict[str, str] = {}
    obj2: dict[str, str] = {}
    section = "HEADER"

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("COMMENT"):
            continue
        if "=" not in line:
            continue
        key, val = [part.strip() for part in line.split("=", 1)]
        # Strip trailing units like [m], [m/s], [m**2]
        if "[" in val:
            val = val.split("[", 1)[0].strip()

        if key == "OBJECT":
            if val.upper() == "OBJECT1":
                section = "OBJECT1"
                continue
            elif val.upper() == "OBJECT2":
                section = "OBJECT2"
                continue

        if section == "HEADER":
            header[key] = val
        elif section == "OBJECT1":
            obj1[key] = val
        else:
            obj2[key] = val

    return header, obj1, obj2


def _extract_object_state(kv: dict[str, str], default_name: str) -> CdmObjectState:
    def _f(k: str, default: float = 0.0) -> float:
        return float(kv.get(k, default))

    # CCSDS CDM positions are typically in km or m; detect km if |r| < 1e5
    x, y, z = _f("X", 6800.0), _f("Y", 0.0), _f("Z", 0.0)
    vx, vy, vz = _f("X_DOT", 0.0), _f("Y_DOT", 7.6), _f("Z_DOT", 0.0)
    pos_scale = 1000.0 if max(abs(x), abs(y), abs(z)) < 100000.0 else 1.0
    vel_scale = 1000.0 if max(abs(vx), abs(vy), abs(vz)) < 50.0 else 1.0

    r_eci = np.array([x * pos_scale, y * pos_scale, z * pos_scale], dtype=np.float64)
    v_eci = np.array([vx * vel_scale, vy * vel_scale, vz * vel_scale], dtype=np.float64)

    c_rr = max(1.0, _f("CR_R", 100.0))
    c_tr = _f("CT_R", 0.0)
    c_tt = max(1.0, _f("CT_T", 2500.0))
    c_nr = _f("CN_R", 0.0)
    c_nt = _f("CN_T", 0.0)
    c_nn = max(1.0, _f("CN_N", 100.0))

    cov = np.array(
        [
            [c_rr, c_tr, c_nr],
            [c_tr, c_tt, c_nt],
            [c_nr, c_nt, c_nn],
        ],
        dtype=np.float64,
    )
    return CdmObjectState(
        name=kv.get("OBJECT_NAME", default_name),
        object_designator=kv.get("OBJECT_DESIGNATOR", "00000"),
        r_eci_m=r_eci,
        v_eci_m_s=v_eci,
        cov_rtn_3x3=cov,
    )


def parse_ccsds_cdm(text: str) -> CdmEvent:
    """Parse a CCSDS 508.0-B-1 Conjunction Data Message (KVN format)."""
    header, obj1_kv, obj2_kv = _parse_kv_lines(text)
    if not obj1_kv or not obj2_kv:
        raise ValueError("Invalid CCSDS CDM: missing OBJECT1 or OBJECT2 sections.")

    obj1 = _extract_object_state(obj1_kv, "PRIMARY")
    obj2 = _extract_object_state(obj2_kv, "SECONDARY")

    rel_r = np.array(
        [
            float(header.get("RELATIVE_POSITION_R", 0.0)),
            float(header.get("RELATIVE_POSITION_T", 0.0)),
            float(header.get("RELATIVE_POSITION_N", 0.0)),
        ],
        dtype=np.float64,
    )
    rel_v = np.array(
        [
            float(header.get("RELATIVE_VELOCITY_R", 0.0)),
            float(header.get("RELATIVE_VELOCITY_T", 0.0)),
            float(header.get("RELATIVE_VELOCITY_N", 0.0)),
        ],
        dtype=np.float64,
    )

    miss_m = float(header.get("MISS_DISTANCE", np.linalg.norm(rel_r)))
    if miss_m <= 0.0 and np.linalg.norm(rel_r) > 0:
        miss_m = float(np.linalg.norm(rel_r))

    return CdmEvent(
        message_id=header.get("MESSAGE_ID", "CDM-UNKNOWN"),
        tca_utc=header.get("TCA", "2026-12-12T00:00:00Z"),
        miss_distance_m=miss_m,
        rel_pos_rtn_m=rel_r,
        rel_vel_rtn_m_s=rel_v,
        object1=obj1,
        object2=obj2,
    )


def compute_foster_pc_2d(
    rel_pos_rtn_m: np.ndarray,
    rel_vel_rtn_m_s: np.ndarray,
    cov1_rtn: np.ndarray,
    cov2_rtn: np.ndarray,
    hard_body_radius_m: float = 20.0,
    n_radial: int = 24,
    n_theta: int = 48,
) -> dict[str, Any]:
    """
    Project 3D combined RTN covariance into the 2D encounter (B-plane) normal to
    relative velocity and integrate the 2D Gaussian PDF over the circular
    hard-body disk using polar midpoint quadrature (Foster 1992).
    """
    cov_comb = cov1_rtn + cov2_rtn
    v_norm = float(np.linalg.norm(rel_vel_rtn_m_s))
    if v_norm < 1e-3:
        # Fallback encounter normal along In-Track if relative velocity is zero
        u_v = np.array([0.0, 1.0, 0.0])
    else:
        u_v = rel_vel_rtn_m_s / v_norm

    # Orthonormal basis (u_x, u_y) in the B-plane perpendicular to u_v
    ref_axis = np.array([1.0, 0.0, 0.0]) if abs(u_v[0]) < 0.9 else np.array([0.0, 0.0, 1.0])
    u_x = np.cross(ref_axis, u_v)
    u_x = u_x / np.linalg.norm(u_x)
    u_y = np.cross(u_v, u_x)
    u_y = u_y / np.linalg.norm(u_y)

    basis_2d = np.vstack([u_x, u_y])  # (2, 3)
    b_vec = basis_2d @ rel_pos_rtn_m  # (2,)
    cov_2d = basis_2d @ cov_comb @ basis_2d.T  # (2, 2)
    cov_2d = 0.5 * (cov_2d + cov_2d.T) + np.eye(2) * 1e-3

    det_c = float(np.linalg.det(cov_2d))
    inv_c = np.linalg.inv(cov_2d)
    mahal_dist = float(np.sqrt(max(0.0, float(b_vec.T @ inv_c @ b_vec))))

    # Polar quadrature over disk r in [0, R_HBR], theta in [0, 2*pi]
    dr = hard_body_radius_m / n_radial
    dtheta = (2.0 * math.pi) / n_theta
    r_pts = (np.arange(n_radial) + 0.5) * dr
    th_pts = (np.arange(n_theta) + 0.5) * dtheta
    rr, tt = np.meshgrid(r_pts, th_pts, indexing="ij")

    dx = rr * np.cos(tt) - b_vec[0]
    dy = rr * np.sin(tt) - b_vec[1]
    quad_form = inv_c[0, 0] * (dx ** 2) + 2.0 * inv_c[0, 1] * dx * dy + inv_c[1, 1] * (dy ** 2)
    pdf = (1.0 / (2.0 * math.pi * math.sqrt(det_c))) * np.exp(-0.5 * quad_form)
    pc = float(np.sum(pdf * rr) * dr * dtheta)
    pc = min(1.0, max(0.0, pc))

    eigvals, eigvecs = np.linalg.eigh(cov_2d)
    eigvals = np.maximum(eigvals, 1e-3)
    sigma_minor_m = float(math.sqrt(eigvals[0]))
    sigma_major_m = float(math.sqrt(eigvals[1]))
    angle_rad = float(math.atan2(eigvecs[1, 1], eigvecs[0, 1]))

    return {
        "pc": pc,
        "b_plane_miss_m": [round(float(b_vec[0]), 2), round(float(b_vec[1]), 2)],
        "b_plane_miss_mag_m": round(float(np.linalg.norm(b_vec)), 2),
        "mahalanobis_sigma": round(mahal_dist, 3),
        "sigma_major_m": round(sigma_major_m, 2),
        "sigma_minor_m": round(sigma_minor_m, 2),
        "ellipse_angle_deg": round(math.degrees(angle_rad), 2),
    }


def optimize_avoidance_maneuver(
    event: CdmEvent,
    hard_body_radius_m: float = 20.0,
    pc_target: float = 1e-4,
    spacecraft_mass_kg: float = 450.0,
    isp_s: float = 220.0,
) -> dict[str, Any]:
    """
    Evaluate tangential (In-Track) avoidance burns across lead times
    {1h, 3h, 6h, 12h, 18h, 24h} prior to TCA using Clohessy-Wiltshire secular
    along-track phasing and Tsiolkovsky propellant consumption.
    """
    baseline = compute_foster_pc_2d(
        event.rel_pos_rtn_m,
        event.rel_vel_rtn_m_s,
        event.object1.cov_rtn_3x3,
        event.object2.cov_rtn_3x3,
        hard_body_radius_m=hard_body_radius_m,
    )

    r_mag_m = max(6.5e6, float(np.linalg.norm(event.object1.r_eci_m)))
    mean_motion_rad_s = math.sqrt(MU_EARTH_M3_S2 / (r_mag_m ** 3))

    lead_hours_list = [1.0, 3.0, 6.0, 12.0, 18.0, 24.0]
    dv_grid = np.linspace(0.005, 1.5, 160)
    trade_curve: list[dict[str, Any]] = []

    for lead_h in lead_hours_list:
        dt_s = lead_h * 3600.0
        best_dv = None
        best_pc = baseline["pc"]
        best_miss = event.miss_distance_m

        # Test both posigrade (+dv_T) and retrograde (-dv_T) to pick lower fuel burn
        for sign in (1.0, -1.0):
            for dv in dv_grid:
                dv_signed = sign * float(dv)
                # Clohessy-Wiltshire along-track phasing & radial offset at TCA
                delta_r_r = (2.0 * dv_signed / mean_motion_rad_s) * (1.0 - math.cos(mean_motion_rad_s * dt_s))
                delta_r_t = -3.0 * dv_signed * dt_s + (4.0 * dv_signed / mean_motion_rad_s) * math.sin(mean_motion_rad_s * dt_s)
                shifted_rel = event.rel_pos_rtn_m + np.array([delta_r_r, delta_r_t, 0.0])
                res = compute_foster_pc_2d(
                    shifted_rel,
                    event.rel_vel_rtn_m_s,
                    event.object1.cov_rtn_3x3,
                    event.object2.cov_rtn_3x3,
                    hard_body_radius_m=hard_body_radius_m,
                )
                if res["pc"] <= pc_target:
                    if best_dv is None or abs(dv_signed) < abs(best_dv):
                        best_dv = dv_signed
                        best_pc = res["pc"]
                        best_miss = float(np.linalg.norm(shifted_rel))
                    break

        if best_dv is None:
            best_dv = 1.5
            delta_r_t = -3.0 * best_dv * dt_s
            shifted_rel = event.rel_pos_rtn_m + np.array([0.0, delta_r_t, 0.0])
            res = compute_foster_pc_2d(
                shifted_rel,
                event.rel_vel_rtn_m_s,
                event.object1.cov_rtn_3x3,
                event.object2.cov_rtn_3x3,
                hard_body_radius_m=hard_body_radius_m,
            )
            best_pc = res["pc"]
            best_miss = float(np.linalg.norm(shifted_rel))

        prop_kg = spacecraft_mass_kg * (1.0 - math.exp(-abs(best_dv) / (isp_s * G0_M_S2)))
        trade_curve.append(
            {
                "lead_hours": lead_h,
                "required_dv_m_s": round(abs(best_dv), 4),
                "burn_direction": "Posigrade (+T)" if best_dv >= 0 else "Retrograde (-T)",
                "propellant_kg": round(prop_kg, 4),
                "post_burn_pc": best_pc,
                "post_burn_miss_m": round(best_miss, 1),
            }
        )

    optimal = min(trade_curve, key=lambda x: x["required_dv_m_s"])
    emergency_1h = trade_curve[0]
    savings_pct = (
        (emergency_1h["propellant_kg"] - optimal["propellant_kg"]) / emergency_1h["propellant_kg"] * 100.0
        if emergency_1h["propellant_kg"] > 0
        else 0.0
    )

    return {
        "message_id": event.message_id,
        "tca_utc": event.tca_utc,
        "object1_name": event.object1.name,
        "object2_name": event.object2.name,
        "miss_distance_m": round(event.miss_distance_m, 2),
        "pc_target": pc_target,
        "baseline": baseline,
        "maneuver_required": baseline["pc"] > pc_target,
        "recommended_burn": {
            **optimal,
            "propellant_savings_vs_1h_pct": round(savings_pct, 2),
        },
        "trade_curve": trade_curve,
    }
