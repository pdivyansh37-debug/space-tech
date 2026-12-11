"""Generate formula.pdf containing all astrodynamics, Foster 2D Pc, CW, and Tsiolkovsky equations."""

from __future__ import annotations

import shutil
from pathlib import Path
from fpdf import FPDF

ROOT_DIR = Path(__file__).resolve().parent.parent
PDF_PATH = ROOT_DIR / "formula.pdf"
PUBLIC_PDF_PATH = ROOT_DIR / "frontend" / "public" / "formula.pdf"


class FormulaPDF(FPDF):
    def header(self) -> None:
        self.set_font("Helvetica", "B", 11)
        self.set_text_color(30, 64, 175)
        self.cell(0, 8, "DriftShield - Orbital Conjunction & Maneuver Optimization Formulas", ln=True)
        self.set_draw_color(200, 210, 225)
        self.line(10, 18, 200, 18)
        self.ln(4)

    def footer(self) -> None:
        self.set_y(-14)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(110, 120, 135)
        self.cell(0, 10, f"DriftShield Astrodynamics Reference  |  Page {self.page_no()}", align="C")

    def section(self, title: str) -> None:
        self.ln(3)
        self.set_font("Helvetica", "B", 12)
        self.set_text_color(15, 23, 42)
        self.cell(0, 7, title, ln=True)
        self.ln(1)

    def formula_box(self, eq: str) -> None:
        self.set_font("Courier", "B", 9.5)
        self.set_fill_color(241, 245, 249)
        self.set_text_color(15, 23, 42)
        self.multi_cell(0, 5.5, eq, border=1, fill=True)
        self.ln(2)

    def body(self, text: str) -> None:
        self.set_font("Helvetica", "", 9.5)
        self.set_text_color(51, 65, 85)
        self.multi_cell(0, 5, text)
        self.ln(1.5)


def build_pdf() -> None:
    pdf = FormulaPDF()
    pdf.set_auto_page_break(auto=True, margin=16)
    pdf.add_page()

    pdf.section("1. ECI to RTN / RIC Orbital Frame Transformation")
    pdf.body(
        "Given primary spacecraft ECI position r_1 (m) and velocity v_1 (m/s) at Time of Closest Approach (TCA), "
        "the orthonormal Radial (R), Transverse/In-Track (T), Normal/Cross-Track (N) basis is:"
    )
    pdf.formula_box(
        "u_R = r_1 / ||r_1||\n"
        "h   = r_1 x v_1,    u_N = h / ||h||\n"
        "u_T = u_N x u_R\n"
        "delta_r_RTN = [ (r_2 - r_1).u_R,  (r_2 - r_1).u_T,  (r_2 - r_1).u_N ]"
    )

    pdf.section("2. Combined 3x3 Covariance & 2D Encounter Plane (B-Plane) Projection")
    pdf.body(
        "From CCSDS 508.0-B-1 CDM covariance entries (CR_R, CT_R, CT_T, CN_R, CN_T, CN_N in m^2), "
        "we sum the primary and secondary 3x3 RTN position covariances assuming independent tracking errors:"
    )
    pdf.formula_box(
        "C_comb = C_1 + C_2    (3x3 symmetric positive-definite matrix in m^2)\n"
        "u_v    = v_rel / ||v_rel||    (unit relative velocity vector)\n"
        "u_x    = (e_ref x u_v) / ||e_ref x u_v||,    u_y = u_v x u_x\n"
        "B      = [ u_x ; u_y ]   (2x3 projection matrix onto B-plane)\n"
        "b_2D   = B * delta_r_RTN     (2x1 miss vector in B-plane, meters)\n"
        "C_2D   = B * C_comb * B^T    (2x2 projected covariance matrix, m^2)"
    )

    pdf.section("3. Mahalanobis Distance & Foster 2D Conjunction Probability (Pc)")
    pdf.body(
        "The normalized Mahalanobis miss distance d_M measures how many combined standard deviations separate the "
        "objects. Foster's 2D collision probability Pc integrates the 2D Gaussian PDF over the circular hard-body "
        "disk of radius R_HBR = R_1 + R_2 using polar midpoint numerical quadrature (N_r = 24, N_theta = 48):"
    )
    pdf.formula_box(
        "d_M = sqrt( b_2D^T * C_2D^(-1) * b_2D )\n\n"
        "Pc  = (1 / (2*pi*sqrt(det(C_2D)))) * DOUBLE_INTEGRAL_{||x|| <= R_HBR} "
        "exp( -0.5 * (x - b_2D)^T * C_2D^(-1) * (x - b_2D) ) dA\n\n"
        "Polar Quadrature: x(r, theta) = [r*cos(theta), r*sin(theta)],  dA = r * dr * dtheta\n"
        "Pc ~ SUM_{i,j} PDF(x_{i,j}) * r_i * dr * dtheta"
    )

    pdf.section("4. Covariance Ellipse Semi-Axes (1-Sigma & 95% Corridor)")
    pdf.body(
        "Eigen-decomposition of C_2D yields the principal uncertainty axes in the encounter plane:"
    )
    pdf.formula_box(
        "C_2D * v_k = lambda_k * v_k   (lambda_1 <= lambda_2)\n"
        "sigma_minor = sqrt(lambda_1),   sigma_major = sqrt(lambda_2)\n"
        "95% 2D Corridor Scale = sqrt(5.991) * sigma_major ~ 2.4477 * sigma_major\n"
        "Ellipse Orientation theta_deg = atan2(v_2,y, v_2,x) * (180 / pi)"
    )

    pdf.section("5. Clohessy-Wiltshire (CW) Avoidance Burn Phasing")
    pdf.body(
        "For a tangential (In-Track) impulsive burn delta_v_T executed at lead time dt_lead (seconds) before TCA, "
        "mean orbital motion n = sqrt(mu / r^3) with mu = 3.986004418e14 m^3/s^2 gives the TCA displacement:"
    )
    pdf.formula_box(
        "n = sqrt( mu_Earth / ||r_1||^3 )   [rad/s]\n"
        "delta_r_R(dt_lead) = (2 * delta_v_T / n) * (1 - cos(n * dt_lead))   [m]\n"
        "delta_r_T(dt_lead) = -3 * delta_v_T * dt_lead + (4 * delta_v_T / n) * sin(n * dt_lead)   [m]\n\n"
        "Shifted Relative State:  delta_r_post = delta_r_RTN + [delta_r_R, delta_r_T, 0]^T\n"
        "Optimization Goal:       min |delta_v_T|  subject to  Pc(delta_r_post) <= Pc_target"
    )

    pdf.section("6. Tsiolkovsky Rocket Equation (Propellant Mass & Savings)")
    pdf.body(
        "Given spacecraft wet mass m_0 (kg), thruster specific impulse Isp (s), and standard gravity g_0 = 9.80665 m/s^2, "
        "the propellant consumed for an avoidance burn |delta_v_T| is:"
    )
    pdf.formula_box(
        "delta_m = m_0 * ( 1 - exp( -|delta_v_T| / (Isp * g_0) ) )   [kg]\n"
        "Propellant Savings (%) = (delta_m_1h - delta_m_optimal) / delta_m_1h * 100"
    )

    pdf.section("7. Client-Side SGP4 Ephemeris & Geodetic Projection")
    pdf.body(
        "For TLE-based propagation, SGP4 outputs TEME position r_TEME (km), rotated by Greenwich Mean Sidereal Time "
        "(GMST) theta_GMST into Earth-Centered Earth-Fixed (ECEF) coordinates for CesiumJS 3D rendering and Google Earth KML:"
    )
    pdf.formula_box(
        "x_ECEF =  cos(theta_GMST)*x_TEME + sin(theta_GMST)*y_TEME\n"
        "y_ECEF = -sin(theta_GMST)*x_TEME + cos(theta_GMST)*y_TEME\n"
        "z_ECEF =  z_TEME\n"
        "lat = atan2(z_ECEF, sqrt(x_ECEF^2 + y_ECEF^2)),  lon = atan2(y_ECEF, x_ECEF)"
    )

    pdf.output(str(PDF_PATH))
    PUBLIC_PDF_PATH.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(PDF_PATH, PUBLIC_PDF_PATH)
    print(f"Generated {PDF_PATH} ({PDF_PATH.stat().st_size} bytes) and copied to {PUBLIC_PDF_PATH}")


if __name__ == "__main__":
    build_pdf()
