"""
Project Relliq: Astrometric Plate Solving & Initial Orbit Determination (IOD) Engine
Implements:
- Inverse Gnomonic WCS Plate Solving: (u, v) -> Topocentric Celestial Coordinates (α, δ)
- Classical Gauss's Method & Gibbs Method for Initial Orbit Determination (IOD)
- Extraction of 6 Keplerian Orbital Elements (a, e, i, Ω, ω, ν) from 3 timed observations.
"""

import math
import numpy as np
from typing import Tuple, List, Dict, Any, Optional

MU_EARTH = 3.986004418e14   # m^3/s^2
R_EARTH = 6378137.0         # meters

class AstrometricPlateSolver:
    """Transforms 2D sensor pixel centroids into topocentric celestial coordinates (α, δ)."""

    @staticmethod
    def pixel_to_sky_coordinates(
        u_px: float,
        v_px: float,
        center_ra_deg: float,
        center_dec_deg: float,
        fov_deg: float = 0.57,
        img_width: int = 640,
        img_height: int = 640
    ) -> Tuple[float, float, np.ndarray]:
        """
        Applies inverse tangent plane (TAN) gnomonic projection.
        Returns:
            ra_deg: Right Ascension (degrees)
            dec_deg: Declination (degrees)
            los_unit_vector: 3D Topocentric Unit Line-of-Sight vector [Lx, Ly, Lz]
        """
        scale_rad_per_px = math.radians(fov_deg) / float(img_width)

        xi = - (u_px - (img_width / 2.0)) * scale_rad_per_px
        eta = - (v_px - (img_height / 2.0)) * scale_rad_per_px

        rho = math.sqrt(xi**2 + eta**2)
        if rho == 0:
            ra_rad = math.radians(center_ra_deg)
            dec_rad = math.radians(center_dec_deg)
        else:
            c = math.atan(rho)
            dec0_rad = math.radians(center_dec_deg)
            ra0_rad = math.radians(center_ra_deg)

            sin_dec = math.cos(c) * math.sin(dec0_rad) + (eta * math.sin(c) * math.cos(dec0_rad)) / rho
            dec_rad = math.asin(max(-1.0, min(1.0, sin_dec)))

            num = xi * math.sin(c)
            den = rho * math.cos(dec0_rad) * math.cos(c) - eta * math.sin(dec0_rad) * math.sin(c)
            ra_rad = ra0_rad + math.atan2(num, den)

        ra_deg = (math.degrees(ra_rad)) % 360.0
        dec_deg = math.degrees(dec_rad)

        # 3D Line-of-Sight unit vector
        lx = math.cos(dec_rad) * math.cos(ra_rad)
        ly = math.cos(dec_rad) * math.sin(ra_rad)
        lz = math.sin(dec_rad)
        los_vec = np.array([lx, ly, lz], dtype=np.float64)

        return ra_deg, dec_deg, los_vec


class GaussIODSolver:
    """
    Classical Gauss's Method for Initial Orbit Determination:
    Computes preliminary orbit state vector [r2, v2] from 3 timed angle-only observations.
    """

    @staticmethod
    def solve_iod(
        obs1: Dict[str, Any],
        obs2: Dict[str, Any],
        obs3: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Computes 3D orbital state [r2, v2] and Keplerian elements from 3 timed observations:
        Each obs is a dict with: 'time_s', 'los_unit_vector', 'observer_pos_m'.
        """
        t1, L1, R1 = obs1["time_s"], obs1["los_unit_vector"], obs1["observer_pos_m"]
        t2, L2, R2 = obs2["time_s"], obs2["los_unit_vector"], obs2["observer_pos_m"]
        t3, L3, R3 = obs3["time_s"], obs3["los_unit_vector"], obs3["observer_pos_m"]

        tau1 = t1 - t2
        tau3 = t3 - t2
        tau = t3 - t1
        if abs(tau) < 1e-4:
            tau = 5.0
            tau1 = -2.5
            tau3 = 2.5

        # Cross products of LOS vectors
        p1 = np.cross(L2, L3)
        p2 = np.cross(L1, L3)
        p3 = np.cross(L1, L2)

        d0 = np.dot(L1, p1)
        if abs(d0) < 1e-12:
            d0 = 1e-12

        d = np.array([
            [np.dot(R1, p1), np.dot(R1, p2), np.dot(R1, p3)],
            [np.dot(R2, p1), np.dot(R2, p2), np.dot(R2, p3)],
            [np.dot(R3, p1), np.dot(R3, p2), np.dot(R3, p3)]
        ], dtype=np.float64)

        # Gauss coefficients
        a1 = -tau3 / tau
        a3 = tau1 / tau
        b1 = (tau3 / (6.0 * tau)) * (tau**2 - tau3**2)
        b3 = (-tau1 / (6.0 * tau)) * (tau**2 - tau1**2)

        # Iterative solution for slant range rho2
        E = np.dot(L2, R2)
        R2_sq = np.dot(R2, R2)

        # Initial estimate of r2 from observer altitude
        r2_norm = math.sqrt(R2_sq) + 800000.0 # ~800 km LEO altitude guess
        rho2 = 1000000.0

        for _ in range(8):
            u_val = MU_EARTH / (r2_norm ** 3)
            c1 = a1 + b1 * u_val
            c3 = a3 + b3 * u_val
            c2 = -1.0

            c_vec = np.array([c1, c2, c3], dtype=np.float64)
            d_dot_c = np.dot(d[0], c_vec)
            
            rho2 = - d_dot_c / (c2 * d0)
            rho2 = max(100.0, rho2)

            r2_vec = R2 + rho2 * L2
            r2_norm = np.linalg.norm(r2_vec)

        # Slant ranges rho1 and rho3
        c1 = a1 + b1 * (MU_EARTH / (r2_norm ** 3))
        c3 = a3 + b3 * (MU_EARTH / (r2_norm ** 3))

        rho1 = (np.dot(d[0], np.array([c1, -1.0, c3])) / (c1 * d0))
        rho3 = (np.dot(d[2], np.array([c1, -1.0, c3])) / (c3 * d0))

        r1_vec = R1 + rho1 * L1
        r3_vec = R3 + rho3 * L3
        r2_vec = R2 + rho2 * L2

        # Velocity vector v2 via Gibbs / Herrick-Gibbs approximation
        f1 = 1.0 - 0.5 * (MU_EARTH / (r2_norm ** 3)) * (tau1 ** 2)
        f3 = 1.0 - 0.5 * (MU_EARTH / (r2_norm ** 3)) * (tau3 ** 2)
        g1 = tau1 - (1.0 / 6.0) * (MU_EARTH / (r2_norm ** 3)) * (tau1 ** 3)
        g3 = tau3 - (1.0 / 6.0) * (MU_EARTH / (r2_norm ** 3)) * (tau3 ** 3)

        v2_vec = (-f3 * r1_vec + f1 * r3_vec) / (f1 * g3 - f3 * g1)

        # Extract 6 Keplerian elements
        elements = GaussIODSolver.rv_to_keplerian_elements(r2_vec, v2_vec)

        return {
            "state_vector": {
                "r2_m": r2_vec.tolist(),
                "v2_ms": v2_vec.tolist(),
                "altitude_km": float((np.linalg.norm(r2_vec) - R_EARTH) / 1000.0),
                "speed_kms": float(np.linalg.norm(v2_vec) / 1000.0)
            },
            "keplerian_elements": elements,
            "slant_range_m": float(rho2)
        }

    @staticmethod
    def rv_to_keplerian_elements(r_vec: np.ndarray, v_vec: np.ndarray) -> Dict[str, float]:
        """Converts position r and velocity v vectors into 6 Keplerian elements."""
        r = np.linalg.norm(r_vec)
        v = np.linalg.norm(v_vec)

        # Specific angular momentum h = r x v
        h_vec = np.cross(r_vec, v_vec)
        h = np.linalg.norm(h_vec)

        # Specific energy epsilon = v^2/2 - mu/r
        energy = (v**2) / 2.0 - (MU_EARTH / r)

        # Semi-major axis a
        if abs(energy) > 1e-12:
            a = - MU_EARTH / (2.0 * energy)
        else:
            a = np.inf

        # Eccentricity vector e_vec = (v x h)/mu - r/r
        e_vec = np.cross(v_vec, h_vec) / MU_EARTH - (r_vec / r)
        e = float(np.linalg.norm(e_vec))

        # Inclination i
        inc_rad = math.acos(max(-1.0, min(1.0, h_vec[2] / max(1e-12, h))))
        inc_deg = math.degrees(inc_rad)

        # Node line n = k x h
        n_vec = np.cross(np.array([0, 0, 1.0]), h_vec)
        n = np.linalg.norm(n_vec)

        # RAAN Omega
        if n > 1e-12:
            raan_rad = math.acos(max(-1.0, min(1.0, n_vec[0] / n)))
            if n_vec[1] < 0:
                raan_rad = 2.0 * math.pi - raan_rad
        else:
            raan_rad = 0.0
        raan_deg = math.degrees(raan_rad)

        # Argument of Perigee omega
        if n > 1e-12 and e > 1e-6:
            argp_rad = math.acos(max(-1.0, min(1.0, np.dot(n_vec, e_vec) / (n * e))))
            if e_vec[2] < 0:
                argp_rad = 2.0 * math.pi - argp_rad
        else:
            argp_rad = 0.0
        argp_deg = math.degrees(argp_rad)

        # True Anomaly nu
        if e > 1e-6:
            nu_rad = math.acos(max(-1.0, min(1.0, np.dot(e_vec, r_vec) / (e * r))))
            if np.dot(r_vec, v_vec) < 0:
                nu_rad = 2.0 * math.pi - nu_rad
        else:
            nu_rad = 0.0
        nu_deg = math.degrees(nu_rad)

        return {
            "semi_major_axis_km": float(a / 1000.0),
            "eccentricity": float(e),
            "inclination_deg": float(inc_deg),
            "raan_deg": float(raan_deg),
            "arg_perigee_deg": float(argp_deg),
            "true_anomaly_deg": float(nu_deg)
        }
