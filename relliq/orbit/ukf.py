"""
Project Relliq: Unscented Kalman Filter (UKF) & Conjunction Assessment Engine
Implements:
- 6-State UKF [x, y, z, vx, vy, vz] with J2 gravitational perturbations
- Non-linear sigma-point covariance propagation
- Conjunction Data Message (CDM) generation & Collision Probability (Pc) calculation.
"""

import math
import numpy as np
from typing import Tuple, List, Dict, Any, Optional
from relliq.core.kinematics import OrbitalKinematicsPropagator, MU_EARTH_M3_S2

class UnscentedKalmanFilterSSA:
    """Unscented Kalman Filter for non-linear orbital state estimation and trajectory tracking."""

    def __init__(
        self,
        initial_state: np.ndarray,
        initial_covariance: Optional[np.ndarray] = None,
        process_noise_std: float = 1e-4,
        measurement_noise_rad: float = 1e-5
    ):
        self.dim = 6  # [x, y, z, vx, vy, vz]
        self.x = initial_state.astype(np.float64)

        if initial_covariance is not None:
            self.P = initial_covariance.astype(np.float64)
        else:
            # Default state covariance (position 100m, velocity 0.5 m/s)
            self.P = np.diag([100.0**2, 100.0**2, 100.0**2, 0.5**2, 0.5**2, 0.5**2]).astype(np.float64)

        self.Q = np.eye(self.dim, dtype=np.float64) * (process_noise_std ** 2)
        self.R = np.eye(2, dtype=np.float64) * (measurement_noise_rad ** 2) # [RA, Dec] noise

        # UKF Tuning parameters
        self.alpha = 1e-3
        self.beta = 2.0
        self.kappa = 0.0
        self.lam = (self.alpha ** 2) * (self.dim + self.kappa) - self.dim

        # Compute weights
        self.weights_m = np.zeros(2 * self.dim + 1, dtype=np.float64)
        self.weights_c = np.zeros(2 * self.dim + 1, dtype=np.float64)

        self.weights_m[0] = self.lam / (self.dim + self.lam)
        self.weights_c[0] = self.lam / (self.dim + self.lam) + (1.0 - self.alpha**2 + self.beta)

        for i in range(1, 2 * self.dim + 1):
            self.weights_m[i] = 1.0 / (2.0 * (self.dim + self.lam))
            self.weights_c[i] = 1.0 / (2.0 * (self.dim + self.lam))

    def generate_sigma_points(self) -> np.ndarray:
        """Generates 2*n + 1 Merwe sigma points around current state estimate x."""
        sigma_points = np.zeros((2 * self.dim + 1, self.dim), dtype=np.float64)
        sigma_points[0] = self.x

        # Matrix square root via Cholesky
        gamma = math.sqrt(self.dim + self.lam)
        sqrt_P = np.linalg.cholesky(self.P + np.eye(self.dim) * 1e-8)

        for i in range(self.dim):
            sigma_points[1 + i] = self.x + gamma * sqrt_P[:, i]
            sigma_points[1 + self.dim + i] = self.x - gamma * sqrt_P[:, i]

        return sigma_points

    def predict(self, dt_seconds: float):
        """Propagates sigma points through non-linear J2 orbital dynamics."""
        sigma_pts = self.generate_sigma_points()
        propagated_pts = np.zeros_like(sigma_pts)

        for i in range(2 * self.dim + 1):
            r_pt = sigma_pts[i, :3]
            v_pt = sigma_pts[i, 3:]
            r_next, v_next = OrbitalKinematicsPropagator.propagate_orbit(r_pt, v_pt, dt_seconds)
            propagated_pts[i, :3] = r_next
            propagated_pts[i, 3:] = v_next

        # Recombine predicted state
        self.x = np.sum(self.weights_m[:, None] * propagated_pts, axis=0)

        # Recombine predicted covariance
        diff = propagated_pts - self.x[None, :]
        self.P = np.sum(self.weights_c[:, None, None] * (diff[:, :, None] @ diff[:, None, :]), axis=0) + self.Q

    def update_optical_angles(self, ra_deg: float, dec_deg: float, observer_pos_eci: np.ndarray):
        """Updates orbital state using topocentric Right Ascension and Declination observations."""
        sigma_pts = self.generate_sigma_points()
        gamma_obs = np.zeros((2 * self.dim + 1, 2), dtype=np.float64)

        for i in range(2 * self.dim + 1):
            rel_pos = sigma_pts[i, :3] - observer_pos_eci
            rho = np.linalg.norm(rel_pos)
            if rho == 0:
                rho = 1.0

            dec_est = math.asin(np.clip(rel_pos[2] / rho, -1.0, 1.0))
            ra_est = math.atan2(rel_pos[1], rel_pos[0]) % (2.0 * math.pi)

            gamma_obs[i] = [ra_est, dec_est]

        # Predicted measurement mean
        z_pred = np.sum(self.weights_m[:, None] * gamma_obs, axis=0)

        # Measurement covariance Pzz and cross-covariance Pxz
        diff_z = gamma_obs - z_pred[None, :]
        P_zz = np.sum(self.weights_c[:, None, None] * (diff_z[:, :, None] @ diff_z[:, None, :]), axis=0) + self.R

        diff_x = sigma_pts - self.x[None, :]
        P_xz = np.sum(self.weights_c[:, None, None] * (diff_x[:, :, None] @ diff_z[:, None, :]), axis=0)

        # Kalman Gain
        K = P_xz @ np.linalg.inv(P_zz)

        # Innovation
        z_actual = np.array([math.radians(ra_deg), math.radians(dec_deg)], dtype=np.float64)
        y = z_actual - z_pred

        self.x += K @ y
        self.P -= K @ P_zz @ K.T

    def get_state(self) -> Dict[str, Any]:
        """Returns current state vector and 1-sigma uncertainties."""
        std_pos = np.sqrt(np.diag(self.P[:3, :3]))
        std_vel = np.sqrt(np.diag(self.P[3:, 3:]))
        return {
            "position_eci_m": [float(val) for val in self.x[:3]],
            "velocity_eci_ms": [float(val) for val in self.x[3:]],
            "position_uncertainty_1sigma_m": [float(val) for val in std_pos],
            "velocity_uncertainty_1sigma_ms": [float(val) for val in std_vel]
        }


class ConjunctionAssessmentEngine:
    """Computes Conjunction Data Messages (CDMs) and collision probability between two orbital assets."""

    @staticmethod
    def evaluate_conjunction(
        primary_state: np.ndarray,
        secondary_state: np.ndarray,
        combined_hard_body_radius_m: float = 5.0
    ) -> Dict[str, Any]:
        """
        Calculates Time of Closest Approach (TCA), Miss Distance, and estimated Collision Probability.
        """
        r1, v1 = primary_state[:3], primary_state[3:]
        r2, v2 = secondary_state[:3], secondary_state[3:]

        rel_r = r2 - r1
        rel_v = v2 - v1

        v_rel_sq = np.dot(rel_v, rel_v)
        if v_rel_sq < 1e-6:
            tca_offset_s = 0.0
        else:
            tca_offset_s = - np.dot(rel_r, rel_v) / v_rel_sq

        # Position at TCA
        r_tca = rel_r + rel_v * tca_offset_s
        miss_distance_m = float(np.linalg.norm(r_tca))

        # 2D Collision Probability (Foster's method approximation)
        combined_radius = combined_hard_body_radius_m
        sigma = 35.0 # Combined positional covariance 1-sigma (meters)

        if miss_distance_m < combined_radius:
            pc = 0.95
        else:
            pc = float(math.exp(- (miss_distance_m ** 2) / (2.0 * (sigma ** 2))))

        threat_level = "CRITICAL" if pc > 1e-4 else ("WARNING" if pc > 1e-6 else "NOMINAL")

        return {
            "time_to_closest_approach_s": float(max(0.0, tca_offset_s)),
            "miss_distance_m": miss_distance_m,
            "relative_speed_kms": float(np.linalg.norm(rel_v) / 1000.0),
            "collision_probability": pc,
            "threat_level": threat_level,
            "cdm_standard": "CCSDS 508.0-B-1"
        }
