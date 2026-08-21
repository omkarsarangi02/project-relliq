"""
Project Relliq: Orbital Kinematics & Attitude Tumbling Propagator
Implements J2-perturbed two-body orbital mechanics, multi-axis Euler tumbling dynamics,
and discrete cadence burst scheduling (Δt exposure + ΔT readout) for ISRO SSA (Project NETRA / SPADEX).
"""

import numpy as np
import math
from typing import Tuple, List, Dict, Any, Optional

# Physical & Astrodynamic Constants
MU_EARTH_M3_S2 = 3.986004418e14   # Earth gravitational parameter (m^3/s^2)
EARTH_RADIUS_M = 6378137.0         # Earth equatorial radius (WGS-84)
J2_COEFFICIENT = 1.08262668e-3     # Earth oblateness harmonic J2

class OrbitalKinematicsPropagator:
    """Propagates relative satellite/debris 3D trajectories with J2 gravitational perturbations."""

    @staticmethod
    def compute_j2_acceleration(position_eci: np.ndarray) -> np.ndarray:
        """
        Calculates J2 gravitational perturbation acceleration vector:
        a_j2 = - (3/2) * (J2 * mu * R_e^2 / r^5) * [x(1 - 5z^2/r^2), y(1 - 5z^2/r^2), z(3 - 5z^2/r^2)]
        """
        r_norm = np.linalg.norm(position_eci)
        if r_norm == 0:
            return np.zeros(3, dtype=np.float64)

        x, y, z = position_eci
        factor = 1.5 * J2_COEFFICIENT * MU_EARTH_M3_S2 * (EARTH_RADIUS_M ** 2) / (r_norm ** 5)
        z_ratio = (z / r_norm) ** 2

        ax = -factor * x * (1.0 - 5.0 * z_ratio)
        ay = -factor * y * (1.0 - 5.0 * z_ratio)
        az = -factor * z * (3.0 - 5.0 * z_ratio)

        # Central two-body gravity + J2 perturbation
        a_two_body = - (MU_EARTH_M3_S2 / (r_norm ** 3)) * position_eci
        return a_two_body + np.array([ax, ay, az], dtype=np.float64)

    @staticmethod
    def propagate_orbit(
        r0_eci: np.ndarray,
        v0_eci: np.ndarray,
        dt_seconds: float,
        num_substeps: int = 10
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Integrates orbital state [r, v] using 4th-order Runge-Kutta (RK4) with J2 perturbations.
        """
        r = r0_eci.astype(np.float64).copy()
        v = v0_eci.astype(np.float64).copy()
        h = dt_seconds / float(num_substeps)

        for _ in range(num_substeps):
            # RK4 Integration
            k1_r = v
            k1_v = OrbitalKinematicsPropagator.compute_j2_acceleration(r)

            k2_r = v + 0.5 * h * k1_v
            k2_v = OrbitalKinematicsPropagator.compute_j2_acceleration(r + 0.5 * h * k1_r)

            k3_r = v + 0.5 * h * k2_v
            k3_v = OrbitalKinematicsPropagator.compute_j2_acceleration(r + 0.5 * h * k2_r)

            k4_r = v + h * k3_v
            k4_v = OrbitalKinematicsPropagator.compute_j2_acceleration(r + h * k3_r)

            r += (h / 6.0) * (k1_r + 2.0 * k2_r + 2.0 * k3_r + k4_r)
            v += (h / 6.0) * (k1_v + 2.0 * k2_v + 2.0 * k3_v + k4_v)

        return r, v


class EulerAttitudeTumblePropagator:
    """
    Simulates multi-axis rigid body tumbling dynamics using Euler's equations:
    I * d_omega/dt + omega x (I * omega) = M_ext
    Propagates unit quaternion q = [w, x, y, z] and angular velocity omega = [wx, wy, wz].
    """

    def __init__(self, inertia_tensor_diag: Tuple[float, float, float] = (1200.0, 1500.0, 800.0)):
        # Principal moments of inertia [Ixx, Iyy, Izz] in kg*m^2
        self.I = np.array(inertia_tensor_diag, dtype=np.float64)

    def euler_angular_accel(self, omega: np.ndarray) -> np.ndarray:
        """Computes d_omega/dt = I^-1 * (- omega x (I * omega))."""
        wx, wy, wz = omega
        Ix, Iy, Iz = self.I

        alpha_x = ((Iy - Iz) / Ix) * wy * wz
        alpha_y = ((Iz - Ix) / Iy) * wz * wx
        alpha_z = ((Ix - Iy) / Iz) * wx * wy
        return np.array([alpha_x, alpha_y, alpha_z], dtype=np.float64)

    def quaternion_derivative(self, q: np.ndarray, omega: np.ndarray) -> np.ndarray:
        """Computes dq/dt = 0.5 * q (x) [0, omega]."""
        qw, qx, qy, qz = q
        wx, wy, wz = omega

        dq_w = 0.5 * (-qx * wx - qy * wy - qz * wz)
        dq_x = 0.5 * ( qw * wx + qy * wz - qz * wy)
        dq_y = 0.5 * ( qw * wy - qx * wz + qz * wx)
        dq_z = 0.5 * ( qw * wz + qx * wy - qy * wx)
        return np.array([dq_w, dq_x, dq_y, dq_z], dtype=np.float64)

    def step(
        self,
        q: np.ndarray,
        omega: np.ndarray,
        dt_seconds: float
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Integrates attitude quaternion and rotational velocity forward by dt."""
        # RK2 integration for attitude
        k1_alpha = self.euler_angular_accel(omega)
        k1_dq = self.quaternion_derivative(q, omega)

        omega_mid = omega + 0.5 * dt_seconds * k1_alpha
        q_mid = q + 0.5 * dt_seconds * k1_dq
        q_mid /= np.linalg.norm(q_mid)

        k2_alpha = self.euler_angular_accel(omega_mid)
        k2_dq = self.quaternion_derivative(q_mid, omega_mid)

        new_omega = omega + dt_seconds * k2_alpha
        new_q = q + dt_seconds * k2_dq
        new_q /= np.linalg.norm(new_q) # Re-normalize unit quaternion

        return new_q, new_omega

    @staticmethod
    def quaternion_to_rotation_matrix(q: np.ndarray) -> np.ndarray:
        """Converts unit quaternion [w, x, y, z] to 3x3 SO(3) rotation matrix."""
        qw, qx, qy, qz = q
        return np.array([
            [1.0 - 2.0*(qy**2 + qz**2), 2.0*(qx*qy - qz*qw),       2.0*(qx*qz + qy*qw)],
            [2.0*(qx*qy + qz*qw),       1.0 - 2.0*(qx**2 + qz**2), 2.0*(qy*qz - qx*qw)],
            [2.0*(qx*qz - qy*qw),       2.0*(qy*qz + qx*qw),       1.0 - 2.0*(qx**2 + qy**2)]
        ], dtype=np.float64)


class CadenceBurstScheduler:
    """
    Schedules discrete astronomical sensor integration bursts (t_start, t_end, t_readout)
    for multi-frame optical passes (Project NETRA / Spaceborne SSA).
    """

    @staticmethod
    def generate_burst_timeline(
        num_frames: int = 4,
        exposure_duration_s: float = 2.0,
        readout_interval_s: float = 0.5,
        t0_seconds: float = 0.0
    ) -> List[Dict[str, Any]]:
        """
        Creates timeline sequence for a burst pass of N frames:
        Frame k opens shutter at t_k, integrates for exposure_duration_s, closes, then waits readout_interval_s.
        """
        timeline = []
        current_time = t0_seconds

        for frame_idx in range(num_frames):
            t_start = current_time
            t_end = t_start + exposure_duration_s
            t_mid = 0.5 * (t_start + t_end)
            
            timeline.append({
                "frame_index": frame_idx,
                "t_start_s": float(t_start),
                "t_end_s": float(t_end),
                "t_mid_s": float(t_mid),
                "exposure_duration_s": float(exposure_duration_s),
                "readout_interval_s": float(readout_interval_s)
            })

            current_time = t_end + readout_interval_s

        return timeline
