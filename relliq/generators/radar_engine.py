"""
Project Relliq: Spaceborne X/K-Band Radar Simulation Engine
Generates 2D Range-Doppler Matrices (RDM), Swerling target RCS peaks,
Rayleigh receiver noise, and host-satellite zero-Doppler multipath clutter.
"""

import numpy as np
import cv2
import random
import math
from typing import Tuple, Dict, Any, List
from relliq.core.constants import (
    RADAR_CARRIER_FREQ_HZ,
    RADAR_WAVELENGTH_M,
    RADAR_RANGE_BINS,
    RADAR_DOPPLER_BINS,
    RADAR_RANGE_RES_M,
    RADAR_VEL_RES_MS,
    RADAR_PEAK_POWER_W,
    RADAR_NOISE_FIGURE_DB
)

class SpaceborneRadarEngine:
    """Generates 2D Range-Doppler matrices and radar target signatures for space debris."""

    def __init__(
        self,
        range_bins: int = RADAR_RANGE_BINS,
        doppler_bins: int = RADAR_DOPPLER_BINS,
        range_res_m: float = RADAR_RANGE_RES_M,
        vel_res_ms: float = RADAR_VEL_RES_MS
    ):
        self.num_range = range_bins
        self.num_doppler = doppler_bins
        self.range_res_m = range_res_m
        self.vel_res_ms = vel_res_ms
        self.max_range_m = self.num_range * self.range_res_m
        self.max_vel_ms = (self.num_doppler / 2.0) * self.vel_res_ms

    def generate_noise_floor(self) -> np.ndarray:
        """
        Generates Rayleigh-distributed receiver thermal noise from complex I/Q baseband samples.
        """
        # Complex Gaussian White Noise
        i_noise = np.random.normal(0.0, 1.0, (self.num_range, self.num_doppler)).astype(np.float32)
        q_noise = np.random.normal(0.0, 1.0, (self.num_range, self.num_doppler)).astype(np.float32)
        
        # Power magnitude envelope: sqrt(I^2 + Q^2)
        noise_power = np.sqrt(i_noise**2 + q_noise**2)
        return noise_power

    def add_host_satellite_clutter(self, rdm: np.ndarray) -> np.ndarray:
        """
        Simulates static multipath clutter reflections off the host satellite's own solar arrays.
        Forms a high-energy ridge at Zero-Doppler (v_r ~ 0) across short range bins.
        """
        zero_doppler_idx = self.num_doppler // 2
        
        # Clutter extends over first 8-15 short-range bins
        short_range_bins = random.randint(8, 16)
        for r in range(short_range_bins):
            clutter_amp = random.uniform(8.0, 22.0) * math.exp(-r / 5.0)
            # Spread across central Doppler bins around zero
            for d in range(zero_doppler_idx - 2, zero_doppler_idx + 3):
                if 0 <= d < self.num_doppler:
                    rdm[r, d] += clutter_amp * random.uniform(0.7, 1.3)

        return rdm

    def inject_debris_target(
        self,
        rdm: np.ndarray,
        distance_m: float,
        radial_velocity_ms: float,
        rcs_m2: float = 1.0
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Injects 2D Range-Doppler energy peak (Point Spread Function) at target distance and speed.
        """
        # Compute bin coordinates
        range_idx = int((distance_m % self.max_range_m) / self.range_res_m)
        range_idx = max(0, min(self.num_range - 1, range_idx))

        zero_dop = self.num_doppler // 2
        doppler_offset = int(radial_velocity_ms / self.vel_res_ms)
        doppler_idx = zero_dop + doppler_offset
        doppler_idx = max(0, min(self.num_doppler - 1, doppler_idx))

        # Peak power from Radar Range Equation: SNR ~ rcs / R^4
        base_snr = 35.0 * (rcs_m2 / max(1.0, (distance_m / 100.0) ** 2.0))
        peak_snr = float(np.clip(base_snr, 5.0, 60.0)) # SNR in linear scale

        # 2D Gaussian PSF in Range-Doppler grid
        y_grid, x_grid = np.ogrid[:self.num_range, :self.num_doppler]
        sigma_r, sigma_d = 1.2, 1.2
        psf = peak_snr * np.exp(-(((y_grid - range_idx)**2 / (2 * sigma_r**2)) + ((x_grid - doppler_idx)**2 / (2 * sigma_d**2))))

        rdm += psf.astype(np.float32)

        target_meta = {
            "range_bin": range_idx,
            "doppler_bin": doppler_idx,
            "distance_m": float(distance_m),
            "radial_velocity_ms": float(radial_velocity_ms),
            "rcs_m2": float(rcs_m2),
            "peak_snr_db": float(10.0 * math.log10(max(1.0, peak_snr)))
        }

        return rdm, target_meta

    def generate_range_doppler_matrix(
        self,
        target_distance_m: float = 850.0,
        target_radial_velocity_ms: float = 15.0,
        target_rcs_m2: float = 1.0,
        include_clutter: bool = True
    ) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
        """
        Assembles complete 2D Range-Doppler Matrix (power array & heatmap) and label dict.
        """
        rdm = self.generate_noise_floor()

        if include_clutter:
            rdm = self.add_host_satellite_clutter(rdm)

        rdm, meta = self.inject_debris_target(
            rdm,
            distance_m=target_distance_m,
            radial_velocity_ms=target_radial_velocity_ms,
            rcs_m2=target_rcs_m2
        )

        heatmap = self.render_rdm_heatmap(rdm)
        return rdm, heatmap, meta

    def render_rdm_heatmap(self, rdm: np.ndarray) -> np.ndarray:
        """Renders 2D Range-Doppler Matrix as normalized 8-bit false-color heatmap image."""
        norm = cv2.normalize(rdm, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
        heatmap = cv2.applyColorMap(norm, cv2.COLORMAP_INFERNO)
        return heatmap

    def save_rdm_npy(self, rdm: np.ndarray, file_path: str):
        """Saves RDM as floating-point numpy array."""
        np.save(file_path, rdm.astype(np.float32))

# Aliases
RadarSensorEngine = SpaceborneRadarEngine


