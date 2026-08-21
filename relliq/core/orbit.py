"""
Project Relliq: Orbital Dynamics & Trajectory Generator
Samples orbital parameters and generates 3-point short-arc trajectories (P1, P2, P3).
"""

import math
import random
from typing import Tuple, Dict, Any
from relliq.core.constants import (
    ORBIT_ALTITUDE_MIN_KM,
    ORBIT_ALTITUDE_MAX_KM,
    ORBITAL_SPEED_MIN_MS,
    ORBITAL_SPEED_MAX_MS,
    SEPARATION_MIN_KM,
    SEPARATION_MAX_KM,
    INCLINATION_MIN_DEG,
    INCLINATION_MAX_DEG,
    DEBRIS_RADIUS_MIN_M,
    DEBRIS_RADIUS_MAX_M,
    SIZE_TO_DISTANCE_RATIO_MIN,
    SIZE_TO_DISTANCE_RATIO_MAX,
    FRAME_RATE_FPS,
)

class OrbitalDynamicsSampler:
    """Samples physically consistent orbital scenarios in LEO."""

    @staticmethod
    def sample_debris_and_distance(size_category: str = "random") -> Tuple[float, float, float]:
        """
        Samples debris diameter (m), distance (m), and verifies size-to-distance ratio.
        Categories: 'small' (radius 0.5-1.0m), 'med' (1.0-2.0m), 'large' (2.0-3.0m).
        """
        if size_category == "small":
            radius = random.uniform(0.5, 1.0)
        elif size_category == "med":
            radius = random.uniform(1.0, 2.0)
        elif size_category == "large":
            radius = random.uniform(2.0, 3.0)
        else:
            radius = random.uniform(DEBRIS_RADIUS_MIN_M, DEBRIS_RADIUS_MAX_M)

        diameter = radius * 2.0

        # Sample distance constrained by ratio band [1e-5, 4e-3]
        ratio = random.uniform(SIZE_TO_DISTANCE_RATIO_MIN, SIZE_TO_DISTANCE_RATIO_MAX)
        distance = diameter / ratio

        # Clamp distance within operational separation (up to 100 km)
        distance = max(100.0, min(distance, SEPARATION_MAX_KM * 1000.0))
        # Recompute ratio
        ratio = diameter / distance
        return diameter, distance, ratio

    @staticmethod
    def sample_orbit_scenario(size_category: str = "random") -> Dict[str, Any]:
        """Samples complete physical orbital scenario."""
        diameter, distance, ratio = OrbitalDynamicsSampler.sample_debris_and_distance(size_category)
        
        altitude_km = random.uniform(ORBIT_ALTITUDE_MIN_KM, ORBIT_ALTITUDE_MAX_KM)
        speed_ms = random.uniform(ORBITAL_SPEED_MIN_MS, ORBITAL_SPEED_MAX_MS)
        inclination_deg = random.uniform(INCLINATION_MIN_DEG, INCLINATION_MAX_DEG)
        
        return {
            "debris_diameter_m": diameter,
            "debris_radius_m": diameter / 2.0,
            "distance_m": distance,
            "distance_km": distance / 1000.0,
            "size_to_distance_ratio": ratio,
            "orbit_altitude_km": altitude_km,
            "orbital_speed_ms": speed_ms,
            "relative_inclination_deg": inclination_deg,
            "frame_rate_fps": FRAME_RATE_FPS,
        }

    @staticmethod
    def compute_short_arc_trajectory(
        speed_ms: float,
        duration_s: float,
        orbit_radius_m: float = 7871000.0 # Earth R + 1500 km
    ) -> Tuple[Tuple[float, float, float], Tuple[float, float, float], Tuple[float, float, float]]:
        """
        Computes 3 control points (P1, P2, P3) along orbital short-arc via chord length and sagitta.
        Avoids heavy N-body physics while remaining geometrically speed-accurate.
        """
        arc_angle = (speed_ms * duration_s) / orbit_radius_m # delta theta in radians
        
        # Chord length C and Sagitta S
        chord = 2.0 * orbit_radius_m * math.sin(arc_angle / 2.0)
        sagitta = orbit_radius_m * (1.0 - math.cos(arc_angle / 2.0))
        
        p1 = (-chord / 2.0, 0.0, 0.0)
        p2 = (0.0, sagitta, 0.0)
        p3 = (chord / 2.0, 0.0, 0.0)
        
        return p1, p2, p3
