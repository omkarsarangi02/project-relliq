"""
Project Relliq: Camera & Optics Physics Engine
Implements Logothetis (2020) SST telephoto optical payload model and apparent pixel math.
"""

import math
from typing import Tuple, Optional
from relliq.core.constants import (
    PIXEL_PITCH_M,
    FOCAL_LENGTH_M,
    SENSOR_WIDTH_M,
    NATIVE_RESOLUTION,
    FOV_DEGREES,
    SIZE_TO_DISTANCE_RATIO_MIN,
    SIZE_TO_DISTANCE_RATIO_MAX,
)

class SSTCameraModel:
    """Satellite-to-Satellite Tracking (SST) optical payload camera physics."""
    
    def __init__(
        self,
        focal_length_m: float = FOCAL_LENGTH_M,
        pixel_pitch_m: float = PIXEL_PITCH_M,
        sensor_width_m: float = SENSOR_WIDTH_M,
        native_res: Tuple[int, int] = NATIVE_RESOLUTION,
    ):
        self.focal_length_m = focal_length_m
        self.pixel_pitch_m = pixel_pitch_m
        self.sensor_width_m = sensor_width_m
        self.native_res = native_res
        self.fov_degrees = 2.0 * math.degrees(math.atan(self.sensor_width_m / (2.0 * self.focal_length_m)))

    def calculate_apparent_pixel_size(self, object_diameter_m: float, distance_m: float) -> float:
        """
        Calculates apparent debris diameter in native sensor pixels:
        size_px = (object_diameter * focal_length) / (distance * pixel_pitch)
        """
        if distance_m <= 0:
            raise ValueError("Distance must be positive.")
        return (object_diameter_m * self.focal_length_m) / (distance_m * self.pixel_pitch_m)

    def validate_size_to_distance_ratio(self, object_diameter_m: float, distance_m: float) -> bool:
        """
        Enforces the valid size-to-distance ratio band [1e-5, 4e-3].
        Below 1e-5, debris renders sub-pixel (<1px) and label becomes meaningless for training.
        """
        if distance_m <= 0:
            return False
        ratio = object_diameter_m / distance_m
        return SIZE_TO_DISTANCE_RATIO_MIN <= ratio <= SIZE_TO_DISTANCE_RATIO_MAX

    def get_blender_camera_params(self, render_res: Tuple[int, int] = (640, 640)) -> dict:
        """
        Returns parameters for setting up Blender 3D camera object.
        Focal length in mm and sensor width in mm.
        """
        return {
            "lens_mm": self.focal_length_m * 1000.0,      # 2680.0 mm
            "sensor_width_mm": self.sensor_width_m * 1000.0, # 26.624 mm
            "resolution_x": render_res[0],
            "resolution_y": render_res[1],
            "fov_deg": self.fov_degrees
        }
