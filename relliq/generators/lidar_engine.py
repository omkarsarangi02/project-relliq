"""
Project Relliq: Spaceborne LiDAR Simulation Engine
Simulates pulsed laser Time-of-Flight (ToF) 3D point cloud generation [X, Y, Z, Intensity],
material surface reflectivity, range jitter, solar background dark counts, and 3D bounding box labels.
"""

import numpy as np
import random
import math
from typing import Tuple, List, Dict, Any, Optional
from relliq.core.constants import (
    LIDAR_MAX_RANGE_M,
    LIDAR_RANGE_JITTER_M,
    LIDAR_SOLAR_NOISE_COUNTS,
    REFLECTIVITY_TABLE
)

class SpaceborneLiDAREngine:
    """Generates physically consistent 3D point clouds and depth maps for space debris."""

    def __init__(self, max_range_m: float = LIDAR_MAX_RANGE_M):
        self.max_range_m = max_range_m

    def save_point_cloud_bin(self, point_cloud: np.ndarray, file_path: str):
        """Saves Nx4 point cloud as float32 binary file."""
        point_cloud.astype(np.float32).tofile(file_path)

    def generate_debris_point_cloud(
        self,
        center_xyz: Tuple[float, float, float],
        dimensions_xyz: Tuple[float, float, float],
        material_type: str = "metal",
        num_surface_points: int = 250
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Synthesizes 3D laser returns bouncing off the visible front facet of the debris.
        Returns:
            points: N x 4 float32 array [X, Y, Z, Intensity]
            bbox_3d: 3D Oriented Bounding Box metadata dict
        """
        cx, cy, cz = center_xyz
        dx, dy, dz = dimensions_xyz
        distance = math.sqrt(cx**2 + cy**2 + cz**2)

        # Base reflectivity
        rho = REFLECTIVITY_TABLE.get(material_type, 0.5)

        points = []
        if distance <= self.max_range_m:
            # Generate surface points on the hemisphere facing the sensor (-Z or +Y)
            u = np.random.uniform(0, 2 * math.pi, num_surface_points)
            v = np.random.uniform(0, math.pi / 2.0, num_surface_points) # Front hemisphere only

            for i in range(num_surface_points):
                # Parametric ellipsoidal hull
                rx = (dx / 2.0) * math.sin(v[i]) * math.cos(u[i])
                ry = (dy / 2.0) * math.sin(v[i]) * math.sin(u[i])
                rz = -(dz / 2.0) * math.cos(v[i]) # Facing towards sensor

                # Add Range Jitter (ToF timing uncertainty sigma_z)
                jitter_z = np.random.normal(0.0, LIDAR_RANGE_JITTER_M)
                
                px = cx + rx
                py = cy + ry
                pz = cz + rz + jitter_z

                # Laser return intensity: I = rho * cos(theta) * (R_ref / R)^2 (normalized)
                cos_theta = max(0.1, math.cos(v[i]))
                norm_dist_factor = min(1.0, (500.0 / max(10.0, distance)) ** 2.0)
                intensity = float(np.clip(rho * cos_theta * norm_dist_factor, 0.05, 1.0))

                points.append([px, py, pz, intensity])

        # Add False Returns (Solar Wind / Dark Count Noise in the sensor cone)
        num_noise_pts = random.randint(LIDAR_SOLAR_NOISE_COUNTS[0], LIDAR_SOLAR_NOISE_COUNTS[1])
        for _ in range(num_noise_pts):
            noise_dist = random.uniform(10.0, min(self.max_range_m, max(100.0, distance * 1.5)))
            angle_x = random.uniform(-0.005, 0.005) # Within narrow FOV cone
            angle_y = random.uniform(-0.005, 0.005)
            nx = noise_dist * math.tan(angle_x)
            ny = noise_dist * math.tan(angle_y)
            nz = noise_dist
            n_intensity = random.uniform(0.01, 0.15) # Weak false returns
            points.append([nx, ny, nz, n_intensity])

        point_cloud = np.array(points, dtype=np.float32)

        # 3D Oriented Bounding Box [x, y, z, dx, dy, dz, roll, pitch, yaw]
        bbox_3d = {
            "center": [float(cx), float(cy), float(cz)],
            "dimensions": [float(dx), float(dy), float(dz)],
            "distance_m": float(distance),
            "material": material_type,
            "reflectivity": float(rho),
            "num_points": len(point_cloud)
        }

        return point_cloud, bbox_3d

    def generate_depth_map(
        self,
        point_cloud: np.ndarray,
        width: int = 640,
        height: int = 640,
        fov_deg: float = 0.57
    ) -> np.ndarray:
        """
        Projects 3D point cloud onto a 2D Range/Depth map image matrix.
        """
        depth_map = np.zeros((height, width), dtype=np.float32)
        if len(point_cloud) == 0:
            return depth_map

        focal_px = (width / 2.0) / math.tan(math.radians(fov_deg / 2.0))
        cx_img = width / 2.0
        cy_img = height / 2.0

        for pt in point_cloud:
            x, y, z, intensity = pt
            if z > 0:
                u = int(cx_img + (x * focal_px / z))
                v = int(cy_img + (y * focal_px / z))
                if 0 <= u < width and 0 <= v < height:
                    # Keep closest return
                    if depth_map[v, u] == 0 or z < depth_map[v, u]:
                        depth_map[v, u] = z

        return depth_map

    def sample_point_cloud_from_mask(
        self,
        mask_rgba: np.ndarray,
        target_distance_m: float = 850.0,
        target_radius_m: float = 1.2,
        material_type: str = "metal"
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Samples a 3D point cloud from the 2D foreground mask and target range.
        """
        center_xyz = (0.0, 0.0, float(target_distance_m))
        dimensions_xyz = (float(target_radius_m * 2), float(target_radius_m * 2), float(target_radius_m * 2))
        return self.generate_debris_point_cloud(
            center_xyz=center_xyz,
            dimensions_xyz=dimensions_xyz,
            material_type=material_type
        )

# Aliases
LidarSensorEngine = SpaceborneLiDAREngine
