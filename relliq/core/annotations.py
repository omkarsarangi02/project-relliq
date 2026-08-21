"""
Project Relliq: Multi-Temporal & Oriented Bounding Box (YOLO11-OBB) Annotation Engine
Generates:
- YOLO11-OBB format [class_id, x_center, y_center, width, height, theta_radians]
- Streak entry/exit vector tracklets (u_in, v_in, u_out, v_out, u_c, v_c)
- 6-DoF ground truth pose matrices [R | t] in SE(3) and astrometric FITS-compatible headers.
"""

import math
import numpy as np
from typing import Tuple, List, Dict, Any, Optional

class MultiTemporalAnnotationExporter:
    """Computes and formats ground-truth annotations for optical streaks, OBBs, and 6-DoF poses."""

    @staticmethod
    def compute_oriented_bounding_box(
        p_start_2d: Tuple[float, float],
        p_end_2d: Tuple[float, float],
        cross_section_width_px: float = 6.0,
        img_width: int = 640,
        img_height: int = 640
    ) -> Dict[str, Any]:
        """
        Computes an Oriented Bounding Box (OBB) precisely surrounding a streak trajectory.
        Returns:
            - normalized OBB: [class_id, xc, yc, w_norm, h_norm, theta_rad]
            - 4-corner polygon: [[x1,y1], [x2,y2], [x3,y3], [x4,y4]]
            - vector tracklet: (u_in, v_in, u_out, v_out, u_c, v_c)
        """
        x1, y1 = p_start_2d
        x2, y2 = p_end_2d

        # Streak center, length, and angle
        xc = (x1 + x2) / 2.0
        yc = (y1 + y2) / 2.0

        dx = x2 - x1
        dy = y2 - y1
        streak_len = math.sqrt(dx**2 + dy**2)
        theta_rad = math.atan2(dy, dx)

        # Bounding box dimensions (length + small padding along streak, cross-sectional width perpendicular)
        box_length = max(cross_section_width_px, streak_len + 4.0)
        box_width = cross_section_width_px

        # Normalized coordinates for YOLO11-OBB
        xc_norm = float(xc / img_width)
        yc_norm = float(yc / img_height)
        len_norm = float(box_length / img_width)
        wid_norm = float(box_width / img_height)

        # 4 Corners in pixel space
        cos_t = math.cos(theta_rad)
        sin_t = math.sin(theta_rad)

        half_l = box_length / 2.0
        half_w = box_width / 2.0

        # Local corner offsets
        corners_local = [
            (-half_l, -half_w),
            ( half_l, -half_w),
            ( half_l,  half_w),
            (-half_l,  half_w)
        ]

        corners_img = []
        for clx, cly in corners_local:
            px = xc + (clx * cos_t - cly * sin_t)
            py = yc + (clx * sin_t + cly * cos_t)
            corners_img.append([float(px / img_width), float(py / img_height)])

        return {
            "yolo_obb": [0, xc_norm, yc_norm, len_norm, wid_norm, float(theta_rad)],
            "polygon_corners": corners_img,
            "vector_tracklet": {
                "u_in": float(x1 / img_width),
                "v_in": float(y1 / img_height),
                "u_out": float(x2 / img_width),
                "v_out": float(y2 / img_height),
                "u_centroid": xc_norm,
                "v_centroid": yc_norm,
                "streak_length_px": float(streak_len),
                "streak_angle_deg": float(math.degrees(theta_rad))
            }
        }

    @staticmethod
    def format_6dof_pose_matrix(
        rotation_matrix: np.ndarray,
        translation_vector: np.ndarray
    ) -> Dict[str, Any]:
        """
        Formats 6-DoF relative pose [R | t] in SE(3) for autonomous rendezvous/docking (SPADEX).
        """
        return {
            "rotation_matrix_3x3": rotation_matrix.tolist(),
            "translation_vector_m": [float(t) for t in translation_vector],
            "distance_m": float(np.linalg.norm(translation_vector))
        }

    @staticmethod
    def format_yolo11_obb_txt(obb_list: List[Dict[str, Any]]) -> str:
        """Exports standard YOLO11-OBB format text lines: class x1 y1 x2 y2 x3 y3 x4 y4."""
        lines = []
        for item in obb_list:
            poly = item.get("polygon_corners", [])
            if len(poly) == 4:
                coords = " ".join([f"{p[0]:.6f} {p[1]:.6f}" for p in poly])
                lines.append(f"0 {coords}")
            else:
                obb = item.get("yolo_obb", [])
                lines.append(f"{int(obb[0])} {obb[1]:.6f} {obb[2]:.6f} {obb[3]:.6f} {obb[4]:.6f} {obb[5]:.6f}")
        return "\n".join(lines)
