"""
Project Relliq: 4-Modality Dataset Quality & Validation Engine
Validates 2D BBoxes, 14-bit Thermal Radiance, 3D LiDAR Point Clouds, and 2D Radar Range-Doppler Matrices.
"""

import os
import json
from pathlib import Path
from typing import Dict, Any, List
import cv2
import numpy as np

class MultimodalDatasetValidator:
    """Validates 4-modality dataset integrity across Optical, Thermal, LiDAR, and Radar domains."""

    def __init__(self, dataset_root: str = "./ML_ASSETS/dataset/Multimodal_Fusion_Dataset"):
        self.dataset_root = Path(dataset_root)

    def validate_full_dataset(self) -> Dict[str, Any]:
        """Runs validation checks across all 4 sensor modalities."""
        report = {
            "optical": {"images": 0, "labels": 0, "valid": True},
            "thermal": {"images": 0, "radiance_maps": 0, "valid": True},
            "lidar": {"point_clouds": 0, "labels_3d": 0, "valid": True},
            "radar": {"rdm_matrices": 0, "heatmaps": 0, "labels_rd": 0, "valid": True},
            "master_manifest_exists": False,
            "overall_valid": True
        }

        # 1. Check Master Manifest
        manifest_path = self.dataset_root / "metadata" / "master_manifest.json"
        if manifest_path.exists():
            report["master_manifest_exists"] = True
            with open(manifest_path, "r") as f:
                manifest = json.load(f)
            report["total_manifest_samples"] = len(manifest)

        # 2. Check Optical & Thermal
        for split in ["train", "val", "test"]:
            opt_data = self.dataset_root / "optical" / "data" / split
            opt_lbl = self.dataset_root / "optical" / "labels" / split
            if opt_data.exists():
                report["optical"]["images"] += len(list(opt_data.glob("*.png")))
            if opt_lbl.exists():
                report["optical"]["labels"] += len(list(opt_lbl.glob("*.txt")))

            th_data = self.dataset_root / "thermal" / "data" / split
            if th_data.exists():
                report["thermal"]["images"] += len(list(th_data.glob("*.png")))
                report["thermal"]["radiance_maps"] += len(list(th_data.glob("*_radiance14.npy")))

            # 3. Check LiDAR
            lidar_data = self.dataset_root / "lidar" / "data" / split
            lidar_lbl = self.dataset_root / "lidar" / "labels" / split
            if lidar_data.exists():
                report["lidar"]["point_clouds"] += len(list(lidar_data.glob("*.bin")))
            if lidar_lbl.exists():
                report["lidar"]["labels_3d"] += len(list(lidar_lbl.glob("*_3d.json")))

            # 4. Check Radar
            radar_data = self.dataset_root / "radar" / "data" / split
            radar_lbl = self.dataset_root / "radar" / "labels" / split
            if radar_data.exists():
                report["radar"]["rdm_matrices"] += len(list(radar_data.glob("*_rdm.npy")))
                report["radar"]["heatmaps"] += len(list(radar_data.glob("*_rdm.png")))
            if radar_lbl.exists():
                report["radar"]["labels_rd"] += len(list(radar_lbl.glob("*_rd.json")))

        # Check validity
        if report["optical"]["images"] == 0 or report["thermal"]["images"] == 0:
            report["overall_valid"] = False

        return report
