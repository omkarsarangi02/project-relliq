"""
Project Relliq: Master 4-Modality Dataset Orchestrator (Multi-Temporal Burst Synchronizer)
Synchronizes:
- Optical Star Trackers / Ground Telescopes (Moffat/Airy PSF, starfields, cosmic rays, blooming)
- Thermal Infrared LWIR (14-bit Radiance, FPN readout banding, 180-320K diffuse emission)
- Spaceborne LiDAR (3D Point Cloud [X, Y, Z, Intensity], range jitter, 3D OBBs)
- Spaceborne X/K-Band Radar (2D Range-Doppler Matrix, Rayleigh noise, target peak PSF)
Logs synchronized physical ground truth and YOLO11-OBB annotations in master_manifest.json.
"""

import os
import json
import random
import math
import cv2
import numpy as np
from pathlib import Path
from typing import Dict, Any, List, Tuple, Optional

from relliq.generators.optical_engine import OpticalSensorEngine
from relliq.generators.thermal_engine import ThermalSensorEngine
from relliq.generators.lidar_engine import LidarSensorEngine
from relliq.generators.radar_engine import RadarSensorEngine
from relliq.core.annotations import MultiTemporalAnnotationExporter

class MultimodalDatasetOrchestrator:
    """Master orchestrator generating synchronized 4-modality sensor datasets."""

    def __init__(
        self,
        temp_debris_dir: str = "./temp_debris",
        output_root_dir: str = "./ML_ASSETS/dataset/Multimodal_Fusion_Dataset",
        img_size: int = 640
    ):
        self.temp_debris_dir = Path(temp_debris_dir)
        self.output_root = Path(output_root_dir)
        self.img_size = img_size

        self.optical_engine = OpticalSensorEngine()
        self.thermal_engine = ThermalSensorEngine()
        self.lidar_engine = LidarSensorEngine()
        self.radar_engine = RadarSensorEngine()

        self._setup_directories()

    def _setup_directories(self):
        """Creates synchronized folder structure for all 4 modalities and metadata."""
        for mod in ["optical", "thermal", "lidar", "radar"]:
            for split in ["train", "val", "test"]:
                (self.output_root / mod / "data" / split).mkdir(parents=True, exist_ok=True)
                (self.output_root / mod / "labels" / split).mkdir(parents=True, exist_ok=True)
                (self.output_root / mod / "labels_obb" / split).mkdir(parents=True, exist_ok=True)

        (self.output_root / "metadata").mkdir(parents=True, exist_ok=True)

    def synthesize_multimodal_sample(
        self,
        foreground_rgba: np.ndarray,
        stem: str,
        split: str = "train",
        flare_tier: str = "none",
        thermal_state: str = "hot",
        distance_m: float = 850.0,
        radius_m: float = 1.2,
        radial_velocity_ms: float = 15.0,
        include_earth_limb: bool = False,
        obb_annotation: Optional[Dict[str, Any]] = None,
        pose_6dof: Optional[Dict[str, Any]] = None,
        timeline_meta: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Synthesizes all 4 modalities for a single time step S(t) and saves to disk.
        """
        h, w = foreground_rgba.shape[:2]

        # ----------------------------------------------------------------------
        # 1. Optical Channel Synthesis (Airy Disk / PSF Convolved)
        # ----------------------------------------------------------------------
        starfield = self.optical_engine.generate_starfield(width=w, height=h)
        fg_convolved = self.optical_engine.apply_point_spread_function(foreground_rgba, psf_sigma=1.3)

        if fg_convolved.shape[2] == 4:
            alpha = fg_convolved[:, :, 3].astype(np.float32) / 255.0
            fg_bgr = fg_convolved[:, :, :3].astype(np.float32)
            bg_bgr = starfield.astype(np.float32)
            opt_blended = (fg_bgr * alpha[:, :, None] + bg_bgr * (1.0 - alpha[:, :, None])).astype(np.uint8)
        else:
            opt_blended = cv2.addWeighted(fg_convolved[:, :, :3], 0.85, starfield, 0.15, 0)

        opt_flared = self.optical_engine.apply_solar_flare(opt_blended, flare_tier=flare_tier)
        opt_bloomed = self.optical_engine.apply_sensor_blooming(opt_flared)
        opt_cosmic = self.optical_engine.inject_cosmic_ray_strikes(opt_bloomed)
        opt_final = self.optical_engine.add_sensor_noise(opt_cosmic)

        # ----------------------------------------------------------------------
        # 2. Thermal LWIR Channel Synthesis (14-bit Radiance & FPN Striping)
        # ----------------------------------------------------------------------
        radiance_14bit, thermal_8bit_bgr = self.thermal_engine.composite_thermal_frame(
            foreground_mask=foreground_rgba,
            thermal_state=thermal_state,
            width=w,
            height=h,
            include_earth_limb=include_earth_limb
        )

        # ----------------------------------------------------------------------
        # 3. Spaceborne LiDAR Point Cloud Synthesis
        # ----------------------------------------------------------------------
        point_cloud_3d, lidar_labels = self.lidar_engine.sample_point_cloud_from_mask(
            mask_rgba=foreground_rgba,
            target_distance_m=distance_m,
            target_radius_m=radius_m
        )

        # ----------------------------------------------------------------------
        # 4. Spaceborne X-Band Radar Range-Doppler Matrix Synthesis
        # ----------------------------------------------------------------------
        rcs_m2 = math.pi * (radius_m ** 2) * random.uniform(0.7, 1.4)
        rdm_power, rdm_heatmap, radar_labels = self.radar_engine.generate_range_doppler_matrix(
            target_distance_m=distance_m,
            target_radial_velocity_ms=radial_velocity_ms,
            target_rcs_m2=rcs_m2
        )

        # ----------------------------------------------------------------------
        # 5. Extract 2D BBoxes and YOLO11-OBB
        # ----------------------------------------------------------------------
        alpha_mask = foreground_rgba[:, :, 3] if foreground_rgba.shape[2] == 4 else cv2.cvtColor(foreground_rgba, cv2.COLOR_BGR2GRAY)
        contours, _ = cv2.findContours((alpha_mask > 5).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        yolo_2d_boxes = []
        for c in contours:
            bx, by, bw, bh = cv2.boundingRect(c)
            if bw > 1 and bh > 1:
                xc = (bx + bw / 2.0) / w
                yc = (by + bh / 2.0) / h
                nw = bw / w
                nh = bh / h
                yolo_2d_boxes.append(f"0 {xc:.6f} {yc:.6f} {nw:.6f} {nh:.6f}")

        # If OBB metadata was supplied by burst generator, use it
        yolo_obb_lines = []
        if obb_annotation:
            poly = obb_annotation.get("polygon_corners", [])
            if len(poly) == 4:
                coords = " ".join([f"{p[0]:.6f} {p[1]:.6f}" for p in poly])
                yolo_obb_lines.append(f"0 {coords}")

        # ----------------------------------------------------------------------
        # 6. Save Modality Files to Disk
        # ----------------------------------------------------------------------
        opt_img_path = self.output_root / "optical" / "data" / split / f"{stem}.png"
        opt_lbl_path = self.output_root / "optical" / "labels" / split / f"{stem}.txt"
        opt_obb_path = self.output_root / "optical" / "labels_obb" / split / f"{stem}.txt"
        cv2.imwrite(str(opt_img_path), opt_final)
        with open(opt_lbl_path, "w") as f:
            f.write("\n".join(yolo_2d_boxes))
        with open(opt_obb_path, "w") as f:
            f.write("\n".join(yolo_obb_lines if yolo_obb_lines else yolo_2d_boxes))

        thm_img_path = self.output_root / "thermal" / "data" / split / f"{stem}.png"
        thm_rad_path = self.output_root / "thermal" / "data" / split / f"{stem}_radiance14.npy"
        thm_lbl_path = self.output_root / "thermal" / "labels" / split / f"{stem}.txt"
        cv2.imwrite(str(thm_img_path), thermal_8bit_bgr)
        np.save(str(thm_rad_path), radiance_14bit)
        with open(thm_lbl_path, "w") as f:
            f.write("\n".join(yolo_2d_boxes))

        lidar_bin_path = self.output_root / "lidar" / "data" / split / f"{stem}.bin"
        lidar_lbl_path = self.output_root / "lidar" / "labels" / split / f"{stem}_3d.json"
        self.lidar_engine.save_point_cloud_bin(point_cloud_3d, str(lidar_bin_path))
        with open(lidar_lbl_path, "w") as f:
            json.dump(lidar_labels, f, indent=2)

        radar_npy_path = self.output_root / "radar" / "data" / split / f"{stem}_rdm.npy"
        radar_png_path = self.output_root / "radar" / "data" / split / f"{stem}_rdm.png"
        radar_lbl_path = self.output_root / "radar" / "labels" / split / f"{stem}_rd.json"
        self.radar_engine.save_rdm_npy(rdm_power, str(radar_npy_path))
        cv2.imwrite(str(radar_png_path), rdm_heatmap)
        with open(radar_lbl_path, "w") as f:
            json.dump(radar_labels, f, indent=2)

        return {
            "split": split,
            "optical_file": str(opt_img_path.relative_to(self.output_root)).replace("\\", "/"),
            "thermal_file": str(thm_img_path.relative_to(self.output_root)).replace("\\", "/"),
            "lidar_file": str(lidar_bin_path.relative_to(self.output_root)).replace("\\", "/"),
            "radar_file": str(radar_npy_path.relative_to(self.output_root)).replace("\\", "/"),
            "physical_ground_truth": {
                "distance_m": float(distance_m),
                "radius_m": float(radius_m),
                "radial_velocity_ms": float(radial_velocity_ms),
                "rcs_m2": float(rcs_m2),
                "flare_tier": flare_tier,
                "thermal_state": thermal_state,
                "earth_limb_in_fov": include_earth_limb,
                "timeline": timeline_meta,
                "obb_annotation": obb_annotation,
                "pose_6dof": pose_6dof
            }
        }

    def generate_multimodal_dataset(self) -> Dict[str, Any]:
        """
        Processes all Blender render frames in temp_debris_dir and builds synchronized master manifest.
        """
        labels_json_path = self.temp_debris_dir / "labels.json"
        labels_meta = {}
        if labels_json_path.exists():
            with open(labels_json_path, "r") as f:
                labels_meta = json.load(f)

        render_files = sorted(list(self.temp_debris_dir.glob("*.png")))
        if not render_files:
            print(f"Warning: No render files found in {self.temp_debris_dir}")
            return {"total_samples": 0}

        master_manifest = {}

        for idx, r_file in enumerate(render_files):
            stem = r_file.stem
            fg = cv2.imread(str(r_file), cv2.IMREAD_UNCHANGED)
            if fg is None:
                continue

            # Split partitioning (70% train, 15% val, 15% test)
            rand_val = random.random()
            if rand_val < 0.70:
                split = "train"
            elif rand_val < 0.85:
                split = "val"
            else:
                split = "test"

            meta = labels_meta.get(r_file.name, {})
            dist = meta.get("apparent_distance_m", random.uniform(500.0, 5000.0))
            flare = random.choice(["none", "none", "low", "med", "high"])
            t_state = random.choice(["hot", "hot", "cooling", "cold"])
            earth_limb = (random.random() < 0.20)
            vr = random.uniform(-30.0, 30.0)
            rad = random.uniform(0.5, 2.5)

            sample = self.synthesize_multimodal_sample(
                foreground_rgba=fg,
                stem=stem,
                split=split,
                flare_tier=flare,
                thermal_state=t_state,
                distance_m=dist,
                radius_m=rad,
                radial_velocity_ms=vr,
                include_earth_limb=earth_limb,
                obb_annotation=meta.get("obb_annotation"),
                pose_6dof=meta.get("pose_6dof"),
                timeline_meta=meta.get("timeline")
            )
            master_manifest[stem] = sample

        # Save Master Manifest
        manifest_path = self.output_root / "metadata" / "master_manifest.json"
        with open(manifest_path, "w") as f:
            json.dump(master_manifest, f, indent=2)

        print(f"4-Modality Dataset Generation Complete: {len(master_manifest)} synchronized scene packages.")
        return {"total_samples": len(master_manifest), "modalities": ["optical", "thermal", "lidar", "radar"]}
