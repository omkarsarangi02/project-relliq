"""
Project Relliq: Stratified Factor-Grid Matrix Dataset Generator
Orchestrates large-scale, physically consistent multi-modal dataset generation across:
- Target Assets: PSLV PS4, Cartosat-2, GSAT, Procedural Debris
- Tracking Modes: Sidereal tracking vs Rate tracking (Gaia DR3 astrometry)
- Atmospheric Seeing: Moffat PSF (Mount Abu / Hanle observatories) vs Spaceborne Airy Disk
- Illumination & Flares: Sunlit, Penumbra, Eclipse + 4-Tier Solar Glare
- Thermal States: Hot (350-400K), Cooling, Cold (150-200K) + Microbolometer FPN Striping
- Modalities: Optical (2D/OBB), Thermal (14-bit Radiance), LiDAR (3D Point Cloud), Radar (RDM)
- Hard Negatives: Starfields with cosmic rays, blooming spikes, Earth limb, zero debris.
Exports standard YOLO data.yaml, data_obb.yaml, and master_manifest.json.
"""

import os
import json
import random
import math
from typing import Dict, Any, List, Tuple, Optional
from pathlib import Path
import cv2
import numpy as np

from relliq.core.constants import FACTOR_GRID_BUCKETS, TOTAL_MIN_TARGET_FRAMES
from relliq.generators.optical_engine import OpticalSensorEngine
from relliq.generators.thermal_engine import ThermalSensorEngine
from relliq.generators.lidar_engine import SpaceborneLiDAREngine
from relliq.generators.radar_engine import SpaceborneRadarEngine
from relliq.generators.astrometry_engine import AstrometricStarfieldEngine, GroundObservatoryOpticalEngine
from relliq.core.annotations import MultiTemporalAnnotationExporter

class StratifiedFactorGridGenerator:
    """Master multi-sensor dataset generator producing labeled training datasets for ML vision & tracking."""

    ASSET_CLASSES = {
        "pslv_ps4": 0,
        "cartosat_2": 1,
        "gsat": 2,
        "procedural_debris": 3
    }

    def __init__(
        self,
        output_root: str = "./ML_ASSETS/dataset/Multimodal_Fusion_Dataset",
        img_size: int = 640
    ):
        self.output_root = Path(output_root)
        self.img_size = img_size

        self.optical_engine = OpticalSensorEngine()
        self.thermal_engine = ThermalSensorEngine()
        self.lidar_engine = SpaceborneLiDAREngine()
        self.radar_engine = SpaceborneRadarEngine()

        self._setup_directories()

    def _setup_directories(self):
        """Builds dataset directory structure for all modalities and label formats."""
        for mod in ["optical", "thermal", "lidar", "radar"]:
            for split in ["train", "val", "test"]:
                (self.output_root / mod / "data" / split).mkdir(parents=True, exist_ok=True)
                (self.output_root / mod / "labels" / split).mkdir(parents=True, exist_ok=True)
                (self.output_root / mod / "labels_obb" / split).mkdir(parents=True, exist_ok=True)

        (self.output_root / "metadata").mkdir(parents=True, exist_ok=True)

    def generate_balanced_sampling_plan(
        self,
        total_samples: int = 100,
        negative_ratio: float = 0.15,
        burst_length: int = 4
    ) -> List[Dict[str, Any]]:
        """
        Creates a stratified sampling matrix balancing target types, tracking modes,
        flares, thermal states, and hard negatives.
        """
        plan = []
        num_negatives = int(total_samples * negative_ratio)
        num_positives = total_samples - num_negatives

        targets = ["pslv_ps4", "cartosat_2", "gsat", "procedural_debris"]
        modes = ["sidereal", "rate_tracking"]
        flares = ["none", "none", "low", "med", "high"]
        thermals = ["hot", "hot", "cooling", "cold"]
        illums = ["sunlit", "sunlit", "penumbra", "eclipse"]
        seeings = [1.2, 2.2, 3.0] # Moffat seeing FWHM px

        # 1. Positive Sequences (with debris streaks / objects)
        for i in range(num_positives):
            target = targets[i % len(targets)]
            mode = modes[i % len(modes)]
            flare = flares[i % len(flares)]
            thermal = thermals[i % len(thermals)]
            illum = illums[i % len(illums)]
            seeing = seeings[i % len(seeings)]
            earth_limb = (random.random() < 0.20)

            # Assign train / val / test split
            rand_split = random.random()
            split = "train" if rand_split < 0.70 else ("val" if rand_split < 0.85 else "test")

            plan.append({
                "sample_index": i,
                "is_negative": False,
                "target_type": target,
                "class_id": self.ASSET_CLASSES[target],
                "tracking_mode": mode,
                "flare_tier": flare,
                "thermal_state": thermal,
                "illumination": illum,
                "seeing_fwhm_px": seeing,
                "include_earth_limb": earth_limb,
                "distance_m": random.uniform(800.0, 6500.0),
                "radius_m": random.uniform(0.4, 2.2),
                "radial_velocity_ms": random.uniform(-35.0, 35.0),
                "split": split
            })

        # 2. Hard Negatives (Empty starfields with cosmic rays, blooming spikes, Earth limb, 0 debris)
        for j in range(num_negatives):
            idx = num_positives + j
            flare = random.choice(["none", "low", "med", "high"])
            thermal = random.choice(["cold", "cooling"])
            mode = random.choice(["sidereal", "rate_tracking"])
            seeing = random.choice(seeings)
            earth_limb = (random.random() < 0.35)

            rand_split = random.random()
            split = "train" if rand_split < 0.70 else ("val" if rand_split < 0.85 else "test")

            plan.append({
                "sample_index": idx,
                "is_negative": True,
                "target_type": "none",
                "class_id": -1,
                "tracking_mode": mode,
                "flare_tier": flare,
                "thermal_state": thermal,
                "illumination": "sunlit",
                "seeing_fwhm_px": seeing,
                "include_earth_limb": earth_limb,
                "distance_m": 0.0,
                "radius_m": 0.0,
                "radial_velocity_ms": 0.0,
                "split": split
            })

        random.shuffle(plan)
        return plan

    def synthesize_sample_from_spec(self, spec: Dict[str, Any], stem: str) -> Dict[str, Any]:
        """
        Synthesizes a complete synchronized 4-modality sample package from physical specification.
        """
        w, h = self.img_size, self.img_size
        split = spec["split"]
        is_neg = spec["is_negative"]
        class_id = spec["class_id"]

        # Telescope pointing coordinates
        ra_center = random.uniform(0.0, 360.0)
        dec_center = random.uniform(-60.0, 60.0)

        # ----------------------------------------------------------------------
        # 1. Optical Channel Synthesis (Gaia DR3 Astrometry + Moffat Seeing + PSF)
        # ----------------------------------------------------------------------
        stars = AstrometricStarfieldEngine.query_gaia_dr3_cone(
            ra_deg=ra_center,
            dec_deg=dec_center,
            radius_deg=0.40,
            max_stars=random.randint(150, 350)
        )
        optical_bg = GroundObservatoryOpticalEngine.render_astrometric_starfield(
            stars=stars,
            center_ra_deg=ra_center,
            center_dec_deg=dec_center,
            fov_deg=0.57,
            img_width=w,
            img_height=h,
            tracking_mode=spec["tracking_mode"],
            seeing_fwhm_px=spec["seeing_fwhm_px"]
        )

        yolo_2d_lines = []
        yolo_obb_lines = []
        obb_meta = None
        streak_layer = np.zeros((h, w, 3), dtype=np.float32)

        if not is_neg:
            # Generate moving streak trajectory across exposure window
            streak_len = random.uniform(12.0, 65.0) # Length in pixels
            streak_angle = random.uniform(-math.pi, math.pi)

            # Center position
            cx_px = random.uniform(w * 0.15, w * 0.85)
            cy_px = random.uniform(h * 0.15, h * 0.85)

            dx = (streak_len / 2.0) * math.cos(streak_angle)
            dy = (streak_len / 2.0) * math.sin(streak_angle)

            p_start = (cx_px - dx, cy_px - dy)
            p_end = (cx_px + dx, cy_px + dy)

            # Compute YOLO11-OBB and Vector Tracklet Ground Truth
            obb_meta = MultiTemporalAnnotationExporter.compute_oriented_bounding_box(
                p_start_2d=p_start,
                p_end_2d=p_end,
                cross_section_width_px=random.uniform(4.0, 7.0),
                img_width=w,
                img_height=h
            )

            # Draw physical optical streak with PSF diffraction
            intensity = random.uniform(90.0, 240.0)
            p1_i = (int(p_start[0]), int(p_start[1]))
            p2_i = (int(p_end[0]), int(p_end[1]))
            cv2.line(streak_layer, p1_i, p2_i, (intensity, intensity, intensity), 1, lineType=cv2.LINE_AA)

            # Convolve optical streak with telescope PSF kernel
            psf_kernel = GroundObservatoryOpticalEngine.compute_moffat_psf_kernel(fwhm_px=spec["seeing_fwhm_px"])
            streak_layer = cv2.filter2D(streak_layer, -1, psf_kernel)

            # Standard 2D bounding box
            min_x = max(0, min(p_start[0], p_end[0]) - 4.0)
            max_x = min(w, max(p_start[0], p_end[0]) + 4.0)
            min_y = max(0, min(p_start[1], p_end[1]) - 4.0)
            max_y = min(h, max(p_start[1], p_end[1]) + 4.0)

            bw_norm = (max_x - min_x) / w
            bh_norm = (max_y - min_y) / h
            bx_norm = (min_x + max_x) / (2.0 * w)
            by_norm = (min_y + max_y) / (2.0 * h)
            yolo_2d_lines.append(f"{class_id} {bx_norm:.6f} {by_norm:.6f} {bw_norm:.6f} {bh_norm:.6f}")

            # YOLO11-OBB (4 corner coordinates)
            poly = obb_meta["polygon_corners"]
            coords_str = " ".join([f"{p[0]:.6f} {p[1]:.6f}" for p in poly])
            yolo_obb_lines.append(f"{class_id} {coords_str}")

        # Blend streak onto starfield
        optical_composite = np.clip(optical_bg.astype(np.float32) + streak_layer, 0.0, 255.0).astype(np.uint8)
        opt_flared = self.optical_engine.apply_solar_flare(optical_composite, flare_tier=spec["flare_tier"])
        opt_bloomed = self.optical_engine.apply_sensor_blooming(opt_flared)
        opt_cosmic = self.optical_engine.inject_cosmic_ray_strikes(opt_bloomed)
        opt_final = GroundObservatoryOpticalEngine.apply_cmos_degradation(opt_cosmic)

        # ----------------------------------------------------------------------
        # 2. Thermal LWIR Channel (14-bit Radiance + Microbolometer FPN)
        # ----------------------------------------------------------------------
        thermal_mask = streak_layer[:, :, 0] if not is_neg else np.zeros((h, w), dtype=np.float32)
        radiance_14bit, thermal_8bit = self.thermal_engine.composite_thermal_frame(
            foreground_mask=thermal_mask,
            thermal_state=spec["thermal_state"],
            width=w,
            height=h,
            include_earth_limb=spec["include_earth_limb"]
        )

        # ----------------------------------------------------------------------
        # 3. Spaceborne LiDAR Point Cloud (3D [X, Y, Z, Intensity] & 3D OBB)
        # ----------------------------------------------------------------------
        if not is_neg:
            point_cloud_3d, lidar_labels = self.lidar_engine.sample_point_cloud_from_mask(
                mask_rgba=streak_layer,
                target_distance_m=spec["distance_m"],
                target_radius_m=spec["radius_m"]
            )
        else:
            point_cloud_3d = np.zeros((0, 4), dtype=np.float32)
            lidar_labels = {"target_present": False, "num_returns": 0}

        # ----------------------------------------------------------------------
        # 4. Spaceborne Radar (2D Range-Doppler Matrix)
        # ----------------------------------------------------------------------
        if not is_neg:
            rcs_m2 = math.pi * (spec["radius_m"] ** 2) * random.uniform(0.7, 1.4)
            rdm_power, rdm_heatmap, radar_labels = self.radar_engine.generate_range_doppler_matrix(
                target_distance_m=spec["distance_m"],
                target_radial_velocity_ms=spec["radial_velocity_ms"],
                target_rcs_m2=rcs_m2
            )
        else:
            rdm_power = self.radar_engine.generate_noise_floor()
            rdm_heatmap = self.radar_engine.render_rdm_heatmap(rdm_power)
            radar_labels = {"target_present": False, "targets": []}

        # ----------------------------------------------------------------------
        # 5. Save Files to Disk
        # ----------------------------------------------------------------------
        opt_img_path = self.output_root / "optical" / "data" / split / f"{stem}.png"
        opt_lbl_path = self.output_root / "optical" / "labels" / split / f"{stem}.txt"
        opt_obb_path = self.output_root / "optical" / "labels_obb" / split / f"{stem}.txt"

        cv2.imwrite(str(opt_img_path), opt_final)
        with open(opt_lbl_path, "w") as f:
            f.write("\n".join(yolo_2d_lines))
        with open(opt_obb_path, "w") as f:
            f.write("\n".join(yolo_obb_lines))

        thm_img_path = self.output_root / "thermal" / "data" / split / f"{stem}.png"
        thm_rad_path = self.output_root / "thermal" / "data" / split / f"{stem}_radiance14.npy"
        thm_lbl_path = self.output_root / "thermal" / "labels" / split / f"{stem}.txt"
        thm_obb_path = self.output_root / "thermal" / "labels_obb" / split / f"{stem}.txt"

        cv2.imwrite(str(thm_img_path), thermal_8bit)
        np.save(str(thm_rad_path), radiance_14bit)
        with open(thm_lbl_path, "w") as f:
            f.write("\n".join(yolo_2d_lines))
        with open(thm_obb_path, "w") as f:
            f.write("\n".join(yolo_obb_lines))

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
            "is_negative": is_neg,
            "target_type": spec["target_type"],
            "class_id": class_id,
            "optical_file": str(opt_img_path.relative_to(self.output_root)).replace("\\", "/"),
            "thermal_file": str(thm_img_path.relative_to(self.output_root)).replace("\\", "/"),
            "lidar_file": str(lidar_bin_path.relative_to(self.output_root)).replace("\\", "/"),
            "radar_file": str(radar_npy_path.relative_to(self.output_root)).replace("\\", "/"),
            "physical_ground_truth": {
                "distance_m": float(spec["distance_m"]),
                "radius_m": float(spec["radius_m"]),
                "radial_velocity_ms": float(spec["radial_velocity_ms"]),
                "flare_tier": spec["flare_tier"],
                "thermal_state": spec["thermal_state"],
                "tracking_mode": spec["tracking_mode"],
                "seeing_fwhm_px": spec["seeing_fwhm_px"],
                "earth_limb_in_fov": spec["include_earth_limb"],
                "pointing_ra_deg": ra_center,
                "pointing_dec_deg": dec_center,
                "obb_annotation": obb_meta
            }
        }

    def generate_full_factor_grid_dataset(self, total_samples: int = 50) -> Dict[str, Any]:
        """
        Executes stratified factor-grid generation and exports standard YOLO dataset configuration files.
        """
        print(f"\n=== Project Relliq: Generating Stratified Factor-Grid Multi-Modal Dataset ({total_samples} samples) ===")
        plan = self.generate_balanced_sampling_plan(total_samples=total_samples)

        master_manifest = {}
        counts = {"train": 0, "val": 0, "test": 0, "negatives": 0}

        for idx, spec in enumerate(plan):
            stem = f"relliq_syn_{idx:06d}"
            sample_entry = self.synthesize_sample_from_spec(spec, stem)
            master_manifest[stem] = sample_entry

            counts[spec["split"]] += 1
            if spec["is_negative"]:
                counts["negatives"] += 1

            if (idx + 1) % 10 == 0 or (idx + 1) == total_samples:
                print(f"Synthesized [{idx+1}/{total_samples}] samples (Train: {counts['train']}, Val: {counts['val']}, Test: {counts['test']})")

        # Save Master Manifest
        manifest_path = self.output_root / "metadata" / "master_manifest.json"
        with open(manifest_path, "w") as f:
            json.dump(master_manifest, f, indent=2)

        # Export standard YOLO data.yaml & data_obb.yaml
        self._export_yolo_yaml_configs()

        print(f"\nStratified Dataset Generation Complete: {len(master_manifest)} samples written to {self.output_root}")
        return {
            "total_samples": len(master_manifest),
            "split_breakdown": counts,
            "manifest_path": str(manifest_path),
            "modalities": ["optical", "thermal", "lidar", "radar"]
        }

    def _export_yolo_yaml_configs(self):
        """Generates standard YOLOv8/YOLO11 data.yaml and data_obb.yaml configuration files."""
        # 1. Optical 2D YOLO config
        yaml_content = f"""# Project Relliq: Multi-Modal Space Debris Detection Dataset (Optical 2D)
path: {self.output_root.resolve().as_posix()}/optical
train: data/train
val: data/val
test: data/test

# Classes (ISRO Target Asset Library)
names:
  0: pslv_ps4
  1: cartosat_2
  2: gsat
  3: procedural_debris
"""
        with open(self.output_root / "optical" / "data.yaml", "w") as f:
            f.write(yaml_content)

        # 2. Optical YOLO11-OBB config
        yaml_obb_content = f"""# Project Relliq: Oriented Bounding Box (YOLO11-OBB) Dataset
path: {self.output_root.resolve().as_posix()}/optical
train: data/train
val: data/val
test: data/test

# Classes (ISRO Target Asset Library)
names:
  0: pslv_ps4
  1: cartosat_2
  2: gsat
  3: procedural_debris
"""
        with open(self.output_root / "optical" / "data_obb.yaml", "w") as f:
            f.write(yaml_obb_content)

        # 3. Thermal 2D YOLO config
        with open(self.output_root / "thermal" / "data.yaml", "w") as f:
            f.write(yaml_content.replace("/optical", "/thermal"))
