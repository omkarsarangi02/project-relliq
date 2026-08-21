"""
Project Relliq: Dual-Modality (Optical + Thermal) Factor-Grid Compositor
Blends 3D Blender foregrounds with 2D Optical and Thermal sensor physics.
Exports synchronized Optical and Thermal paired datasets with unified YOLO labels.
"""

import os
import json
import random
import cv2
import numpy as np
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple

from relliq.generators.optical_engine import OpticalSensorEngine
from relliq.generators.thermal_engine import ThermalSensorEngine
from relliq.core.constants import FACTOR_GRID_BUCKETS

class DualModalityCompositor:
    """Orchestrates multi-spectral sensor simulation and factor-grid dataset partitioning."""

    def __init__(
        self,
        temp_debris_dir: str = "./temp_debris",
        output_base_dir: str = "./ML_ASSETS/dataset/Hybrid_Fusion_Data"
    ):
        self.temp_debris_dir = Path(temp_debris_dir)
        self.output_base_dir = Path(output_base_dir)
        self.optical_engine = OpticalSensorEngine()
        self.thermal_engine = ThermalSensorEngine()

    def composite_pair(
        self,
        foreground_rgba: np.ndarray,
        flare_tier: str = "none",
        thermal_state: str = "hot",
        illumination_mode: str = "sunlit"
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Creates a synchronized Optical + Thermal frame pair from a transparent 3D render.
        """
        h, w = foreground_rgba.shape[:2]

        # --- 1. Optical Channel Synthesis (Airy Disk / PSF Convolved) ---
        optical_bg = self.optical_engine.generate_starfield(width=w, height=h)
        
        # Convolve foreground with optical PSF to eliminate polygonal CAD mesh edges
        fg_convolved = self.optical_engine.apply_point_spread_function(foreground_rgba, psf_sigma=1.3)

        if fg_convolved.shape[2] == 4:
            alpha = fg_convolved[:, :, 3].astype(np.float32) / 255.0
            fg_bgr = fg_convolved[:, :, :3].astype(np.float32)
            bg_bgr = optical_bg.astype(np.float32)
            optical_blended = (fg_bgr * alpha[:, :, None] + bg_bgr * (1.0 - alpha[:, :, None])).astype(np.uint8)
        else:
            optical_blended = cv2.addWeighted(fg_convolved[:, :, :3], 0.85, optical_bg, 0.15, 0)

        # Ingest 4-Tier Solar Flare
        optical_flared = self.optical_engine.apply_solar_flare(optical_blended, flare_tier=flare_tier)
        # Add Sensor Read & Shot Noise
        optical_final = self.optical_engine.add_sensor_noise(optical_flared)

        # --- 2. Thermal LWIR Channel Synthesis ---
        # Radiometric response with star suppression and FPA noise
        thermal_final = self.thermal_engine.composite_thermal_frame(
            foreground_mask=foreground_rgba,
            thermal_state=thermal_state,
            width=w,
            height=h
        )

        return optical_final, thermal_final

    def generate_negative_frame(self, width: int = 640, height: int = 640, flare_tier: str = "none") -> Tuple[np.ndarray, np.ndarray]:
        """Generates zero-object negative frame (background stars and sensor noise only)."""
        blank_fg = np.zeros((height, width, 4), dtype=np.uint8)
        return self.composite_pair(blank_fg, flare_tier=flare_tier, thermal_state="cold")

    def run_factor_grid_compositing(
        self,
        split_ratios: Tuple[float, float, float] = (0.8, 0.1, 0.1)
    ) -> Dict[str, Any]:
        """
        Executes factor-grid dataset generation across all splits (train, val, test).
        Outputs optical, thermal, and shared labels.
        """
        labels_json_path = self.temp_debris_dir / "labels.json"
        if not labels_json_path.exists():
            raise FileNotFoundError(f"{labels_json_path} not found. Run generate_debris_assets.py first.")

        with open(labels_json_path, "r") as f:
            manifest_data = json.load(f)

        frame_keys = list(manifest_data.keys())
        random.shuffle(frame_keys)
        total_frames = len(frame_keys)

        n_train = int(total_frames * split_ratios[0])
        n_val = int(total_frames * split_ratios[1])
        splits = {
            "train": frame_keys[:n_train],
            "val": frame_keys[n_train:n_train + n_val],
            "test": frame_keys[n_train + n_val:]
        }

        # Setup directory tree
        for split in ["train", "val", "test"]:
            (self.output_base_dir / "optical" / "images" / split).mkdir(parents=True, exist_ok=True)
            (self.output_base_dir / "optical" / "labels" / split).mkdir(parents=True, exist_ok=True)
            (self.output_base_dir / "thermal" / "images" / split).mkdir(parents=True, exist_ok=True)
            (self.output_base_dir / "thermal" / "labels" / split).mkdir(parents=True, exist_ok=True)

        flare_tiers = ["none", "low", "med", "high"]
        thermal_states = ["hot", "cooling", "cold"]

        stats = {"total_processed": 0, "flare_counts": {}, "thermal_counts": {}}

        for split_name, keys in splits.items():
            for fname in keys:
                img_path = self.temp_debris_dir / fname
                if not img_path.exists():
                    continue

                fg = cv2.imread(str(img_path), cv2.IMREAD_UNCHANGED)
                if fg is None:
                    continue

                # Sample factor grid attributes
                flare = random.choice(flare_tiers)
                thermal = random.choice(thermal_states)
                
                meta = manifest_data[fname]
                bboxes = meta.get("bboxes", []) if isinstance(meta, dict) else meta

                opt_img, th_img = self.composite_pair(fg, flare_tier=flare, thermal_state=thermal)

                base_stem = Path(fname).stem
                # Save Optical Image
                cv2.imwrite(str(self.output_base_dir / "optical" / "images" / split_name / f"{base_stem}.png"), opt_img)
                # Save Thermal Image
                cv2.imwrite(str(self.output_base_dir / "thermal" / "images" / split_name / f"{base_stem}.png"), th_img)

                # Save Shared YOLO Label
                label_txt = ""
                for bbox in bboxes:
                    cls_id, xc, yc, bw, bh = bbox
                    label_txt += f"{int(cls_id)} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}\n"

                with open(self.output_base_dir / "optical" / "labels" / split_name / f"{base_stem}.txt", "w") as lf:
                    lf.write(label_txt)
                with open(self.output_base_dir / "thermal" / "labels" / split_name / f"{base_stem}.txt", "w") as lf:
                    lf.write(label_txt)

                stats["total_processed"] += 1
                stats["flare_counts"][flare] = stats["flare_counts"].get(flare, 0) + 1
                stats["thermal_counts"][thermal] = stats["thermal_counts"].get(thermal, 0) + 1

        # Write dataset config.yaml manifests
        for modality in ["optical", "thermal"]:
            yaml_path = self.output_base_dir / modality / "config.yaml"
            cfg = f"""path: {os.path.abspath(self.output_base_dir / modality)}
train: images/train
val: images/val
test: images/test

names:
  0: debris
"""
            with open(yaml_path, "w") as f:
                f.write(cfg)

        print(f"Dual-Modality Factor-Grid Generation Complete: {stats['total_processed']} image pairs.")
        return stats
