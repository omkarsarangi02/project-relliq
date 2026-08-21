"""
Project Relliq: Sequential Multi-Frame Trajectory Generator (Factor-Grid Matrix)
Generates 5,800+ synchronized, multi-temporal frames across sequential orbital passes for:
- Flare level (none/low/med/high): 1,600 frames
- Thermal state (hot/cooling/cold): 1,200 frames
- Object size (small/med/large): 1,200 frames
- Eclipse vs sunlit: 800 frames
- Zero-object (negative) frames: 500 frames
- Multi-object / occlusion scenes: 500 frames
Ensures 100% physical trajectory continuity across consecutive frames (t0, t1, t2, t3, ...)
for Person 2 (YOLO 2D / YOLO11-OBB) and Person 3 (Multi-Object Tracking / Orbit Determination).
"""

import os
import json
import math
import random
import time
from pathlib import Path
from typing import Dict, Any, List, Tuple, Optional
import cv2
import numpy as np
import concurrent.futures

from relliq.core.constants import *
from relliq.generators.optical_engine import OpticalSensorEngine
from relliq.generators.thermal_engine import ThermalSensorEngine
from relliq.generators.lidar_engine import SpaceborneLiDAREngine
from relliq.generators.radar_engine import SpaceborneRadarEngine
from relliq.generators.astrometry_engine import AstrometricStarfieldEngine, GroundObservatoryOpticalEngine
from relliq.core.annotations import MultiTemporalAnnotationExporter

class SequentialTrajectoryGenerator:
    """Orchestrates sequential multi-frame trajectory generation matching the exact Factor-Grid Matrix."""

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
        """Creates standard directory tree for all 4 modalities and labels across splits."""
        for mod in ["optical", "thermal", "lidar", "radar"]:
            for split in ["train", "val", "test"]:
                (self.output_root / mod / "data" / split).mkdir(parents=True, exist_ok=True)
                (self.output_root / mod / "labels" / split).mkdir(parents=True, exist_ok=True)
                (self.output_root / mod / "labels_obb" / split).mkdir(parents=True, exist_ok=True)

        (self.output_root / "metadata").mkdir(parents=True, exist_ok=True)

    def build_master_bucket_plan(self, frames_per_seq: int = 4) -> List[Dict[str, Any]]:
        """
        Builds the master sequence plan covering all 5,800 frames across the required bucket matrix:
        - Flare level (none/low/med/high): 1,600 frames (400 per bucket)
        - Thermal state (hot/cooling/cold): 1,200 frames (400 per bucket)
        - Object size (small/med/large): 1,200 frames (400 per bucket)
        - Eclipse vs sunlit: 800 frames (400 per bucket)
        - Zero-object (negative) frames: 500 frames
        - Multi-object / occlusion scenes: 500 frames
        Total = 5,800 frames
        """
        sequences = []
        seq_counter = 0

        # Helper to assign train / val / test split (70% / 15% / 15%)
        def get_split():
            r = random.random()
            return "train" if r < 0.70 else ("val" if r < 0.85 else "test")

        # 1. Flare Level Sequences (1,600 frames -> 400 sequences of 4 frames)
        flare_tiers = ["none", "low", "med", "high"]
        for flare in flare_tiers:
            num_seqs = 400 // frames_per_seq # 100 seqs = 400 frames
            for _ in range(num_seqs):
                sequences.append({
                    "sequence_id": f"seq_flare_{flare}_{seq_counter:04d}",
                    "category": "flare_level",
                    "flare_tier": flare,
                    "thermal_state": random.choice(["hot", "cooling", "cold"]),
                    "size_category": random.choice(["small", "med", "large"]),
                    "illumination": "sunlit" if flare != "none" else random.choice(["sunlit", "eclipse"]),
                    "is_negative": False,
                    "num_objects": 1,
                    "frames_count": frames_per_seq,
                    "split": get_split()
                })
                seq_counter += 1

        # 2. Thermal State Sequences (1,200 frames -> 300 sequences of 4 frames)
        thermal_states = ["hot", "cooling", "cold"]
        for th in thermal_states:
            num_seqs = 400 // frames_per_seq # 100 seqs = 400 frames
            for _ in range(num_seqs):
                sequences.append({
                    "sequence_id": f"seq_thermal_{th}_{seq_counter:04d}",
                    "category": "thermal_state",
                    "flare_tier": random.choice(["none", "low", "med"]),
                    "thermal_state": th,
                    "size_category": random.choice(["small", "med", "large"]),
                    "illumination": "sunlit" if th == "hot" else random.choice(["sunlit", "eclipse"]),
                    "is_negative": False,
                    "num_objects": 1,
                    "frames_count": frames_per_seq,
                    "split": get_split()
                })
                seq_counter += 1

        # 3. Object Size Sequences (1,200 frames -> 300 sequences of 4 frames)
        sizes = ["small", "med", "large"]
        for sz in sizes:
            num_seqs = 400 // frames_per_seq # 100 seqs = 400 frames
            for _ in range(num_seqs):
                sequences.append({
                    "sequence_id": f"seq_size_{sz}_{seq_counter:04d}",
                    "category": "object_size",
                    "flare_tier": random.choice(["none", "low", "med"]),
                    "thermal_state": random.choice(["hot", "cooling", "cold"]),
                    "size_category": sz,
                    "illumination": random.choice(["sunlit", "eclipse"]),
                    "is_negative": False,
                    "num_objects": 1,
                    "frames_count": frames_per_seq,
                    "split": get_split()
                })
                seq_counter += 1

        # 4. Eclipse vs Sunlit Sequences (800 frames -> 200 sequences of 4 frames)
        illums = ["sunlit", "eclipse"]
        for ill in illums:
            num_seqs = 400 // frames_per_seq # 100 seqs = 400 frames
            for _ in range(num_seqs):
                sequences.append({
                    "sequence_id": f"seq_illum_{ill}_{seq_counter:04d}",
                    "category": "eclipse_vs_sunlit",
                    "flare_tier": "none" if ill == "eclipse" else random.choice(["none", "low", "med"]),
                    "thermal_state": "cold" if ill == "eclipse" else random.choice(["hot", "cooling"]),
                    "size_category": random.choice(["small", "med", "large"]),
                    "illumination": ill,
                    "is_negative": False,
                    "num_objects": 1,
                    "frames_count": frames_per_seq,
                    "split": get_split()
                })
                seq_counter += 1

        # 5. Zero-Object (Negative) Frames (500 frames -> 125 sequences of 4 frames)
        num_neg_seqs = 500 // frames_per_seq # 125 seqs = 500 frames
        for _ in range(num_neg_seqs):
            sequences.append({
                "sequence_id": f"seq_negative_{seq_counter:04d}",
                "category": "negative_zero_object",
                "flare_tier": random.choice(["none", "low", "med"]),
                "thermal_state": "cold",
                "size_category": "none",
                "illumination": random.choice(["sunlit", "eclipse"]),
                "is_negative": True,
                "num_objects": 0,
                "frames_count": frames_per_seq,
                "split": get_split()
            })
            seq_counter += 1

        # 6. Multi-Object / Occlusion Sequences (500 frames -> 125 sequences of 4 frames)
        num_multi_seqs = 500 // frames_per_seq # 125 seqs = 500 frames
        for _ in range(num_multi_seqs):
            sequences.append({
                "sequence_id": f"seq_multiobj_{seq_counter:04d}",
                "category": "multi_object_occlusion",
                "flare_tier": random.choice(["none", "low", "med"]),
                "thermal_state": random.choice(["hot", "cooling"]),
                "size_category": "mixed",
                "illumination": "sunlit",
                "is_negative": False,
                "num_objects": random.randint(2, 4),
                "frames_count": frames_per_seq,
                "split": get_split()
            })
            seq_counter += 1

        random.shuffle(sequences)
        return sequences

    def generate_single_sequence(self, seq_spec: Dict[str, Any]) -> List[Dict[str, Any]]:
        """
        Generates a physically continuous multi-frame trajectory sequence across all 4 sensors.
        """
        w, h = self.img_size, self.img_size
        split = seq_spec["split"]
        seq_id = seq_spec["sequence_id"]
        num_frames = seq_spec["frames_count"]
        is_neg = seq_spec["is_negative"]
        num_objs = seq_spec["num_objects"]

        # 1. Consistent Celestial Telescope Pointing for this pass
        ra_center = random.uniform(0.0, 360.0)
        dec_center = random.uniform(-65.0, 65.0)
        tracking_mode = random.choice(["sidereal", "rate_tracking"])
        seeing_fwhm = random.choice([1.2, 2.0, 2.8])

        # Pre-query Gaia DR3 stars for consistent astronomical background
        stars = AstrometricStarfieldEngine.query_gaia_dr3_cone(
            ra_deg=ra_center,
            dec_deg=dec_center,
            radius_deg=0.42,
            max_stars=random.randint(160, 320)
        )
        base_starfield = GroundObservatoryOpticalEngine.render_astrometric_starfield(
            stars=stars,
            center_ra_deg=ra_center,
            center_dec_deg=dec_center,
            fov_deg=0.57,
            img_width=w,
            img_height=h,
            tracking_mode=tracking_mode,
            seeing_fwhm_px=seeing_fwhm
        )

        # 2. Initialize Debris Objects and Kinematic Trajectories
        objects = []
        targets = ["pslv_ps4", "cartosat_2", "gsat", "procedural_debris"]
        if not is_neg:
            for obj_idx in range(num_objs):
                target_type = random.choice(targets)
                class_id = self.ASSET_CLASSES[target_type]

                # Map size category to physical radius
                sz_cat = seq_spec["size_category"]
                if sz_cat == "small":
                    radius_m = random.uniform(0.08, 0.45)
                elif sz_cat == "large":
                    radius_m = random.uniform(1.8, 3.5)
                else: # med or mixed
                    radius_m = random.uniform(0.5, 1.6)

                # Initial 2D pixel trajectory parameters
                # Center initial position and controlled velocity across sequence
                u0 = random.uniform(w * 0.25, w * 0.75)
                v0 = random.uniform(h * 0.25, h * 0.75)
                speed_px_s = random.uniform(8.0, 24.0) # Moves 60 to 180 px over full 4-frame pass
                angle_rad = random.uniform(-math.pi, math.pi)
                vu = speed_px_s * math.cos(angle_rad)
                vv = speed_px_s * math.sin(angle_rad)

                # 3D Physical Parameters
                dist_0_m = random.uniform(1200.0, 6000.0)
                v_radial_ms = random.uniform(-25.0, 25.0) # Range rate (m/s)
                rcs_m2 = math.pi * (radius_m ** 2) * random.uniform(0.8, 1.3)

                objects.append({
                    "track_id": obj_idx + 1,
                    "target_type": target_type,
                    "class_id": class_id,
                    "radius_m": radius_m,
                    "u0": u0,
                    "v0": v0,
                    "vu": vu,
                    "vv": vv,
                    "dist_0_m": dist_0_m,
                    "v_radial_ms": v_radial_ms,
                    "rcs_m2": rcs_m2
                })

        # 3. Generate Sequential Timed Frames (t0, t1, t2, t3, ...)
        # Cadence: 2.0s exposure + 0.5s readout = 2.5s step
        dt_exposure = 2.0
        dt_readout = 0.5
        dt_step = dt_exposure + dt_readout

        sequence_records = []

        for f_idx in range(num_frames):
            t_start = f_idx * dt_step
            t_end = t_start + dt_exposure
            t_mid = 0.5 * (t_start + t_end)
            frame_stem = f"{seq_id}_frame_{f_idx:04d}"

            yolo_2d_lines = []
            yolo_obb_lines = []
            frame_objects_meta = []
            streak_layer = np.zeros((h, w, 3), dtype=np.float32)

            for obj in objects:
                # Continuous trajectory progression across time
                u_in = obj["u0"] + obj["vu"] * t_start
                v_in = obj["v0"] + obj["vv"] * t_start
                u_out = obj["u0"] + obj["vu"] * t_end
                v_out = obj["v0"] + obj["vv"] * t_end

                # Check if visible within sensor viewport
                min_u = min(u_in, u_out)
                max_u = max(u_in, u_out)
                min_v = min(v_in, v_out)
                max_v = max(v_in, v_out)

                if max_u < 0 or min_u > w or max_v < 0 or min_v > h:
                    continue # Object completely off-sensor on this frame

                # Clip within frame boundaries for bounding box
                min_x = max(0.0, min_u - 3.0)
                max_x = min(float(w), max_u + 3.0)
                min_y = max(0.0, min_v - 3.0)
                max_y = min(float(h), max_v + 3.0)

                bw_norm = (max_x - min_x) / w
                bh_norm = (max_y - min_y) / h
                bx_norm = (min_x + max_x) / (2.0 * w)
                by_norm = (min_y + max_y) / (2.0 * h)

                if bw_norm > 0.001 and bh_norm > 0.001:
                    yolo_2d_lines.append(f"{obj['class_id']} {bx_norm:.6f} {by_norm:.6f} {bw_norm:.6f} {bh_norm:.6f}")

                # Compute YOLO11-OBB and Vector Tracklet Annotation
                obb_meta = MultiTemporalAnnotationExporter.compute_oriented_bounding_box(
                    p_start_2d=(u_in, v_in),
                    p_end_2d=(u_out, v_out),
                    cross_section_width_px=max(3.0, obj["radius_m"] * 2.5),
                    img_width=w,
                    img_height=h
                )
                poly = obb_meta["polygon_corners"]
                coords_str = " ".join([f"{np.clip(p[0], 0.0, 1.0):.6f} {np.clip(p[1], 0.0, 1.0):.6f}" for p in poly])
                yolo_obb_lines.append(f"{obj['class_id']} {coords_str}")

                # Draw optical streak convolved with Moffat seeing PSF
                intensity = random.uniform(110.0, 240.0) if seq_spec["illumination"] == "sunlit" else random.uniform(30.0, 70.0)
                p1_i = (int(np.clip(u_in, 0, w-1)), int(np.clip(v_in, 0, h-1)))
                p2_i = (int(np.clip(u_out, 0, w-1)), int(np.clip(v_out, 0, h-1)))
                cv2.line(streak_layer, p1_i, p2_i, (intensity, intensity, intensity), 1, lineType=cv2.LINE_AA)

                # Continuous 3D distance and velocity evolution
                curr_dist_m = obj["dist_0_m"] + obj["v_radial_ms"] * t_mid
                frame_objects_meta.append({
                    "track_id": obj["track_id"],
                    "target_type": obj["target_type"],
                    "class_id": obj["class_id"],
                    "distance_m": float(curr_dist_m),
                    "radial_velocity_ms": float(obj["v_radial_ms"]),
                    "radius_m": float(obj["radius_m"]),
                    "obb_annotation": obb_meta
                })

            # Convolve optical streaks with telescope seeing PSF
            psf_kernel = GroundObservatoryOpticalEngine.compute_moffat_psf_kernel(fwhm_px=seeing_fwhm)
            streak_layer = cv2.filter2D(streak_layer, -1, psf_kernel)

            # Assemble Final Optical Frame
            opt_composite = np.clip(base_starfield.astype(np.float32) + streak_layer, 0.0, 255.0).astype(np.uint8)
            opt_flared = self.optical_engine.apply_solar_flare(opt_composite, flare_tier=seq_spec["flare_tier"])
            opt_bloomed = self.optical_engine.apply_sensor_blooming(opt_flared)
            opt_cosmic = self.optical_engine.inject_cosmic_ray_strikes(opt_bloomed)
            opt_final = GroundObservatoryOpticalEngine.apply_cmos_degradation(opt_cosmic)

            # Assemble Thermal LWIR Frame
            thermal_mask = streak_layer[:, :, 0] if not is_neg else np.zeros((h, w), dtype=np.float32)
            radiance_14bit, thermal_8bit = self.thermal_engine.composite_thermal_frame(
                foreground_mask=thermal_mask,
                thermal_state=seq_spec["thermal_state"],
                width=w,
                height=h,
                include_earth_limb=(random.random() < 0.15)
            )

            # Assemble LiDAR Point Cloud
            if not is_neg and frame_objects_meta:
                primary_obj = frame_objects_meta[0]
                point_cloud_3d, lidar_labels = self.lidar_engine.sample_point_cloud_from_mask(
                    mask_rgba=streak_layer,
                    target_distance_m=primary_obj["distance_m"],
                    target_radius_m=primary_obj["radius_m"]
                )
            else:
                point_cloud_3d = np.zeros((0, 4), dtype=np.float32)
                lidar_labels = {"target_present": False, "num_returns": 0}

            # Assemble Radar Range-Doppler Matrix
            if not is_neg and frame_objects_meta:
                primary_obj = frame_objects_meta[0]
                rdm_power, rdm_heatmap, radar_labels = self.radar_engine.generate_range_doppler_matrix(
                    target_distance_m=primary_obj["distance_m"],
                    target_radial_velocity_ms=primary_obj["radial_velocity_ms"],
                    target_rcs_m2=objects[0]["rcs_m2"],
                    include_clutter=True
                )
            else:
                rdm_power = self.radar_engine.generate_noise_floor()
                rdm_heatmap = self.radar_engine.render_rdm_heatmap(rdm_power)
                radar_labels = {"target_present": False, "targets": []}

            # Save Files to Output Tree
            opt_img_p = self.output_root / "optical" / "data" / split / f"{frame_stem}.png"
            opt_lbl_p = self.output_root / "optical" / "labels" / split / f"{frame_stem}.txt"
            opt_obb_p = self.output_root / "optical" / "labels_obb" / split / f"{frame_stem}.txt"
            cv2.imwrite(str(opt_img_p), opt_final)
            with open(opt_lbl_p, "w") as f:
                f.write("\n".join(yolo_2d_lines))
            with open(opt_obb_p, "w") as f:
                f.write("\n".join(yolo_obb_lines))

            thm_img_p = self.output_root / "thermal" / "data" / split / f"{frame_stem}.png"
            thm_rad_p = self.output_root / "thermal" / "data" / split / f"{frame_stem}_radiance14.npy"
            thm_lbl_p = self.output_root / "thermal" / "labels" / split / f"{frame_stem}.txt"
            thm_obb_p = self.output_root / "thermal" / "labels_obb" / split / f"{frame_stem}.txt"
            cv2.imwrite(str(thm_img_p), thermal_8bit)
            np.save(str(thm_rad_p), radiance_14bit)
            with open(thm_lbl_p, "w") as f:
                f.write("\n".join(yolo_2d_lines))
            with open(thm_obb_p, "w") as f:
                f.write("\n".join(yolo_obb_lines))

            lidar_bin_p = self.output_root / "lidar" / "data" / split / f"{frame_stem}.bin"
            lidar_lbl_p = self.output_root / "lidar" / "labels" / split / f"{frame_stem}_3d.json"
            self.lidar_engine.save_point_cloud_bin(point_cloud_3d, str(lidar_bin_p))
            with open(lidar_lbl_p, "w") as f:
                json.dump(lidar_labels, f, indent=2)

            radar_npy_p = self.output_root / "radar" / "data" / split / f"{frame_stem}_rdm.npy"
            radar_png_p = self.output_root / "radar" / "data" / split / f"{frame_stem}_rdm.png"
            radar_lbl_p = self.output_root / "radar" / "labels" / split / f"{frame_stem}_rd.json"
            self.radar_engine.save_rdm_npy(rdm_power, str(radar_npy_p))
            cv2.imwrite(str(radar_png_p), rdm_heatmap)
            with open(radar_lbl_p, "w") as f:
                json.dump(radar_labels, f, indent=2)

            # Master manifest record
            manifest_entry = {
                "sequence_id": seq_id,
                "sequence_frame_index": f_idx,
                "split": split,
                "category": seq_spec["category"],
                "is_negative": is_neg,
                "num_objects": len(frame_objects_meta),
                "optical_file": str(opt_img_p.relative_to(self.output_root)).replace("\\", "/"),
                "thermal_file": str(thm_img_p.relative_to(self.output_root)).replace("\\", "/"),
                "lidar_file": str(lidar_bin_p.relative_to(self.output_root)).replace("\\", "/"),
                "radar_file": str(radar_npy_p.relative_to(self.output_root)).replace("\\", "/"),
                "physical_ground_truth": {
                    "timeline": {
                        "frame_index": f_idx,
                        "t_start_s": float(t_start),
                        "t_end_s": float(t_end),
                        "t_mid_s": float(t_mid),
                        "dt_exposure_s": float(dt_exposure),
                        "dt_readout_s": float(dt_readout)
                    },
                    "astrometry": {
                        "pointing_ra_deg": ra_center,
                        "pointing_dec_deg": dec_center,
                        "tracking_mode": tracking_mode,
                        "seeing_fwhm_px": seeing_fwhm
                    },
                    "environmental_state": {
                        "flare_tier": seq_spec["flare_tier"],
                        "thermal_state": seq_spec["thermal_state"],
                        "illumination": seq_spec["illumination"]
                    },
                    "objects": frame_objects_meta
                }
            }
            sequence_records.append((frame_stem, manifest_entry))

        return sequence_records

    def generate_full_sequential_dataset(
        self,
        target_total_frames: int = 5800,
        max_workers: int = 8
    ) -> Dict[str, Any]:
        """
        Executes parallel multi-frame trajectory sequence generation to achieve 5,800+ frames.
        """
        print(f"\n=== Project Relliq: Generating Sequential Trajectory Dataset ({target_total_frames} frames) ===")
        t_start = time.time()

        plan = self.build_master_bucket_plan(frames_per_seq=4)
        total_seqs = len(plan)
        print(f"Master Sequence Plan: {total_seqs} continuous orbit passes (~{total_seqs * 4} frames)")

        master_manifest = {}
        processed_frames = 0
        split_counts = {"train": 0, "val": 0, "test": 0}

        # Multi-process parallel generator across available CPU cores
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_to_seq = {executor.submit(self.generate_single_sequence, seq_spec): seq_spec for seq_spec in plan}
            
            for idx, future in enumerate(concurrent.futures.as_completed(future_to_seq)):
                try:
                    records = future.result()
                    for stem, meta in records:
                        master_manifest[stem] = meta
                        split_counts[meta["split"]] += 1
                        processed_frames += 1

                    if (idx + 1) % 50 == 0 or (idx + 1) == total_seqs:
                        elapsed = time.time() - t_start
                        fps = processed_frames / max(1.0, elapsed)
                        eta_remaining_s = (target_total_frames - processed_frames) / max(0.1, fps)
                        print(f"Progress: [{processed_frames}/{target_total_frames} frames | {idx+1}/{total_seqs} seqs] - Speed: {fps:.1f} fps - ETA: {eta_remaining_s/60.0:.1f} min", flush=True)

                    if processed_frames >= target_total_frames:
                        break
                except Exception as e:
                    print(f"Error processing sequence {idx}: {e}", flush=True)

        # Save Master Manifest
        manifest_path = self.output_root / "metadata" / "master_manifest.json"
        with open(manifest_path, "w") as f:
            json.dump(master_manifest, f, indent=2)

        # Export standard YOLO data.yaml & data_obb.yaml
        self._export_yolo_yaml_configs()

        total_time = time.time() - t_start
        print(f"\nSequential Dataset Generation Complete in {total_time/60.0:.2f} minutes!", flush=True)
        print(f"Total Frames Written: {len(master_manifest)} (Train: {split_counts['train']}, Val: {split_counts['val']}, Test: {split_counts['test']})", flush=True)

        return {
            "total_frames": len(master_manifest),
            "total_sequences": len(master_manifest) // 4,
            "split_counts": split_counts,
            "time_elapsed_s": total_time,
            "manifest_path": str(manifest_path)
        }

    def _export_yolo_yaml_configs(self):
        """Generates standard YOLOv8/YOLO11 data.yaml and data_obb.yaml configuration files."""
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

        with open(self.output_root / "thermal" / "data.yaml", "w") as f:
            f.write(yaml_content.replace("/optical", "/thermal"))
