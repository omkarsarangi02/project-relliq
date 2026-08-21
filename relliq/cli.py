"""
Project Relliq: Master Command-Line Interface (CLI)
Provides unified access to the Multi-Modal Synthetic Data Generation Pipeline:
- Stratified Factor-Grid Multi-Modal Dataset Generation (Optical, Thermal, LiDAR, Radar)
- 3D Physics Cadence Burst Rendering (Blender Cycles motion shutter & ISRO CAD assets)
- Multi-Spectral CLAHE Preprocessing
- Multi-Modal Dataset QA Validation
- Gaia DR3 Astrometry Testing
"""

import argparse
import sys
import os
import json
from pathlib import Path

from relliq.pipeline.sequential_generator import SequentialTrajectoryGenerator
from relliq.pipeline.factor_grid import StratifiedFactorGridGenerator
from relliq.pipeline.multimodal_orchestrator import MultimodalDatasetOrchestrator
from relliq.pipeline.clahe import MultiSpectralCLAHEProcessor
from relliq.pipeline.validator import MultimodalDatasetValidator
from relliq.pipeline.dataset_packager import DatasetPackager
from relliq.generators.astrometry_engine import AstrometricStarfieldEngine, GroundObservatoryOpticalEngine
from relliq.core.camera import SSTCameraModel
from relliq.core.constants import *

def main():
    parser = argparse.ArgumentParser(
        prog="relliq",
        description="Project Relliq: 4-Modality Synthetic Sensor Data Generation Pipeline for ISRO SSA (Project NETRA / SPADEX / DFSM)"
    )
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # Command: generate-sequential (Full Master Factor-Grid Matrix: 5,800+ Sequential Frames)
    seq_parser = subparsers.add_parser("generate-sequential", help="Generate 5,800+ sequential trajectory frames across all factor buckets")
    seq_parser.add_argument("--target", type=int, default=5800, help="Total target frame count (default: 5800)")
    seq_parser.add_argument("--workers", type=int, default=8, help="Number of parallel worker threads/processes")
    seq_parser.add_argument("--output", default="./ML_ASSETS/dataset/Multimodal_Fusion_Dataset", help="Output directory root")

    # Command: generate-dataset (Master Stratified Multi-Modal Generator)
    gen_parser = subparsers.add_parser("generate-dataset", help="Generate full stratified 4-modality dataset across all factor buckets")
    gen_parser.add_argument("--samples", type=int, default=50, help="Total number of synchronized sample packages to generate")
    gen_parser.add_argument("--output", default="./ML_ASSETS/dataset/Multimodal_Fusion_Dataset", help="Output directory root")

    # Command: generate-multimodal (From Blender 3D Renders)
    mm_parser = subparsers.add_parser("generate-multimodal", help="Synthesize synchronized 4-modality burst dataset from 3D Blender renders")
    mm_parser.add_argument("--temp-dir", default="./temp_debris", help="Directory containing 3D Blender renders")
    mm_parser.add_argument("--output", default="./ML_ASSETS/dataset/Multimodal_Fusion_Dataset", help="Output directory root")

    # Command: clahe
    clahe_parser = subparsers.add_parser("clahe", help="Apply multi-spectral CLAHE preprocessing")
    clahe_parser.add_argument("--input", required=True, help="Input YOLO dataset directory")
    clahe_parser.add_argument("--output", required=True, help="Output CLAHE enhanced dataset directory")
    clahe_parser.add_argument("--modality", default="optical", choices=["optical", "thermal"], help="Sensor modality")
    clahe_parser.add_argument("--clip", type=float, default=2.0, help="CLAHE clip limit")

    # Command: validate-multimodal
    val_parser = subparsers.add_parser("validate-multimodal", help="Validate 4-modality dataset integrity and label compliance")
    val_parser.add_argument("--dataset", default="./ML_ASSETS/dataset/Multimodal_Fusion_Dataset", help="Path to multimodal dataset root")

    # Command: package-dataset
    pkg_parser = subparsers.add_parser("package-dataset", help="Generate teammate handoff documentation (README_DATASET.md) and validate")
    pkg_parser.add_argument("--dataset", default="./ML_ASSETS/dataset/Multimodal_Fusion_Dataset", help="Path to dataset root")

    # Command: astrometry (Gaia DR3 & Moffat Seeing)
    ast_parser = subparsers.add_parser("astrometry", help="Test Gaia DR3 starfield rendering & atmospheric seeing")
    ast_parser.add_argument("--ra", type=float, default=280.0, help="Pointing Right Ascension (deg)")
    ast_parser.add_argument("--dec", type=float, default=-22.0, help="Pointing Declination (deg)")
    ast_parser.add_argument("--mode", default="sidereal", choices=["sidereal", "rate_tracking"], help="Tracking mode")
    ast_parser.add_argument("--seeing", type=float, default=2.2, help="Atmospheric seeing FWHM (pixels)")
    ast_parser.add_argument("--output", default="./ML_ASSETS/astrometry_sample.png", help="Output image file")

    # Command: info
    info_parser = subparsers.add_parser("info", help="Print 4-modality sensor payload specifications")

    args = parser.parse_args()

    if args.command == "generate-sequential":
        generator = SequentialTrajectoryGenerator(output_root=args.output)
        stats = generator.generate_full_sequential_dataset(target_total_frames=args.target, max_workers=args.workers)
        print(f"\nSequential Trajectory Dataset Generation Complete: {stats}")

    elif args.command == "generate-dataset":
        generator = StratifiedFactorGridGenerator(output_root=args.output)
        stats = generator.generate_full_factor_grid_dataset(total_samples=args.samples)
        print(f"\nStratified Dataset Generation Complete: {stats}")

    elif args.command == "generate-multimodal":
        orchestrator = MultimodalDatasetOrchestrator(temp_debris_dir=args.temp_dir, output_root_dir=args.output)
        stats = orchestrator.generate_multimodal_dataset()
        print(f"\nMultimodal generation completed successfully: {stats}")

    elif args.command == "clahe":
        processor = MultiSpectralCLAHEProcessor(clip_limit=args.clip)
        processor.process_dataset(args.input, args.output, modality=args.modality)

    elif args.command == "validate-multimodal":
        validator = MultimodalDatasetValidator(args.dataset)
        report = validator.validate_full_dataset()
        print("\n--- Project Relliq 4-Modality Dataset Validation Report ---")
        print("Optical Data:", report["optical"])
        print("Thermal Data:", report["thermal"])
        print("LiDAR Data:  ", report["lidar"])
        print("Radar Data:  ", report["radar"])
        print("Master Manifest Exists:", report["master_manifest_exists"])
        if report.get("total_manifest_samples"):
            print(f"Total Synchronized Scenes: {report['total_manifest_samples']}")
        if report["overall_valid"]:
            print("Status: PASSED (All 4 modalities verified and synchronized)")
        else:
            print("Status: WARNING / FAILED")

    elif args.command == "package-dataset":
        packager = DatasetPackager(dataset_root=args.dataset)
        doc = packager.generate_team_handoff_docs()
        validator = MultimodalDatasetValidator(args.dataset)
        report = validator.validate_full_dataset()
        print(f"\nDataset Package Validated & Ready for Handoff: {report['overall_valid']}")

    elif args.command == "astrometry":
        print(f"Querying Gaia DR3 starfield around RA={args.ra}°, Dec={args.dec}°...")
        stars = AstrometricStarfieldEngine.query_gaia_dr3_cone(ra_deg=args.ra, dec_deg=args.dec, radius_deg=0.40)
        print(f"Retrieved {len(stars)} astrometric catalog stars.")
        img = GroundObservatoryOpticalEngine.render_astrometric_starfield(
            stars=stars,
            center_ra_deg=args.ra,
            center_dec_deg=args.dec,
            tracking_mode=args.mode,
            seeing_fwhm_px=args.seeing
        )
        img_noisy = GroundObservatoryOpticalEngine.apply_cmos_degradation(img)
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        import cv2
        cv2.imwrite(args.output, img_noisy)
        print(f"Saved authentic astrometric frame ({args.mode} mode, Moffat seeing {args.seeing}px) to: {args.output}")

    elif args.command == "info":
        cam = SSTCameraModel()
        print("\n=== Project Relliq: 4-Modality Sensor Payload Specifications ===")
        print(f"1. Optical Camera:   f={cam.focal_length_m * 1000:.1f} mm, p={cam.pixel_pitch_m*1e6:.1f} µm, FOV={cam.fov_degrees:.3f}°")
        print(f"2. Thermal LWIR:     8-14 µm FPA, {TIR_BIT_DEPTH}-bit Radiance, Background={SPACE_BACKGROUND_TEMP_K} K")
        print(f"3. Spaceborne LiDAR: lambda={LIDAR_WAVELENGTH_NM} nm, Max Range={LIDAR_MAX_RANGE_M/1000:.1f} km, Jitter={LIDAR_RANGE_JITTER_M*100:.1f} cm")
        print(f"4. X-Band Radar:     fc={RADAR_CARRIER_FREQ_HZ/1e9:.1f} GHz, Bandwidth={RADAR_BANDWIDTH_HZ/1e6:.1f} MHz (Res={RADAR_RANGE_RES_M:.1f} m, PRF={RADAR_PRF_HZ:.0f} Hz)")

    else:
        parser.print_help()

if __name__ == "__main__":
    main()
