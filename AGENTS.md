# Agent Operations Guide (AGENTS.md)

This file provides architectural context, commands, and conventions for autonomous AI agents navigating or extending Project Relliq.

## Repository Overview

Project Relliq is a 4-Modality Synthetic Space Situational Awareness (SSA) sensor data generation pipeline. It simulates orbital space debris and satellites under realistic physical, atmospheric, and sensor constraints to produce synchronized datasets across Visible Optical, 14-bit Thermal LWIR, 3D LiDAR point clouds, and X-Band Radar Range-Doppler matrices.

## Architecture & Dual-Track Simulation

1. **Track 1: Blender Cycles 3D Physics Engine**: Headless Blender script (`standalone-generator/generate_debris_assets.py` or `relliq/generators/blender_generator.py`) rendering procedural ISRO CAD models (PSLV PS4, Cartosat-2, GSAT) and 32-step sub-frame motion shutter integration.
2. **Track 2: High-Throughput Kinematic Generator (NumPy + OpenCV)**: Fast multi-threaded batch generator (`relliq/pipeline/sequential_generator.py` and `factor_grid.py`) synthesizing thousands of synchronized 4-modality frames without requiring Blender.

## Key Entry Points

- Package root: `relliq/`
- CLI Entry point: `relliq/cli.py` (`relliq` command)
- Sensor Engines:
  - `relliq/generators/optical_engine.py` (Moffat PSF seeing, streaks, flares, blooming, CMOS noise)
  - `relliq/generators/thermal_engine.py` (14-bit LWIR radiometry, Planck blackbody, microbolometer FPN striping)
  - `relliq/generators/lidar_engine.py` (3D point cloud synthesis, ToF range jitter, reflectivity)
  - `relliq/generators/radar_engine.py` (2D Range-Doppler matrix power, Rayleigh noise, near-field clutter)
  - `relliq/generators/astrometry_engine.py` (Gaia DR3 cone querying, Besançon galactic density model, Sidereal / Rate tracking)
  - `relliq/generators/blender_generator.py` (Headless Blender Cycles motion shutter generator)
  - `relliq/generators/isro_assets.py` (Procedural ISRO 3D CAD models & PBR materials)
- Pipeline Orchestrators:
  - `relliq/pipeline/sequential_generator.py` (5,800+ sequential frame generator across factor buckets)
  - `relliq/pipeline/factor_grid.py` (Stratified sampling matrix)
  - `relliq/pipeline/multimodal_orchestrator.py` (Blender 3D multi-modal compositor)
  - `relliq/pipeline/validator.py` (Automated 4-modality dataset QA validator)
  - `relliq/pipeline/clahe.py` (Multi-spectral CLAHE preprocessor)

## Essential Agent Commands

```bash
# 1. Inspect sensor payload specifications
relliq info

# 2. Test astrometric starfield generation
relliq astrometry --ra 280.0 --dec -22.0 --mode sidereal --output ./test_astrometry.png

# 3. Generate a small test batch across all 4 modalities
relliq generate-dataset --samples 4 --output ./test_dataset

# 4. Validate dataset schema and synchronization
relliq validate-multimodal --dataset ./test_dataset

# 5. Apply multi-spectral CLAHE enhancement
relliq clahe --input ./test_dataset/optical --output ./test_dataset/optical_clahe --modality optical
```
