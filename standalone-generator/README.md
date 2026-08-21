# Project Relliq: Standalone Synthetic Data Generator

A standalone script workflow designed to generate synthetic Low Earth Orbit (LEO) optical sensor feeds and 3D spacecraft assets.

## Architecture

This workflow uses a **Hybrid 3D/2D Simulation Model**:
1. **Procedural 3D Blender Engine (`generate_debris_assets.py`)**: Generates 3D spacecraft CAD models and fragments with harsh directional solar illumination, sub-frame motion blur, and automated 2D bounding box projections.
2. **Optical Sensor Feed Compositor (`composite_sensor_feed.py`)**: Blends 3D renders with starfield backgrounds, motion streaks, optical bloom, and sensor noise into standard YOLO-partitioned dataset folders.
3. **Contrast Preprocessing (`clahe_processor.py`)**: Applies Contrast Limited Adaptive Histogram Equalization to the LAB L-channel to surface low-contrast, sub-pixel targets.

## Quickstart

```powershell
# 1. Install dependencies
pip install -r requirements.txt

# 2. Generate 3D Assets (Blender 4.2+ or 5.1)
& "C:\Program Files\Blender Foundation\Blender 5.1\blender.exe" -b -P generate_debris_assets.py -- 50

# 3. Composite into Optical Sensor Feeds
python composite_sensor_feed.py

# 4. Apply CLAHE Enhancement
python clahe_processor.py --input ./ML_ASSETS/dataset/Hybrid_Data --output ./ML_ASSETS/dataset/Hybrid_Data_CLAHE
```
