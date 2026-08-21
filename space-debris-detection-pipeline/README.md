# Project Relliq: Space Debris Synthetic Pipeline & AI Detection

An end-to-end aerospace computer vision and data engineering system designed to simulate, detect, and track Low Earth Orbit (LEO) orbital space debris under realistic optical conditions.

## Architecture

The pipeline utilizes a **Hybrid 3D/2D Simulation Model**:
1. **Procedural 3D Blender Engine (`generate_debris_assets.py`)**: Generates irregular debris geometries with direct harsh solar lighting and automated 2D bounding box projections.
2. **Optical Sensor Feed Compositor (`composite_sensor_feed.py`)**: Injects deep-space starfields, long-exposure motion streaks, optical bloom, and Gaussian/Poisson sensor noise into a YOLO-partitioned dataset.
3. **Contrast Preprocessing (`clahe_processor.py`)**: Applies Contrast Limited Adaptive Histogram Equalization to the LAB L-channel to surface sub-pixel, faint debris signals.

## Quickstart

```powershell
# 1. Install dependencies
pip install -r requirements.txt

# 2. Generate 3D Debris (Blender 4.2+ or 5.1)
& "C:\Program Files\Blender Foundation\Blender 5.1\blender.exe" -b -P generate_debris_assets.py -- 50

# 3. Composite into Optical Sensor Feeds
python composite_sensor_feed.py

# 4. Apply CLAHE Enhancement
python clahe_processor.py --input ./ML_ASSETS/dataset/Hybrid_Data --output ./ML_ASSETS/dataset/Hybrid_Data_CLAHE
```
