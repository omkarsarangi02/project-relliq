<div align="center">

# Project Relliq
### 4-Modality Synthetic SSA Sensor Data Generation Engine

[![Python Version](https://img.shields.io/badge/Python-3.10%20%7C%203.11%20%7C%203.12-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Standard: CCSDS 508.0-B-1](https://img.shields.io/badge/Standard-CCSDS%20508.0--B--1-green.svg)](https://public.ccsds.org/)
[![YOLO11-OBB Compatible](https://img.shields.io/badge/YOLO-v8%20%2F%2011--OBB%20Ready-purple.svg)](https://github.com/ultralytics/ultralytics)

**A physically calibrated multi-sensor data generation engine that solves the training data deficit for orbital Space Situational Awareness (SSA), satellite tracking, and autonomous rendezvous missions.**

[Overview](#overview) • [Sample Outputs](#sample-outputs) • [Sensor Specifications](#sensor-specifications) • [Physics & Industry Standards](#physics--industry-standards) • [Quick Start](#quick-start) • [CLI Reference](#cli-reference) • [Data Formats](#data-formats) • [Downstream Training](#downstream-model-training) • [License](#license)

</div>

---

## Overview

Real orbital sensor data for space debris and inactive satellites is extremely scarce. Most operational observational data is classified, unreleased, or degraded by harsh lighting conditions, sensor saturation, and atmospheric seeing.

This repository provides the complete, reproducible **Project Relliq Synthetic Data Generation Engine**. It models space environment physics, astrometric catalog backgrounds, and multi-sensor instrumental artifacts across a **Dual-Track Simulation Architecture**:

1. **Track 1: Blender Cycles 3D Physics Engine**: Headless Blender Cycles ray-tracer executing 32-step sub-frame motion shutter integration over procedural ISRO CAD models (PSLV PS4, Cartosat-2, GSAT) and Cook-Torrance PBR materials (Gold/Silver Kapton MLI, solar silicon normal maps).
2. **Track 2: High-Throughput Kinematics Engine (NumPy + OpenCV)**: Fast multi-threaded batch generator synthesizing thousands of multi-modal frames with sub-millisecond per-frame latency for large-scale training.

### Why Blender is Decoupled
Full 3D Cycles ray-tracing with sub-frame motion blur requires 1 to 3 seconds per frame. Decoupling the architecture allows researchers to choose:
- Run **Track 1 (Blender)** when maximum photorealism, specular glints, and geometric self-shadowing are needed.
- Run **Track 2 (NumPy + OpenCV)** to generate 5,800+ synchronized frames in minutes on CPU/GPU without needing Blender installed.

The engine generates time-synchronized datasets across four modalities:
1. **Visible Optical Sensors**: Astrometric starfields with $J_2$-perturbed orbital motion streaks, Moffat atmospheric seeing point spread functions, blooming, and CMOS noise.
2. **Thermal Infrared (8 to 14 µm LWIR)**: 14-bit radiometric digital numbers with Planck blackbody self-emission, orbital eclipse thermal transitions, and microbolometer column fixed pattern noise.
3. **Spaceborne 3D LiDAR**: Pulsed Time-of-Flight (ToF) binary point clouds with range timing jitter, surface material reflectivity, and 3D bounding boxes.
4. **Spaceborne X-Band Radar**: 2D Range-Doppler power matrices with Doppler velocity shifts, Rayleigh noise floors, and near-field spacecraft clutter.

The generated datasets contain synchronized physical ground truth (ephemeris vectors, 6-DoF poses, sub-pixel streak tracklets, and 3D bounding boxes) to train downstream object detection, oriented bounding box, point cloud, and radar tracking models.

---

## Sample Outputs

The engine generates time-synchronized frames across all four modalities for every orbital pass:

<div align="center">
  <img src="docs/assets/sample_multimodal_grid.png" alt="4-Modality Synchronized Output Grid" width="900" />
</div>

<br/>

| Modality | Generated Output Format | Primary Downstream Use Case |
| :--- | :--- | :--- |
| **1. Visible Optical** | 8-bit PNG + YOLO 2D / YOLO11-OBB labels | Streak detection, orientation estimation, centroid tracklets |
| **2. Thermal LWIR** | 14-bit `.npy` (0 to 16383 DN) + 8-bit PNG preview | Eclipse detection, low-SNR thermal tracking |
| **3. Spaceborne LiDAR** | Binary float32 `.bin` point clouds + 3D JSON | 3D object detection, surface pose estimation, range finding |
| **4. X-Band Radar** | 2D float32 `.npy` power matrix + PNG heatmap | Range-Doppler detection, velocity tracking, RCS estimation |

---

## Architecture Pipeline

```mermaid
flowchart TD
    subgraph INPUTS [Dual-Track Generation Inputs]
        T1[Track 1: Blender Cycles 3D Engine\nISRO CADs + PBR Kapton MLI + 32-step Motion Blur]
        T2[Track 2: High-Throughput Kinematics Engine\nJ2 Propagator + Euler Tumbling Dynamics]
    end

    T1 --> ORCH[Multimodal Orchestrator]
    T2 --> SENSORS

    subgraph SENSORS [4-Modality Sensor Generation Pipeline]
        ORCH --> C[Visible Optical Engine\nGaia DR3 Starfield + Moffat Seeing PSF + CMOS Noise]
        ORCH --> D[Thermal LWIR Engine\nPlanck Blackbody 14-Bit Radiance + FPN Striping]
        ORCH --> E[Spaceborne LiDAR Engine\n1064nm ToF Point Clouds + Range Jitter + Reflectivity]
        ORCH --> F[Spaceborne Radar Engine\n10 GHz X-Band Range-Doppler Matrix + Clutter]
    end

    C --> G[Dataset Packager & Synchronized Manifest]
    D --> G
    E --> G
    F --> G

    G --> H[Output Dataset\nOptical / Thermal / LiDAR / Radar / Metadata]
    H --> I[Downstream Training\nYOLOv8, YOLO11-OBB, PointNet, Radar ML, IOD]
```

---

## Physics & Industry Standards

Project Relliq implements established aerospace and astronomical standards:

### 1. Astrodynamics & Orbital Propagation
* **$J_2$ Geopotential Perturbations**: Simulates Earth oblateness ($J_2 = 1.08263 \times 10^{-3}$) causing nodal regression and perigee precession in Low Earth Orbit (LEO, 1,500 to 2,000 km altitude).
* **Euler Rigid-Body Dynamics**: Models tumbling debris motion through Euler equations:
  $$\mathbf{I}\dot{\boldsymbol{\omega}} + \boldsymbol{\omega}\times(\mathbf{I}\boldsymbol{\omega}) = \mathbf{0}$$
* **Cadence Bursts**: Simulates discrete observational exposures (2.0s integration + 0.5s sensor readout) across sequential orbital passes.
* **Continuous Sub-frame Motion Shutter**: Computes 32 sub-frame temporal samples to integrate continuous optical motion streaks.

### 2. Astrometry & Atmospheric Seeing
* **Gaia DR3 Catalog Queries**: Recreates real celestial starfields down to $G \le 21\text{ magnitude}$ using topocentric Right Ascension and Declination coordinates.
* **Moffat Point Spread Function (PSF)**: Models atmospheric seeing for ground observatories (such as Mount Abu, Ponmudi, and Hanle):
  $$\text{PSF}(r) = \frac{\beta - 1}{\pi \alpha^2}\left[ 1 + \left(\frac{r}{\alpha}\right)^2 \right]^{-\beta}$$
  with $\beta = 4.765$ and calibrated Full Width at Half Maximum (FWHM).
* **Tracking Modes**: Generates both **Sidereal Tracking** (stationary stars, streaked debris) and **Rate Tracking** (stationary debris, streaked star background).

### 3. Thermal Radiometry & Material Physics
* **14-Bit Radiometric Radiance**: Integrates Planck blackbody law across the 8 to 14 µm long-wave infrared spectrum, mapped to $0 - 16383\text{ DN}$ with microbolometer column Fixed Pattern Noise (FPN).
* **Thermal States**: Simulates direct solar heating ($350 - 400\text{ K}$), penumbra cooling ($250 - 320\text{ K}$), deep eclipse umbra ($150 - 200\text{ K}$), and Earth limb radiation ($290\text{ K}$).
* **PBR Microfacets**: Uses Cook-Torrance microfacet normals for Gold/Silver Kapton Multi-Layer Insulation (MLI), photovoltaic silicon grids, and space alloys.

### 4. Spaceborne LiDAR & Radar Specs
* **Pulsed ToF LiDAR**: 1064 nm wavelength, 15 km maximum range, 3 cm range timing jitter ($\sigma_z = 0.03\text{ m}$), material surface reflectivity tables, and false dark-count returns.
* **X-Band FMCW Radar**: 10 GHz carrier frequency, 150 MHz bandwidth (1.0 m range resolution), 5 kHz PRF ($\pm 37.5\text{ m/s}$ velocity range, 0.58 m/s resolution), Rayleigh background noise, and near-field spacecraft clutter.

### 5. Ephemeris & Conjunction Standards
* Produces ground-truth state vectors compatible with **CCSDS 508.0-B-1 Conjunction Data Messages (CDMs)**.

---

## Sensor Specifications

| Sensor Parameter | Visible Optical | Thermal LWIR | Spaceborne LiDAR | Spaceborne Radar |
| :--- | :--- | :--- | :--- | :--- |
| **Operating Band** | 400 to 700 nm (Visible) | 8 to 14 µm (LWIR) | 1064 nm (Nd:YAG) | 10.0 GHz (X-Band) |
| **Output Resolution** | $640 \times 640\text{ px}$ (or $2048 \times 2048$) | $640 \times 640\text{ px}$ | $N \times 4\text{ returns}$ | $256 \times 128\text{ bins}$ |
| **Quantization** | 8-bit RGB / Grayscale | 14-bit DN ($0-16383$) | 32-bit float point cloud | 32-bit float power matrix |
| **Field of View / Range**| $0.57^\circ$ Narrow FOV | $0.57^\circ$ Narrow FOV | Up to 15.0 km range | 1.0 m range resolution |
| **Noise Artifacts** | Poisson shot, CMOS, Cosmic rays | Column FPN striping | ToF jitter ($\sigma=3\text{cm}$), dark counts | Rayleigh noise, host clutter |

---

## Target Asset Library

The generator includes physically scaled geometry models, surface materials, and radar cross-sections:

| Target Identifier | Class ID | Dimensions | Surface Materials | Typical Radar Cross-Section |
| :--- | :---: | :--- | :--- | :--- |
| `pslv_ps4` | **0** | $2.8\text{m} \times 7.3\text{m}$ Cylinder | Oxidized Aluminum, Gold Kapton MLI | $4.5 - 12.0\text{ m}^2$ |
| `cartosat_2` | **1** | $1.6\text{m} \times 2.4\text{m} \times 1.8\text{m}$ Bus | Photovoltaic Silicon, Silver MLI | $2.0 - 5.5\text{ m}^2$ |
| `gsat` | **2** | $2.0\text{m} \times 2.2\text{m} \times 2.8\text{m}$ Bus | Dual Solar Arrays, Carbon Composite | $3.5 - 8.0\text{ m}^2$ |
| `procedural_debris` | **3** | $0.1\text{m} - 1.5\text{m}$ Fragments | Aluminum Alloy, MLI Fragments | $0.05 - 1.8\text{ m}^2$ |

---

## Quick Start

### Prerequisites
- **Python**: 3.10, 3.11, or 3.12
- **Core Dependencies**: `opencv-python>=4.8.0`, `numpy>=1.24.0`, `scipy>=1.10.0`, `matplotlib>=3.7.0`, `pyyaml>=6.0`, `ultralytics>=8.0.0`
- **Blender (Optional)**: Blender 4.2+ or 5.1 (Only required if you want to execute Track 1 for headless 3D Cycles CAD rendering; Track 2 runs completely standalone in pure Python).

### Installation

```bash
# 1. Clone the repository
git clone https://github.com/omkarsarangi02/project-relliq.git
cd project-relliq

# 2. Create and activate a virtual environment
python -m venv venv
# On Windows:
.\venv\Scripts\activate
# On Linux/macOS:
source venv/bin/activate

# 3. Install in editable mode
pip install -e .
```

### Verification
Test the CLI installation and print the active sensor specifications:
```bash
relliq info
```

---

## CLI Reference

The unified `relliq` command line interface controls all data synthesis, astrometry queries, and dataset QA validation.

### 1. High-Throughput Stratified Dataset Generation (Track 2: Pure NumPy + OpenCV)
Synthesizes a synchronized 4-modality dataset sampled evenly across all factor buckets (flares, thermal states, sizes, illuminations, and zero-object negative frames):

```bash
relliq generate-dataset --samples 100 --output ./ML_ASSETS/dataset/Multimodal_Fusion_Dataset
```

### 2. High-Throughput Sequential Trajectory Dataset (Track 2)
Generates 5,800 or more sequential frames across multi-temporal passes with 100% physical trajectory continuity ($t_0, t_1, t_2, t_3, \dots$):

```bash
relliq generate-sequential --target 5800 --workers 8 --output ./ML_ASSETS/dataset/Multimodal_Fusion_Dataset
```

### 3. Multi-Modal Compositing from 3D Blender Renders (Track 1: Blender 3D Track)
If you rendered high-fidelity 3D CAD frames in Blender (e.g. into `./temp_debris`), synthesize them into the synchronized 4-modality dataset:

```bash
# Optional: Render 3D passes in headless Blender first:
# blender -b -P standalone-generator/generate_debris_assets.py -- 50

# Composite 3D renders into synchronized 4-modality dataset:
relliq generate-multimodal --temp-dir ./temp_debris --output ./ML_ASSETS/dataset/Multimodal_Fusion_Dataset
```

### 4. Validate Dataset Integrity and Labels
Runs automated QA validation across all four modalities, checking file integrity, label bounds, and master manifest synchronization:

```bash
relliq validate-multimodal --dataset ./ML_ASSETS/dataset/Multimodal_Fusion_Dataset
```

### 5. Test Gaia DR3 Astrometric Starfields
Queries the live or synthetic Gaia DR3 starfield and renders an authentic observation frame with Moffat seeing PSF:

```bash
# Sidereal tracking mode (stationary star field, streaked debris)
relliq astrometry --ra 280.0 --dec -22.0 --mode sidereal --output ./ML_ASSETS/gaia_sidereal.png

# Rate tracking mode (stationary debris centroid, streaked star trails)
relliq astrometry --ra 280.0 --dec -22.0 --mode rate_tracking --output ./ML_ASSETS/gaia_rate_tracking.png
```

### 6. Multi-Spectral CLAHE Enhancement
Applies Contrast Limited Adaptive Histogram Equalization to surface sub-pixel, low-contrast debris signals:

```bash
relliq clahe --input ./ML_ASSETS/dataset/Multimodal_Fusion_Dataset/optical --output ./ML_ASSETS/dataset/Multimodal_Fusion_Dataset/optical_clahe --modality optical --clip 2.0
```

---

## Data Formats & Directory Layout

The generated dataset follows standard machine learning partition standards:

```text
Multimodal_Fusion_Dataset/
├── optical/
│   ├── data/ (train/val/test .png images with Gaia DR3 stars & Moffat PSF)
│   ├── labels/ (YOLO 2D: [class_id, xc, yc, w, h])
│   ├── labels_obb/ (YOLO11-OBB: [class_id, x1, y1, x2, y2, x3, y3, x4, y4])
│   ├── data.yaml (YOLOv8 configuration)
│   └── data_obb.yaml (YOLO11-OBB configuration)
├── thermal/
│   ├── data/ (.png 8-bit previews & _radiance14.npy 14-bit digital numbers)
│   ├── labels/ & labels_obb/
│   └── data.yaml
├── lidar/
│   ├── data/ (.bin float32 point clouds: [X, Y, Z, Intensity])
│   └── labels/ (_3d.json 3D Oriented Bounding Boxes)
├── radar/
│   ├── data/ (_rdm.npy floating-point power & _rdm.png heatmaps)
│   └── labels/ (_rd.json Range-Doppler Peak Bins)
└── metadata/
    └── master_manifest.json (Synchronized physical ground truth & ephemeris)
```

### Ground Truth Annotations

#### 1. Oriented Bounding Boxes (YOLO11-OBB)
Oriented bounding boxes tightly enclose diagonal optical streaks, eliminating the background star noise captured by standard axis-aligned boxes:
```text
<class_id> <x1> <y1> <x2> <y2> <x3> <y3> <x4> <y4>
```

#### 2. Synchronized Master Manifest (`master_manifest.json`)
Every frame contains exact physical ground truth:
```json
{
  "sequence_id": "seq_flare_med_0012",
  "sequence_frame_index": 0,
  "split": "train",
  "category": "flare_level",
  "optical_file": "optical/data/train/seq_flare_med_0012_frame_0000.png",
  "thermal_file": "thermal/data/train/seq_flare_med_0012_frame_0000.png",
  "lidar_file": "lidar/data/train/seq_flare_med_0012_frame_0000.bin",
  "radar_file": "radar/data/train/seq_flare_med_0012_frame_0000_rdm.npy",
  "physical_ground_truth": {
    "timeline": { "t_start_s": 0.0, "t_end_s": 2.0, "dt_exposure_s": 2.0 },
    "astrometry": { "pointing_ra_deg": 280.0, "pointing_dec_deg": -22.0, "tracking_mode": "sidereal" },
    "objects": [
      {
        "track_id": 1,
        "target_type": "pslv_ps4",
        "distance_m": 2850.0,
        "radial_velocity_ms": -14.2,
        "obb_annotation": { "polygon_corners": [[0.22, 0.28], [0.76, 0.67], [0.77, 0.68], [0.23, 0.29]] }
      }
    ]
  }
}
```

---

## Downstream Model Training

The generated datasets are ready for immediate use across various computer vision, point cloud, and sensor fusion training workflows:

### 1. Train YOLO11-OBB on Diagonal Optical Streaks
```bash
yolo train model=yolo11n-obb.pt data=./ML_ASSETS/dataset/Multimodal_Fusion_Dataset/optical/data_obb.yaml epochs=100 imgsz=640 batch=16
```

### 2. Train Standard YOLOv8 on Visible Optical or Thermal LWIR
```bash
# Visible Optical
yolo train model=yolo11n.pt data=./ML_ASSETS/dataset/Multimodal_Fusion_Dataset/optical/data.yaml epochs=100 imgsz=640 batch=16

# Thermal LWIR
yolo train model=yolo11n.pt data=./ML_ASSETS/dataset/Multimodal_Fusion_Dataset/thermal/data.yaml epochs=100 imgsz=640 batch=16
```

### 3. Load LiDAR Point Clouds in Python
```python
import numpy as np

# Load binary point cloud [X, Y, Z, Intensity]
point_cloud = np.fromfile("./ML_ASSETS/dataset/Multimodal_Fusion_Dataset/lidar/data/train/frame_0000.bin", dtype=np.float32).reshape(-1, 4)
xyz = point_cloud[:, :3]
intensity = point_cloud[:, 3]
print(f"Loaded {len(point_cloud)} LiDAR returns. Range: {np.linalg.norm(xyz, axis=1).mean():.1f}m")
```

### 4. Load Radar Range-Doppler Matrices in Python
```python
import numpy as np

# Load 2D Range-Doppler power matrix
rdm_power = np.load("./ML_ASSETS/dataset/Multimodal_Fusion_Dataset/radar/data/train/frame_0000_rdm.npy")
print(f"Loaded Range-Doppler Matrix with shape: {rdm_power.shape}")
```

---

## Repository Structure

```text
project-relliq/
├── relliq/                                # Main Python Package
│   ├── core/
│   │   ├── constants.py                   # Physical parameters & sensor constants
│   │   ├── camera.py                      # SST camera optics math & pixel projections
│   │   ├── orbit.py                       # LEO orbital mechanics & trajectory sampling
│   │   ├── kinematics.py                  # J2 orbital propagator & Euler tumbling
│   │   └── annotations.py                 # YOLO 2D, YOLO11-OBB, and vector tracklet exporter
│   ├── generators/
│   │   ├── astrometry_engine.py           # Gaia DR3 starfield & Moffat seeing PSF engine
│   │   ├── optical_engine.py              # Optical flares, blooming, and CMOS noise
│   │   ├── thermal_engine.py              # 14-bit Thermal LWIR & microbolometer FPN striping
│   │   ├── lidar_engine.py                # 3D LiDAR point cloud & ToF range jitter
│   │   ├── radar_engine.py                # 2D X-Band Range-Doppler matrix & clutter
│   │   ├── isro_assets.py                 # Target CAD library (PSLV PS4, Cartosat-2, GSAT)
│   │   └── blender_generator.py           # Headless Blender Cycles motion shutter script
│   ├── pipeline/
│   │   ├── sequential_generator.py        # 5,800+ sequential frame generator
│   │   ├── factor_grid.py                 # Stratified factor grid sampling matrix
│   │   ├── multimodal_orchestrator.py     # Master 4-sensor multi-modal compositor
│   │   ├── clahe.py                       # Multi-spectral CLAHE preprocessor
│   │   ├── validator.py                   # Automated 4-modality dataset QA validator
│   │   └── dataset_packager.py            # Packaging & handoff doc generator
│   └── cli.py                             # Unified CLI interface (relliq)
├── standalone-generator/                  # Standalone 3D-to-2D script workflow
│   ├── generate_debris_assets.py          # Blender headless 3D CAD asset generator
│   ├── composite_sensor_feed.py           # 2D sensor compositor script
│   └── clahe_processor.py                 # Multi-spectral CLAHE preprocessor
├── docs/
│   └── assets/                            # Documentation figures and preview images
├── ML_ASSETS/
│   ├── textures/                          # PBR normal maps (Kapton MLI, solar silicon)
│   └── reference_fits/                    # NASA Hubble & UIT astronomical reference FITS
├── pyproject.toml                         # Standard packaging configuration
├── requirements.txt                       # Project dependencies
├── LICENSE                                # MIT License
├── CONTRIBUTING.md                        # Contribution guidelines
├── CODE_OF_CONDUCT.md                     # Community standards
├── AGENTS.md                              # AI Agent execution guidelines
└── README.md                              # Project master documentation
```

---

## License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.

## Citation

If you use Project Relliq in your research or dataset generation workflows, please cite:

```bibtex
@software{project_relliq_2026,
  title = {{Project Relliq: 4-Modality Synthetic SSA Sensor Data Generation Engine}},
  author = {{Project Relliq Contributors}},
  year = {2026},
  url = {https://github.com/omkarsarangi02/project-relliq}
}
```
