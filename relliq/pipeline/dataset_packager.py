"""
Project Relliq: Dataset Packager & Team Handoff Documentation Generator
Prepares the complete 4-modality training dataset for:
- Person 2: YOLOv8 / YOLO11-OBB Vision AI Model Training
- Person 3: Multi-Frame Tracklet Association, IOD & Orbit Determination.
"""

import os
import json
import zipfile
from pathlib import Path
from typing import Dict, Any, List

from relliq.pipeline.validator import MultimodalDatasetValidator

class DatasetPackager:
    """Generates distribution packages and handoff documentation for teammate handoff."""

    def __init__(self, dataset_root: str = "./ML_ASSETS/dataset/Multimodal_Fusion_Dataset"):
        self.dataset_root = Path(dataset_root)

    def generate_team_handoff_docs(self) -> str:
        """Generates comprehensive README_DATASET.md inside the dataset root directory."""
        readme_content = f"""# Project Relliq: 4-Modality Synthetic SSA Dataset
**Dataset Root**: `{self.dataset_root.resolve().as_posix()}`  
**Standard**: CCSDS 508.0-B-1 & YOLOv8 / YOLO11-OBB Compatible  

---

## 1. Quick Start Guide for Teammates

### For Person 2 (Vision AI & Detection Training)
Train standard 2D YOLOv8 or Oriented Bounding Box (YOLO11-OBB) models with single-line commands:

```bash
# 1. Train YOLO11-OBB on Diagonal Optical Streaks (Recommended for NETRA Ground Observatories)
yolo train model=yolo11n-obb.pt data={self.dataset_root.resolve().as_posix()}/optical/data_obb.yaml epochs=100 imgsz=640 batch=16

# 2. Train Standard 2D YOLOv8 on Visible Optical Frames
yolo train model=yolo11n.pt data={self.dataset_root.resolve().as_posix()}/optical/data.yaml epochs=100 imgsz=640 batch=16

# 3. Train Standard 2D YOLOv8 on 14-Bit Thermal LWIR Frames
yolo train model=yolo11n.pt data={self.dataset_root.resolve().as_posix()}/thermal/data.yaml epochs=100 imgsz=640 batch=16
```

### For Person 3 (Multi-Frame Tracklet Association & Orbit Determination)
All ground-truth kinematics, timed burst sequences, and astrometric celestial coordinates are indexed in:
`{self.dataset_root.resolve().as_posix()}/metadata/master_manifest.json`

```python
import json, numpy as np

with open('{self.dataset_root.resolve().as_posix()}/metadata/master_manifest.json') as f:
    manifest = json.load(f)

for stem, sample in manifest.items():
    gt = sample['physical_ground_truth']
    # Astrometry & Streak Entry/Exit Vectors
    ra = gt['pointing_ra_deg']
    dec = gt['pointing_dec_deg']
    obb = gt.get('obb_annotation', {{}})
    vec_tracklet = obb.get('vector_tracklet', {{}})
    print(f"Frame: {{stem}} | RA: {{ra:.3f}}°, Dec: {{dec:.3f}}° | Centroid: {{vec_tracklet.get('u_centroid')}}, {{vec_tracklet.get('v_centroid')}}")
```

---

## 2. Target Asset Class Mapping

| Class ID | Target Identifier | Description |
| :---: | :---: | :--- |
| **0** | `pslv_ps4` | ISRO PSLV Fourth Stage defunct rocket body (cylindrical, oxidized Al/Kapton) |
| **1** | `cartosat_2` | ISRO Cartosat-2 series Earth observation satellite bus |
| **2** | `gsat` | ISRO GSAT geostationary communication satellite bus with dual solar wings |
| **3** | `procedural_debris` | Generic orbital fragmentation debris and tumbling structural components |

---

## 3. Directory Layout & File Formats

```text
Multimodal_Fusion_Dataset/
├── optical/
│   ├── data/ (train/val/test .png images with Gaia DR3 stars & Moffat seeing PSF)
│   ├── labels/ (YOLO 2D: [class_id, xc, yc, w, h])
│   ├── labels_obb/ (YOLO11-OBB: [class_id, x1, y1, x2, y2, x3, y3, x4, y4])
│   ├── data.yaml (2D YOLO configuration)
│   └── data_obb.yaml (YOLO-OBB configuration)
├── thermal/
│   ├── data/ (.png 8-bit images & _radiance14.npy 14-bit arrays 0-16383 DN)
│   ├── labels/ & labels_obb/
│   └── data.yaml
├── lidar/
│   ├── data/ (.bin float32 point clouds: [X, Y, Z, Intensity])
│   └── labels/ (_3d.json 3D Oriented Bounding Boxes)
├── radar/
│   ├── data/ (_rdm.npy floating-point power & _rdm.png heatmaps)
│   └── labels/ (_rd.json Range & Doppler Peak Bins)
└── metadata/
    └── master_manifest.json (Synchronized physical ground-truth ephemeris)
```

---

## 4. Sensor Specifications Summary

* **Optical Camera**: $640 \\times 640$ matrix, $0.57^\\circ$ FOV, sub-pixel Moffat atmospheric seeing PSF ($\text{{FWHM}} = 2.2\\text{{ px}}$), Poisson shot noise, dark current, and cosmic ray strikes.
* **Thermal LWIR (8–14 µm)**: 14-bit radiometric digital numbers, microbolometer column Fixed Pattern Noise (FPN) striping, and low-contrast diffuse self-emission.
* **Spaceborne LiDAR**: 905 nm pulsed laser, range jitter $\\sigma_z = 3\\text{{ cm}}$, binary float32 point clouds.
* **Spaceborne Radar**: 9.6 GHz X-Band FMCW, Range-Doppler Matrix with localized target peak and optional host satellite near-field clutter.
"""
        doc_path = self.dataset_root / "README_DATASET.md"
        with open(doc_path, "w", encoding="utf-8") as f:
            f.write(readme_content)

        print(f"Generated comprehensive teammate handoff documentation at: {doc_path}")
        return str(doc_path)
