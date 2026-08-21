"""
Project Relliq: 2D Deep Space Optical & Thermal Sensor Compositor
Blends 3D Blender foregrounds with 4-Tier Solar Flares, Perlin Starfields, and Thermal LWIR Emission.
Outputs standard YOLOv8/YOLO12 train/val/test dataset partitions.
"""

import os
import sys
import random
from pathlib import Path

# Add project root to sys.path
root_dir = Path(__file__).resolve().parent.parent
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

from relliq.generators.compositor import DualModalityCompositor

def main():
    print("Initializing Project Relliq Dual-Modality (Optical + Thermal) Compositor...")
    compositor = DualModalityCompositor(
        temp_debris_dir="./temp_debris",
        output_base_dir="./ML_ASSETS/dataset/Hybrid_Fusion_Data"
    )
    stats = compositor.run_factor_grid_compositing()
    print("Dataset generation summary:", stats)

if __name__ == "__main__":
    main()
