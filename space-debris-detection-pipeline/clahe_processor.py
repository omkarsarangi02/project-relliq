"""
Project Relliq: CLAHE Contrast Enhancement Preprocessor
Applies Multi-Spectral CLAHE to Optical (LAB L-channel) and Thermal (Radiometric) channels.
Preserves YOLO dataset directory structure and synchronizes bounding box annotations.
"""

import sys
from pathlib import Path

root_dir = Path(__file__).resolve().parent.parent
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

from relliq.pipeline.clahe import MultiSpectralCLAHEProcessor, main

if __name__ == '__main__':
    main()
