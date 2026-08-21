"""
Project Relliq: Multi-Spectral CLAHE Dataset Preprocessor
Applies Contrast Limited Adaptive Histogram Equalization to Optical (LAB L-channel) and Thermal (Radiometric) channels.
Preserves YOLO dataset directory structure and synchronizes bounding box annotations.
"""

import cv2
import os
import shutil
from pathlib import Path
import argparse
from typing import Optional, Tuple

class MultiSpectralCLAHEProcessor:
    """Enhances faint space debris signatures in optical and thermal sensor channels."""

    def __init__(self, clip_limit: float = 2.0, tile_grid_size: Tuple[int, int] = (8, 8)):
        self.clip_limit = clip_limit
        self.tile_grid_size = tile_grid_size
        self.clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)

    def enhance_optical_bgr(self, image: cv2.Mat) -> cv2.Mat:
        """Applies CLAHE specifically to the luminance (L) channel in LAB color space."""
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        cl = self.clahe.apply(l)
        limg = cv2.merge((cl, a, b))
        return cv2.cvtColor(limg, cv2.COLOR_LAB2BGR)

    def enhance_thermal(self, image: cv2.Mat) -> cv2.Mat:
        """Applies adaptive histogram normalization to thermal infrared images."""
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        enhanced = self.clahe.apply(gray)
        return cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)

    def process_dataset(self, input_folder: str, output_folder: str, modality: str = "optical"):
        """Traverses YOLO dataset and applies CLAHE to images while copying labels."""
        input_path = Path(input_folder)
        output_path = Path(output_folder)
        splits = ['train', 'val', 'test']
        image_extensions = {'.png', '.jpg', '.jpeg', '.tiff', '.bmp'}

        total_processed = 0
        total_labels = 0

        for split in splits:
            img_in = input_path / 'images' / split
            img_out = output_path / 'images' / split
            lbl_in = input_path / 'labels' / split
            lbl_out = output_path / 'labels' / split

            if not img_in.exists():
                continue

            img_out.mkdir(parents=True, exist_ok=True)
            lbl_out.mkdir(parents=True, exist_ok=True)

            for img_file in img_in.iterdir():
                if img_file.suffix.lower() in image_extensions:
                    img = cv2.imread(str(img_file))
                    if img is None:
                        continue

                    if modality == "thermal":
                        enhanced = self.enhance_thermal(img)
                    else:
                        enhanced = self.enhance_optical_bgr(img)

                    cv2.imwrite(str(img_out / img_file.name), enhanced)
                    total_processed += 1

                    # Mirror matching label
                    lbl_file = lbl_in / f"{img_file.stem}.txt"
                    if lbl_file.exists():
                        shutil.copy2(str(lbl_file), str(lbl_out / lbl_file.name))
                        total_labels += 1

        # Copy config.yaml
        cfg_src = input_path / 'config.yaml'
        if cfg_src.exists():
            shutil.copy2(str(cfg_src), str(output_path / 'config.yaml'))

        print(f"CLAHE [{modality}] Finished: {total_processed} enhanced images, {total_labels} labels mirrored -> {output_path}")

def main():
    parser = argparse.ArgumentParser(description="Multi-Spectral CLAHE Preprocessor for YOLO Space Debris Datasets")
    parser.add_argument('--input', type=str, default="./ML_ASSETS/dataset/Hybrid_Fusion_Data/optical", help="Input dataset path")
    parser.add_argument('--output', type=str, default="./ML_ASSETS/dataset/Hybrid_Fusion_Data_CLAHE/optical", help="Output dataset path")
    parser.add_argument('--modality', type=str, default="optical", choices=["optical", "thermal"], help="Modality channel")
    parser.add_argument('--clip', type=float, default=2.0, help="CLAHE clip limit")
    parser.add_argument('--grid', type=int, default=8, help="Grid size NxN")
    
    args = parser.parse_args()
    processor = MultiSpectralCLAHEProcessor(clip_limit=args.clip, tile_grid_size=(args.grid, args.grid))
    processor.process_dataset(args.input, args.output, modality=args.modality)

if __name__ == '__main__':
    main()
