"""Segment one UAV image and print its kelp coverage.

    python examples/segment_image.py examples/data/Seymour_202506_DSC02484.JPG
    python examples/segment_image.py examples/data/Seymour_202506_DSC02484.JPG --model sam3 --prompt "giant kelp"
"""
import argparse
import os
from typing import Tuple

import cv2
import numpy as np
import torch

from kelp_coverage.core.color import convert_opencv_lab, load_image, rgb_to_lab_gpu
from kelp_coverage.core.mask import apply_sunglint_mask, calculate_coverage, reconstruct_mask_gpu
from kelp_coverage.models.loader import load_model
from kelp_coverage.pipeline import configure_model, process_image
from kelp_coverage.viz.overlay import save_overlay


def median_water_color(path: str) -> Tuple[int, int, int]:
    bgr = cv2.imread(path)
    if bgr is None:
        raise SystemExit(f"Could not read image: {path}")
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).reshape(-1, 3)
    l_val, a_val, b_val = (int(v) for v in np.median(lab, axis=0))
    return l_val, a_val, b_val


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("image")
    parser.add_argument("--model", choices=["mobile_sam", "sam3"], default="mobile_sam")
    parser.add_argument("--prompt", default="giant kelp", help="SAM3 text prompt")
    parser.add_argument("--threshold", type=float, default=0.2, help="SAM3 detection confidence")
    parser.add_argument("--sunglint-margin", type=float, default=20.0, help="0 disables foam/glint removal")
    parser.add_argument("--output", default="overlay.png")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.model == "sam3":
        model = load_model("sam3", "facebook/sam3", device)
        configure_model(model, "text", args.prompt, args.threshold, None)
    else:
        model = load_model("mobile_sam", "mobile_sam.pt", device)

    water_lab = convert_opencv_lab(*median_water_color(args.image), device=device)
    image = load_image(args.image)
    results, slice_info = process_image(args.image, model, water_lab, device, image=image)
    water = reconstruct_mask_gpu(results, slice_info, device, "OR")
    water = apply_sunglint_mask(water, rgb_to_lab_gpu(image, device), water_lab, args.sunglint_margin)

    coverage = calculate_coverage(water)
    name = os.path.basename(args.image)
    save_overlay(image, water.cpu().numpy(), f"{name} | {args.model} | {coverage:.2f}% kelp", args.output)
    print(f"{name}: {coverage:.2f}% kelp ({args.model}); overlay saved to {args.output}")


if __name__ == "__main__":
    main()
