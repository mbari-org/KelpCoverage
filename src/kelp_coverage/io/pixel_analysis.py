import os
import random
from typing import List, Optional, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm

from kelp_coverage import config

_IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png")


def _sample_lab_pixels(image_path: str, samples_per_image: int) -> Optional[np.ndarray]:
    assert samples_per_image > 0, "samples_per_image must be positive"
    assert image_path, "image_path must be non-empty"
    image = cv2.imread(image_path)
    if image is None:
        print(f"Warning: could not read {os.path.basename(image_path)}, skipping.")
        return None
    image_lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    num_pixels = image_lab.shape[0] * image_lab.shape[1]
    if num_pixels == 0:
        return None
    random_idx = random.sample(range(num_pixels), min(samples_per_image, num_pixels))
    return image_lab.reshape(-1, 3)[random_idx]


def _plot_lab_histograms(channels: List[List[int]], representative: Tuple[int, int, int]) -> None:
    assert len(channels) == 3, "expected L, a and b channels"
    assert len(representative) == 3, "representative must be (L, A, B)"
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    labels = ["L* Channel", "a* Channel", "b* Channel"]
    colors = ["gray", "green", "blue"]
    for ax, vals, label, color, med in zip(axes, channels, labels, colors, representative):
        ax.hist(vals, bins=32, color=color, alpha=0.7)
        ax.set_title(label)
        ax.axvline(med, color="r", linestyle="dashed", linewidth=2)
    fig.suptitle(f"Median LAB: {representative}")
    plt.show()


def find_representative_lab_color(
    directory: str,
    samples_per_image: int = config.LAB_SAMPLES_PER_IMAGE,
    visualize: bool = False,
) -> Optional[Tuple[int, int, int]]:
    assert os.path.isdir(directory), f"not a directory: {directory}"
    assert samples_per_image > 0, "samples_per_image must be positive"
    image_files = [f for f in os.listdir(directory) if f.lower().endswith(_IMAGE_EXTENSIONS)]
    if not image_files:
        print(f"No image files found in directory: {directory}")
        return None

    channels: List[List[int]] = [[], [], []]
    for filename in tqdm(image_files, desc="Analysing pixels in LAB space"):
        try:
            pixels = _sample_lab_pixels(os.path.join(directory, filename), samples_per_image)
        except Exception as e:
            print(f"Warning: error processing {filename}: {e}")
            continue
        if pixels is None:
            continue
        for c in range(3):
            channels[c].extend(pixels[:, c])

    if not channels[0]:
        print("No pixels were sampled.")
        return None
    representative = (int(np.median(channels[0])), int(np.median(channels[1])), int(np.median(channels[2])))
    if visualize:
        _plot_lab_histograms(channels, representative)
    return representative


def extract_location(filename: str) -> Optional[str]:
    assert isinstance(filename, str), "filename must be a string"
    parts = filename.split("_")
    if len(parts) < 3:
        return None
    location = f"{parts[0]}_{parts[1]}"
    assert location.count("_") >= 1
    return location
