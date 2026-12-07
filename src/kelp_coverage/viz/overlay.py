import os
from typing import List, Tuple
import cv2
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch


# Overlays are saved at most this many pixels wide; plotting full-resolution
# frames instead costs several GB of RAM for the same picture.
_FIGURE_MAX_PX = 2400


def _shrink(arr: np.ndarray, interpolation: int) -> np.ndarray:
    assert arr.ndim in (2, 3), "expected an image or mask"
    scale = _FIGURE_MAX_PX / max(arr.shape[:2])
    if scale >= 1.0:
        return arr
    size = (max(1, round(arr.shape[1] * scale)), max(1, round(arr.shape[0] * scale)))
    return cv2.resize(arr, size, interpolation=interpolation)


def _color_layer(mask: np.ndarray, rgb: Tuple[float, float, float], alpha: float) -> np.ndarray:
    assert mask.ndim == 2 and mask.dtype == bool, "mask must be (H, W) bool"
    assert 0.0 <= alpha <= 1.0, "alpha must be in [0, 1]"
    small = _shrink(mask.astype(np.uint8), cv2.INTER_NEAREST).astype(bool)
    layer = np.zeros((*small.shape, 4), np.float32)
    layer[small] = (*rgb, alpha)
    return layer


def _save_figure(image: np.ndarray, layers: List[np.ndarray], legend: List[Patch], title: str, output_path: str) -> None:
    assert image.ndim == 3, "image must be (H, W, 3)"
    assert layers and len(layers) == len(legend), "one legend entry per layer"
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    plt.figure(figsize=(12, 12))
    plt.imshow(_shrink(image, cv2.INTER_AREA))
    for layer in layers:
        plt.imshow(layer)
    plt.legend(handles=legend, loc="upper right", fontsize="large")
    plt.title(title, fontsize=14)
    plt.axis("off")
    plt.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close()


def save_binary_mask(full_mask: np.ndarray, image_base: str, mask_dir: str) -> None:
    assert full_mask.ndim == 2 and full_mask.dtype == bool, "full_mask must be (H, W) bool"
    assert image_base, "image_base must be non-empty"
    os.makedirs(mask_dir, exist_ok=True)
    path = os.path.join(mask_dir, f"{image_base}_kelp_mask.png")
    if not cv2.imwrite(path, (~full_mask).astype(np.uint8) * 255):
        raise OSError(f"Could not write mask: {path}")


def save_overlay(image: np.ndarray, water_mask: np.ndarray, title: str, output_path: str, label: str = "Kelp") -> None:
    assert water_mask.shape == image.shape[:2], "mask must match the image"
    assert label, "label must be non-empty"
    rgb = plt.get_cmap("ocean")(0.5)[:3]
    _save_figure(image, [_color_layer(~water_mask, rgb, 0.45)],
                 [Patch(facecolor=rgb, edgecolor=rgb, alpha=0.5, label=label)], title, output_path)


def save_erosion_visualization(
    image: np.ndarray, pre_erosion_mask: np.ndarray, post_erosion_mask: np.ndarray, title: str, output_path: str,
) -> None:
    assert pre_erosion_mask.shape == post_erosion_mask.shape == image.shape[:2], "masks must match the image"
    assert title, "title must be non-empty"
    _save_figure(
        image,
        [_color_layer(pre_erosion_mask, (1.0, 1.0, 1.0), 0.5), _color_layer(post_erosion_mask, (1.0, 0.0, 0.0), 0.6)],
        [Patch(facecolor="white", alpha=0.5, label="Before Erosion"), Patch(facecolor="red", alpha=0.6, label="After Erosion")],
        title, output_path,
    )
