import os
from typing import Any, Dict, Optional, Sequence, Tuple
import cv2
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.axes import Axes
from matplotlib.cm import ScalarMappable
from matplotlib.patches import Rectangle
from kelp_coverage import config
from kelp_coverage.core.color import load_image, rgb_to_lab_gpu
from kelp_coverage.core.slicing import slice_image as core_slice_image


def _grid_layout(slice_info: Dict) -> Tuple[int, int]:
    assert slice_info["img_list"], "slice_info has no slices"
    assert slice_info["img_starting_pts"], "slice_info has no starting points"
    cols = len(set(pt[0] for pt in slice_info["img_starting_pts"]))
    rows = (len(slice_info["img_list"]) + cols - 1) // cols
    return rows, cols


def _resize_mask_for_display(mask_np: np.ndarray, size: Tuple[int, int], pad_s: int) -> np.ndarray:
    assert mask_np.ndim == 2, "mask must be (H, W)"
    assert pad_s >= 0, "padding must be non-negative"
    w_new, h_new = size
    c_w, c_h = w_new - 2 * pad_s, h_new - 2 * pad_s
    if pad_s > 0 and c_w > 0 and c_h > 0:
        full_mask = np.zeros((h_new, w_new), dtype=bool)
        full_mask[pad_s:-pad_s, pad_s:-pad_s] = cv2.resize(
            mask_np.astype(np.uint8), (c_w, c_h), interpolation=cv2.INTER_NEAREST).astype(bool)
        return full_mask
    return cv2.resize(mask_np.astype(np.uint8), (w_new, h_new), interpolation=cv2.INTER_NEAREST).astype(bool)


def _draw_slice(ax: Axes, img: np.ndarray, entry: Tuple, index: int, padding: int, max_size: int) -> None:
    assert img.ndim == 3, "slice must be (H, W, 3)"
    assert max_size > 0, "max_size must be positive"
    mask_tensor = entry[0]
    points = entry[1] if len(entry) > 1 else np.array([])
    boxes = entry[2] if len(entry) > 2 else np.empty((0, 4), dtype=np.float32)

    scale = max_size / max(img.shape[:2])
    w_new, h_new = int(img.shape[1] * scale), int(img.shape[0] * scale)
    ax.imshow(cv2.resize(img, (w_new, h_new), interpolation=cv2.INTER_AREA))

    if mask_tensor.numel() > 0:
        overlay = np.zeros((h_new, w_new, 4), dtype=np.uint8)
        overlay[..., 2] = 255
        shown = _resize_mask_for_display(mask_tensor.cpu().numpy(), (w_new, h_new), int(padding * scale))
        overlay[..., 3] = np.where(shown, int(255 * 0.2), 0)
        ax.imshow(overlay)

    for box in boxes:
        ax.add_patch(Rectangle(
            (box[0] * scale, box[1] * scale), (box[2] - box[0]) * scale, (box[3] - box[1]) * scale,
            linewidth=1, edgecolor="yellow", facecolor="none",
        ))
    if len(points) > 0:
        pts_scaled = (np.array(points) * scale).astype(int)
        ax.plot(pts_scaled[:, 0], pts_scaled[:, 1], "o", color="red", markersize=3)
    ax.axis("off")
    ax.set_title(f"Slice {index}", fontsize=10)


def save_slice_visualization(
    slice_info: Dict,
    results: Sequence[Tuple[Any, ...]],
    image_base: str,
    viz_dir: str,
    padding: int = config.PADDING,
    max_size: int = config.SLICE_VIZ_MAX_SIZE,
    suptitle: Optional[str] = None,
) -> None:
    assert len(results) == len(slice_info["img_list"]), "one result per slice required"
    assert max_size > 0, "max_size must be positive"
    os.makedirs(viz_dir, exist_ok=True)
    if not slice_info["img_list"]:
        return

    rows, cols = _grid_layout(slice_info)
    fig, axes = plt.subplots(rows, cols, figsize=(3 * cols, 3 * rows + (0.4 if suptitle else 0)), squeeze=False)
    axes_flat = axes.flatten()
    if suptitle:
        fig.suptitle(suptitle, fontsize=12, fontweight="bold", y=0.98)

    for i, img in enumerate(slice_info["img_list"]):
        _draw_slice(axes_flat[i], img, results[i], i, padding, max_size)
    for ax in axes_flat[len(slice_info["img_list"]):]:
        ax.axis("off")

    plt.tight_layout(rect=(0, 0, 1, 0.94 if suptitle else 1.0))
    plt.savefig(os.path.join(viz_dir, f"{image_base}_slices_with_points.png"), dpi=150, bbox_inches="tight")
    plt.close()


def create_threshold_visualization(
    image_path: str,
    image_base: str,
    water_lab: torch.Tensor,
    viz_dir: str,
    device: str,
    threshold: int           = config.THRESHOLD,
    slice_size: int          = config.SLICE_SIZE,
    slice_overlap: float     = config.SLICE_OVERLAP,
    downsample_factor: float = config.DOWNSAMPLE_FACTOR,
    clahe: bool              = config.CLAHE_ENABLED,
    verbose: bool            = False,
) -> None:
    assert water_lab.shape == (3,), "water_lab must be (3,)"
    assert threshold > 0, "threshold must be positive"
    os.makedirs(viz_dir, exist_ok=True)
    slice_info = core_slice_image(load_image(image_path, downsample_factor, clahe), slice_size, slice_overlap)
    rows, cols = _grid_layout(slice_info)
    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 5 * rows), squeeze=False)
    axes_flat = axes.flatten()

    vmax = threshold * 2
    norm = mcolors.Normalize(vmin=0, vmax=vmax)
    cmap = plt.get_cmap("viridis_r")
    for i, img in enumerate(slice_info["img_list"]):
        dist_map = torch.linalg.norm(rgb_to_lab_gpu(img, device) - water_lab, dim=2).cpu().numpy()
        axes_flat[i].imshow(img)
        axes_flat[i].imshow(np.ma.masked_where(dist_map > vmax, dist_map), alpha=0.5, cmap=cmap, norm=norm)
        axes_flat[i].set_title(f"Slice {i}", fontsize=10)
        axes_flat[i].axis("off")
    for ax in axes_flat[len(slice_info["img_list"]):]:
        ax.axis("off")

    sm = ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    fig.colorbar(sm, ax=axes_flat.tolist(), label="Distance to Water LAB", shrink=0.8, aspect=20)
    plt.tight_layout()
    output_path = os.path.join(viz_dir, f"{image_base}_threshold_grid.png")
    plt.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close()
    if verbose:
        print(f"Saved threshold grid: {output_path}")
