import os
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm
from kelp_coverage import config as cfg
from kelp_coverage.core.candidates import check_shortcut_condition, select_prompt_points
from kelp_coverage.core.color import load_image, rgb_to_lab_gpu
from kelp_coverage.core.slicing import slice_image
from kelp_coverage.models.loader import SegmentationModel
from kelp_coverage.models.mobile_sam import MobileSAMModel
from kelp_coverage.models.sam3 import SAM3Model
from kelp_coverage.pipeline.params import SliceParams
from kelp_coverage.models.sam3_setup import free_cuda


_NO_BOXES = np.empty((0, 4), dtype=np.float32)


SliceResult = Tuple[torch.Tensor, Any, Any]


def _crop_padding(mask: torch.Tensor, padding: int) -> torch.Tensor:
    assert mask.ndim == 2, "mask must be (H, W)"
    assert padding >= 0, "padding must be non-negative"
    if padding > 0 and mask.shape[0] > 2 * padding and mask.shape[1] > 2 * padding:
        return mask[padding:-padding, padding:-padding]
    return mask


def _segment_sam3_direct(model: SAM3Model, slice_info: Dict, padding: int, merge_water_mask: bool) -> List[SliceResult]:
    assert model.mode in ("text", "hierarchical", "fss"), f"mode '{model.mode}' needs prompts"
    assert slice_info["img_list"], "no slices to segment"
    results: List[SliceResult] = []
    for slice_img in slice_info["img_list"]:
        points, boxes = np.array([]), _NO_BOXES
        if model.mode == "text":
            mask, boxes = model.segment_text(slice_img, merge_water_mask=merge_water_mask)
        elif model.mode == "hierarchical":
            mask, points, boxes = model.segment_hierarchical(slice_img, merge_water_mask=merge_water_mask)
        else:
            mask = model.segment_fss(slice_img)
        results.append((_crop_padding(mask, padding).cpu(), points, boxes))
        free_cuda()
    return results


def lab_slice(lab_tensor: torch.Tensor, start: Tuple[int, int], content: Tuple[int, int], padding: int) -> torch.Tensor:
    assert lab_tensor.ndim == 3, "lab_tensor must be (H, W, 3)"
    assert content[0] > 0 and content[1] > 0, "slice content must be non-empty"
    start_x, start_y = start
    end_y = min(start_y + content[0], lab_tensor.shape[0])
    end_x = min(start_x + content[1], lab_tensor.shape[1])
    lab = lab_tensor[start_y:end_y, start_x:end_x]
    if padding > 0:
        lab = F.pad(lab, (0, 0, padding, padding, padding, padding), "constant", 0)
    return lab


def _select_prompts(
    slice_info: Dict, lab_tensor: torch.Tensor, water_lab: torch.Tensor, device: str, p: SliceParams,
    verbose: bool, label: str,
) -> Tuple[List[SliceResult], List[Tuple[int, np.ndarray, np.ndarray]]]:
    assert lab_tensor.shape[:2] == slice_info["original_shape"][:2], "lab_tensor must match the image"
    assert water_lab.shape == (3,), "water_lab must be (3,)"
    img_list = slice_info["img_list"]
    results: List[SliceResult] = [(torch.empty(0), np.array([]), _NO_BOXES) for _ in img_list]
    pending: List[Tuple[int, np.ndarray, np.ndarray]] = []
    iterator = tqdm(enumerate(img_list), total=len(img_list), desc=f"  {label} slices", leave=False) \
        if verbose else enumerate(img_list)

    for i, slice_img in iterator:
        content = (slice_img.shape[0] - 2 * p.padding, slice_img.shape[1] - 2 * p.padding)
        lab = lab_slice(lab_tensor, slice_info["img_starting_pts"][i], content, p.padding)
        points_xy, diagnostics = select_prompt_points(
            lab, water_lab, num_points=p.num_points, threshold=p.threshold, grid_size=p.grid_size,
            std_threshold=p.std_threshold, slice_size=p.slice_size, return_diagnostics=True,
        )
        is_shortcut, _, _ = check_shortcut_condition(diagnostics or {}, p.uniform_thresh, p.water_thresh)
        if is_shortcut and verbose:
            print(f"    Slice {i}: uniform + water-colored (shortcut). Skipping SAM.")
        if is_shortcut or points_xy is None or len(points_xy) == 0:
            results[i] = (torch.ones(content, dtype=torch.bool, device=device), np.array([]), _NO_BOXES)
        else:
            pending.append((i, slice_img, points_xy))
    return results, pending


def _decode_sam3_prompts(
    model: SAM3Model, pending: List[Tuple[int, np.ndarray, np.ndarray]], results: List[SliceResult],
    padding: int, device: str,
) -> None:
    assert model.mode in ("point", "combined"), f"mode '{model.mode}' does not use prompts"
    assert len(pending) <= len(results), "more pending slices than results"
    for i, slice_img, pts in pending:
        if model.mode == "combined":
            mask, boxes = model.segment_combined(slice_img, pts)
        else:
            mask, boxes = model.segment_points(slice_img, pts), _NO_BOXES
        results[i] = (_crop_padding(mask, padding).to(device), pts, boxes)


def _decode_batched(
    model: MobileSAMModel, pending: List[Tuple[int, np.ndarray, np.ndarray]], results: List[SliceResult],
    p: SliceParams, device: str, verbose: bool,
) -> None:
    assert p.gpu_batch_size > 0, "gpu_batch_size must be positive"
    assert len(pending) <= len(results), "more pending slices than results"
    n_batches = (len(pending) + p.gpu_batch_size - 1) // p.gpu_batch_size
    for b in range(n_batches):
        batch = pending[b * p.gpu_batch_size:(b + 1) * p.gpu_batch_size]
        if verbose:
            print(f"    SAM batch {b + 1}/{n_batches}: {len(batch)} slices...")
        batch_tensor, input_sizes = model.preprocess([item[1] for item in batch])
        embeddings = model.encode(batch_tensor)
        for j, (orig_idx, slice_img, pts) in enumerate(batch):
            mask = model.decode(embeddings[j].unsqueeze(0), pts, slice_img.shape[:2], input_sizes[j])
            results[orig_idx] = (_crop_padding(mask, p.padding).to(device), pts, _NO_BOXES)


def process_image(
    image_path: str,
    model: SegmentationModel,
    water_lab: torch.Tensor,
    device: str,
    slice_size: int          = cfg.SLICE_SIZE,
    slice_overlap: float     = cfg.SLICE_OVERLAP,
    padding: int             = cfg.PADDING,
    num_points: int          = cfg.NUM_POINTS,
    threshold: int           = cfg.THRESHOLD,
    grid_size: int           = cfg.GRID_SIZE,
    std_threshold: float     = cfg.UNIFORMITY_STD_THRESHOLD,
    uniform_thresh: float    = cfg.UNIFORM_GRID_THRESH,
    water_thresh: float      = cfg.WATER_GRID_THRESH,
    gpu_batch_size: int      = cfg.GPU_BATCH_SIZE,
    downsample_factor: float = cfg.DOWNSAMPLE_FACTOR,
    clahe: bool              = cfg.CLAHE_ENABLED,
    merge_water_mask: bool   = False,
    verbose: bool            = False,
    image: Optional[np.ndarray] = None,
    lab_tensor: Optional[torch.Tensor] = None,
) -> Tuple[List[SliceResult], Dict]:
    p = SliceParams(slice_size, slice_overlap, padding, num_points, threshold, grid_size, std_threshold,
                    uniform_thresh, water_thresh, gpu_batch_size, downsample_factor, clahe, merge_water_mask)
    assert p.slice_size > 2 * p.padding, "slice_size must exceed twice the padding"
    if image is None:
        image = load_image(image_path, downsample_factor, clahe)
    slice_info = slice_image(image, slice_size, slice_overlap, padding)
    mode = model.mode if isinstance(model, SAM3Model) else None
    if mode in ("text", "hierarchical", "fss"):
        assert isinstance(model, SAM3Model)
        return _segment_sam3_direct(model, slice_info, padding, merge_water_mask), slice_info

    if lab_tensor is None:
        lab_tensor = rgb_to_lab_gpu(image, device)
    label = os.path.basename(image_path)
    results, pending = _select_prompts(slice_info, lab_tensor, water_lab, device, p, verbose, label)
    if pending and isinstance(model, SAM3Model):
        _decode_sam3_prompts(model, pending, results, padding, device)
    elif pending:
        assert isinstance(model, MobileSAMModel)
        _decode_batched(model, pending, results, p, device, verbose)
    return results, slice_info
