from typing import Any, Dict, Sequence, Tuple

import torch
import torch.nn.functional as F

from kelp_coverage import config


def reconstruct_mask_gpu(
    masks: Sequence[Tuple[Any, ...]],
    slice_info: Dict,
    device: str,
    merge_logic: str = "OR",
) -> torch.Tensor:
    assert device, "device must be non-empty"
    if merge_logic not in ("OR", "AND"):
        raise ValueError(f"merge_logic must be 'OR' or 'AND', got '{merge_logic}'")
    assert len(masks) == len(slice_info["img_starting_pts"]), "one mask per slice required"
    H, W = slice_info["original_shape"][:2]
    has_valid = any(torch.is_tensor(m[0]) and m[0].numel() > 0 for m in masks)

    # Uncovered pixels stay water under AND, so the coarse pass never invents kelp.
    use_and = merge_logic == "AND" and has_valid
    full_mask = torch.full((H, W), use_and, dtype=torch.bool, device=device)
    processed = torch.zeros((H, W), dtype=torch.bool, device=device)
    if not has_valid:
        return full_mask

    for i, entry in enumerate(masks):
        mask_tensor = entry[0]
        start_x, start_y = slice_info["img_starting_pts"][i]
        if not torch.is_tensor(mask_tensor) or mask_tensor.numel() == 0 or start_y >= H or start_x >= W:
            continue
        h, w = mask_tensor.shape
        end_y, end_x = min(start_y + h, H), min(start_x + w, W)
        region = (slice(start_y, end_y), slice(start_x, end_x))
        s_mask = mask_tensor[:end_y - start_y, :end_x - start_x].bool().to(device)
        if use_and:
            overlap = processed[region]
            full_mask[region][overlap]  &= s_mask[overlap]
            full_mask[region][~overlap]  = s_mask[~overlap]
            processed[region]            = True
        else:
            full_mask[region] |= s_mask

    return full_mask


def erode_mask_gpu(kelp_mask: torch.Tensor, kernel_size: int) -> torch.Tensor:
    assert kelp_mask.ndim == 2 and kelp_mask.dtype == torch.bool, "kelp_mask must be (H, W) bool"
    assert kernel_size > 0, "kernel_size must be positive"
    if kernel_size % 2 == 0:
        kernel_size += 1
    dilated_inv = (
        F.max_pool2d(
            (~kelp_mask).float().unsqueeze(0).unsqueeze(0),
            kernel_size=kernel_size,
            stride=1,
            padding=kernel_size // 2,
        )
        .squeeze()
        .bool()
    )
    return ~dilated_inv


def merge_hierarchical_masks(
    fine_water: torch.Tensor,
    coarse_water: torch.Tensor,
    lab_tensor: torch.Tensor,
    water_lab: torch.Tensor,
    use_erosion: bool            = config.USE_EROSION_MERGE,
    erosion_kernel: int          = config.EROSION_KERNEL_SIZE,
    use_color_validation: bool   = config.USE_COLOR_VALIDATION,
    color_threshold: float       = config.MERGE_COLOR_THRESHOLD,
    lightness_threshold: float   = config.MERGE_LIGHTNESS_THRESHOLD,
) -> torch.Tensor:
    assert fine_water.shape == coarse_water.shape, "fine and coarse masks must match"
    assert lab_tensor.shape[:2] == fine_water.shape, "lab_tensor must match mask size"
    fine_kelp   = ~fine_water
    coarse_kelp = erode_mask_gpu(~coarse_water, erosion_kernel) if use_erosion else ~coarse_water

    agreed_kelp  = fine_kelp & coarse_kelp
    disagreement = fine_kelp ^ coarse_kelp
    validated_kelp = torch.zeros_like(disagreement)

    if use_color_validation and torch.any(disagreement):
        pixels_lab  = lab_tensor[disagreement]
        chroma_dist = torch.linalg.norm(pixels_lab[:, 1:] - water_lab[1:], dim=1)
        validated_kelp[disagreement] = (pixels_lab[:, 0] < lightness_threshold) & (chroma_dist > color_threshold)

    return ~(agreed_kelp | validated_kelp)


def apply_sunglint_mask(
    water_mask: torch.Tensor,
    lab_tensor: torch.Tensor,
    water_lab: torch.Tensor,
    sunglint_margin: float,
    pool_size: int = config.SUNGLINT_POOL_SIZE,
) -> torch.Tensor:
    assert lab_tensor.shape[:2] == water_mask.shape, "lab_tensor must match mask size"
    assert pool_size > 0, "pool_size must be positive"
    if sunglint_margin <= 0:
        return water_mask
    h, w = water_mask.shape
    l_coarse = F.avg_pool2d(
        lab_tensor[:, :, 0].unsqueeze(0).unsqueeze(0),
        kernel_size=pool_size, stride=pool_size, ceil_mode=True,
    )
    l_upsampled = F.interpolate(l_coarse, size=(h, w), mode="nearest").squeeze()
    return water_mask | (l_upsampled > water_lab[0] + sunglint_margin)


def calculate_coverage(water_mask: torch.Tensor) -> float:
    assert water_mask.ndim == 2, "water_mask must be (H, W)"
    assert water_mask.dtype == torch.bool, "water_mask must be bool"
    if water_mask.numel() == 0:
        return 0.0
    total = water_mask.numel()
    return ((total - int(torch.sum(water_mask).item())) / total) * 100.0
