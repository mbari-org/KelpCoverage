import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import torch
from kelp_coverage.core.color import load_image, rgb_to_lab_gpu
from kelp_coverage.core.mask import (
    apply_sunglint_mask,
    calculate_coverage,
    erode_mask_gpu,
    merge_hierarchical_masks,
    reconstruct_mask_gpu,
)
from kelp_coverage.models.loader import SegmentationModel
from kelp_coverage.pipeline.params import MergeParams, OutputParams, SliceParams
from kelp_coverage.pipeline.segment import SliceResult, process_image
from kelp_coverage.viz.overlay import save_binary_mask, save_erosion_visualization, save_overlay
from kelp_coverage.viz.slices import create_threshold_visualization, save_slice_visualization


Metadata = Dict[str, Tuple[Any, Any, Any]]


def _run_pass(
    image_path: str, model: SegmentationModel, water_lab: torch.Tensor, device: str, p: SliceParams,
    slice_size: int, image: np.ndarray, lab: torch.Tensor, verbose: bool,
) -> Tuple[List[SliceResult], Dict]:
    assert slice_size > 0, "slice_size must be positive"
    assert image.shape[:2] == lab.shape[:2], "image and lab tensor must match"
    if verbose:
        print(f"  [{os.path.basename(image_path)}] pass with slice_size={slice_size}...")
    return process_image(
        image_path, model, water_lab, device,
        slice_size=slice_size, slice_overlap=p.slice_overlap, padding=p.padding,
        num_points=p.num_points, threshold=p.threshold, grid_size=p.grid_size,
        std_threshold=p.std_threshold, uniform_thresh=p.uniform_thresh, water_thresh=p.water_thresh,
        gpu_batch_size=p.gpu_batch_size, downsample_factor=p.downsample_factor, clahe=p.clahe,
        merge_water_mask=p.merge_water_mask, verbose=verbose, image=image, lab_tensor=lab,
    )


@dataclass
class _Passes:
    water: torch.Tensor
    fine: Tuple[List[SliceResult], Dict]
    coarse: Optional[Tuple[List[SliceResult], Dict]] = None
    coarse_water: Optional[torch.Tensor] = None


def _compute_water_mask(
    image_path: str, model: SegmentationModel, water_lab: torch.Tensor, device: str,
    p: SliceParams, m: MergeParams, image: np.ndarray, lab: torch.Tensor, verbose: bool,
) -> _Passes:
    assert image.shape[:2] == lab.shape[:2], "image and lab tensor must match"
    assert m.hierarchical_slice_size > 0, "hierarchical_slice_size must be positive"
    fine = _run_pass(image_path, model, water_lab, device, p, p.slice_size, image, lab, verbose)
    if not m.hierarchical:
        return _Passes(reconstruct_mask_gpu(fine[0], fine[1], device, "OR"), fine)

    coarse = _run_pass(image_path, model, water_lab, device, p, m.hierarchical_slice_size, image, lab, verbose)
    fine_water = reconstruct_mask_gpu(fine[0], fine[1], device, "OR")
    coarse_water = reconstruct_mask_gpu(coarse[0], coarse[1], device, "AND")
    water = merge_hierarchical_masks(
        fine_water, coarse_water, lab, water_lab,
        use_erosion=m.use_erosion, erosion_kernel=m.erosion_kernel,
        use_color_validation=m.use_color_validation, color_threshold=m.color_threshold,
        lightness_threshold=m.lightness_threshold,
    )
    return _Passes(water, fine, coarse, coarse_water)


def _save_overlays(
    image: np.ndarray, base: str, viz_dir: str, coverage: float, water: torch.Tensor,
    pre_sunglint: torch.Tensor, sunglint_margin: float,
) -> None:
    assert water.shape == pre_sunglint.shape, "sunglint masks must match"
    assert 0.0 <= coverage <= 100.0, "coverage must be a percentage"
    save_overlay(image, water.cpu().numpy(), f"{base} | Coverage: {coverage:.2f}%",
                     os.path.join(viz_dir, f"{base}_overlay.png"))
    erased = (pre_sunglint & ~water).cpu().numpy()
    if sunglint_margin > 0 and erased.any():
        save_overlay(image, ~erased,
                         f"{base} | Sunglint mask (margin={sunglint_margin:.0f})",
                         os.path.join(viz_dir, f"{base}_sunglint.png"), label="Sunglint erased")


def _save_erosion_viz(image: np.ndarray, base: str, viz_dir: str, coarse_water: torch.Tensor, m: MergeParams) -> None:
    assert coarse_water.shape == image.shape[:2], "coarse mask must match the image"
    assert m.hierarchical, "erosion visualization requires hierarchical mode"
    pre = (~coarse_water).cpu().numpy()
    post = erode_mask_gpu(~coarse_water, m.erosion_kernel).cpu().numpy() if m.use_erosion else pre
    save_erosion_visualization(image, pre, post, f"{base} | Erosion Visualization",
                                   os.path.join(viz_dir, f"{base}_erosion.png"))


def _save_visualizations(
    image_path: str, image: np.ndarray, passes: _Passes, water_lab: torch.Tensor, device: str,
    p: SliceParams, m: MergeParams, out: OutputParams,
) -> None:
    assert passes.water.shape == image.shape[:2], "mask must match the image"
    assert out.slice_viz_max_size > 0, "slice_viz_max_size must be positive"
    base = os.path.splitext(os.path.basename(image_path))[0]
    viz_dir = os.path.join(out.run_dir, "visualizations")
    if out.slice_viz:
        save_slice_visualization(passes.fine[1], passes.fine[0], base, viz_dir,
                                     padding=p.padding, max_size=out.slice_viz_max_size)
    if out.coarse_slice_viz and passes.coarse is not None:
        save_slice_visualization(passes.coarse[1], passes.coarse[0], f"{base}_coarse", viz_dir,
                                     padding=p.padding, max_size=out.slice_viz_max_size)
    if out.threshold_viz:
        create_threshold_visualization(
            image_path, base, water_lab, viz_dir, device, threshold=p.threshold, slice_size=p.slice_size,
            slice_overlap=p.slice_overlap, downsample_factor=p.downsample_factor, clahe=p.clahe,
        )
    if out.erosion_viz and passes.coarse_water is not None:
        _save_erosion_viz(image, base, viz_dir, passes.coarse_water, m)


def _make_record(image_name: str, coverage: float, metadata: Metadata) -> Dict[str, Any]:
    assert image_name, "image_name must be non-empty"
    assert 0.0 <= coverage <= 100.0, "coverage must be a percentage"
    image_id, latitude, longitude = metadata.get(image_name, (None, None, None))
    return {
        "image_name":          image_name,
        "image_id":            int(image_id) if image_id is not None else None,
        "latitude":            float(latitude) if latitude is not None else None,
        "longitude":           float(longitude) if longitude is not None else None,
        "coverage_percentage": coverage,
    }


def analyze_image(
    image_path: str, model: SegmentationModel, water_lab: torch.Tensor, device: str,
    p: SliceParams, m: MergeParams, out: OutputParams, metadata: Metadata,
) -> Dict[str, Any]:
    assert os.path.isfile(image_path), f"image not found: {image_path}"
    assert water_lab.shape == (3,), "water_lab must be (3,)"
    image = load_image(image_path, p.downsample_factor, p.clahe)
    lab = rgb_to_lab_gpu(image, device)
    passes = _compute_water_mask(image_path, model, water_lab, device, p, m, image, lab, out.verbose)
    pre_sunglint = passes.water
    passes.water = apply_sunglint_mask(passes.water, lab, water_lab, m.sunglint_margin)
    coverage = calculate_coverage(passes.water)

    base = os.path.splitext(os.path.basename(image_path))[0]
    save_binary_mask(passes.water.cpu().numpy(), base, os.path.join(out.run_dir, "masks"))
    if out.overlay:
        _save_overlays(image, base, os.path.join(out.run_dir, "visualizations"), coverage,
                       passes.water, pre_sunglint, m.sunglint_margin)
    _save_visualizations(image_path, image, passes, water_lab, device, p, m, out)
    return _make_record(os.path.basename(image_path), coverage, metadata)
