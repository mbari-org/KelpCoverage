import argparse
import hashlib
import json
import os
import random
import sys
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple
from kelp_coverage import config as cfg
if TYPE_CHECKING:
    from kelp_coverage.pipeline import MergeParams, OutputParams, SliceParams
from kelp_coverage.io.pixel_values import LabColor, load_pixel_values, save_pixel_values


_HIERARCHICAL_HASH_KEYS = (
    "hierarchical_slice_size", "use_erosion_merge", "erosion_kernel_size",
    "use_color_validation", "merge_color_threshold", "merge_lightness_threshold",
)


_HASH_KEYS = (
    "model_name", "sam3_mode", "text_prompt", "slice_size", "slice_overlap", "padding", "clahe",
    "downsample_factor", "num_points", "threshold", "grid_size", "uniformity_std_threshold",
    "uniform_grid_thresh", "water_grid_thresh", "hierarchical", "merge_water_mask",
)


def _generate_run_hash(args: argparse.Namespace) -> str:
    assert isinstance(args.hierarchical, bool), "hierarchical must be a flag"
    keys = _HASH_KEYS + (_HIERARCHICAL_HASH_KEYS if args.hierarchical else ())
    key_args = {k: getattr(args, k, None) for k in keys}
    digest = hashlib.sha256(json.dumps(key_args, sort_keys=True).encode()).hexdigest()[:8]
    assert len(digest) == 8
    return digest


def _get_image_paths(args: argparse.Namespace, site_path: str) -> List[str]:
    assert os.path.isdir(site_path), f"not a directory: {site_path}"
    assert args.count == -1 or args.count > 0, "--count must be -1 or positive"
    if args.images:
        names = [n.strip() for n in args.images.split(",")]
        return [os.path.join(site_path, n) for n in names if os.path.exists(os.path.join(site_path, n))]
    paths = sorted(os.path.join(site_path, f) for f in os.listdir(site_path) if f.lower().endswith(".jpg"))
    if args.count != -1:
        random.shuffle(paths)
        return paths[:args.count]
    return paths


def _site_dirs(site: str) -> Tuple[str, str]:
    assert isinstance(site, str) and site, "site must be a non-empty string"
    if "_" not in site:
        raise ValueError(f"Site '{site}' must look like '<site>_<YYYYMM>'.")
    site_part, date_part = site.rsplit("_", 1)
    assert site_part and date_part, f"malformed site name '{site}'"
    return site_part, date_part


def _default_checkpoint(args: argparse.Namespace) -> str:
    assert args.sam_checkpoint is None or args.sam_checkpoint, "--sam-checkpoint must be non-empty"
    assert args.model_name in cfg.MODEL_NAMES, f"unknown model '{args.model_name}'"
    if args.sam_checkpoint is not None:
        return args.sam_checkpoint
    return cfg.DEFAULT_SAM3_CHECKPOINT if args.model_name == "sam3" else cfg.DEFAULT_MOBILE_SAM_CHECKPOINT


def _resolve_sites(args: argparse.Namespace, loc_to_pixel: Dict[str, LabColor]) -> List[str]:
    assert args.site is None or args.site, "--site must be non-empty"
    assert isinstance(loc_to_pixel, dict), "loc_to_pixel must be a dict"
    if args.site:
        return [args.site]
    if not loc_to_pixel:
        print("No --site specified and no pixel CSV found. Specify --site <name> to proceed.")
    return list(loc_to_pixel.keys())


def _site_water_lab(site: str, loc_to_pixel: Dict[str, LabColor], pixel_csv: str) -> Optional[LabColor]:
    from kelp_coverage.io.pixel_analysis import find_representative_lab_color
    assert isinstance(loc_to_pixel, dict), "loc_to_pixel must be a dict"
    assert site, "site must be non-empty"
    if site in loc_to_pixel:
        return loc_to_pixel[site]
    site_path = os.path.join("images", *_site_dirs(site))
    if not os.path.isdir(site_path):
        print(f"Site '{site}' has no water color in {pixel_csv} and no images in {site_path}, skipping.")
        return None
    print(f"Site '{site}' not in {pixel_csv}; measuring water color from {site_path}...")
    water_lab = find_representative_lab_color(site_path)
    if water_lab is not None:
        loc_to_pixel[site] = water_lab
        save_pixel_values(dict(loc_to_pixel), pixel_csv)
    return water_lab


def _slice_params(args: argparse.Namespace) -> "SliceParams":
    assert 0.0 <= args.slice_overlap < 1.0, "--slice-overlap must be in [0, 1)"
    from kelp_coverage.pipeline import SliceParams
    assert args.slice_size > 0 and args.gpu_batch_size > 0, "sizes must be positive"
    return SliceParams(
        slice_size=args.slice_size, slice_overlap=args.slice_overlap, padding=args.padding,
        num_points=args.num_points, threshold=args.threshold, grid_size=args.grid_size,
        std_threshold=args.uniformity_std_threshold, uniform_thresh=args.uniform_grid_thresh,
        water_thresh=args.water_grid_thresh, gpu_batch_size=args.gpu_batch_size,
        downsample_factor=args.downsample_factor, clahe=args.clahe, merge_water_mask=args.merge_water_mask,
    )


def _merge_params(args: argparse.Namespace) -> "MergeParams":
    from kelp_coverage.pipeline import MergeParams
    assert args.hierarchical_slice_size > 0, "--hierarchical-slice-size must be positive"
    assert args.erosion_kernel_size > 0, "--erosion-kernel-size must be positive"
    return MergeParams(
        hierarchical=args.hierarchical, hierarchical_slice_size=args.hierarchical_slice_size,
        use_erosion=args.use_erosion_merge, erosion_kernel=args.erosion_kernel_size,
        use_color_validation=args.use_color_validation, color_threshold=args.merge_color_threshold,
        lightness_threshold=args.merge_lightness_threshold, sunglint_margin=args.sunglint_margin,
    )


def _output_params(args: argparse.Namespace, site: str, run_dir: str, command_str: str) -> "OutputParams":
    from kelp_coverage.pipeline import OutputParams
    assert run_dir, "run_dir must be non-empty"
    assert command_str, "command_str must be non-empty"
    run_args: Dict[str, Any] = dict(vars(args), site_name=_site_dirs(site)[0])
    return OutputParams(
        run_dir=run_dir, command_str=command_str, run_args=run_args, site_name=site,
        tator_csv=args.tator_csv, verbose=args.verbose, overwrite=args.overwrite,
        overlay=args.generate_overlay, slice_viz=args.generate_slice_viz,
        coarse_slice_viz=args.generate_coarse_slice_viz, threshold_viz=args.generate_threshold_viz,
        erosion_viz=args.generate_erosion_viz, slice_viz_max_size=args.slice_viz_max_size,
    )


def _analyze_site(args: argparse.Namespace, site: str, water_lab: LabColor, model: Any, command_str: str) -> None:
    assert site and command_str, "site and command_str must be non-empty"
    from kelp_coverage.pipeline import run_analysis
    assert len(water_lab) == 3, "water_lab must be (L, A, B)"
    site_part, date_part = _site_dirs(site)
    site_path = os.path.join("images", site_part, date_part)
    if not os.path.isdir(site_path):
        print(f"Site path not found: {site_path}, skipping.")
        return
    image_paths = _get_image_paths(args, site_path)
    if not image_paths:
        print(f"No images found for site: {site}")
        return
    run_dir = os.path.join("results", site_part, date_part, args.run_name or _generate_run_hash(args))
    os.makedirs(run_dir, exist_ok=True)
    run_analysis(image_paths, model, water_lab, _slice_params(args), _merge_params(args),
                 _output_params(args, site, run_dir, command_str))


def run(args: argparse.Namespace) -> None:
    assert args.model_name in cfg.MODEL_NAMES, f"unknown model {args.model_name!r}"
    assert args.count == -1 or args.count > 0, "--count must be -1 or positive"
    import torch
    from tqdm import tqdm
    from kelp_coverage.models.loader import load_model
    from kelp_coverage.pipeline import configure_model

    args.sam_checkpoint = _default_checkpoint(args)
    os.makedirs("results", exist_ok=True)
    pixel_csv = os.path.join("results", args.pixel_csv)
    loc_to_pixel = load_pixel_values(pixel_csv)
    sites = _resolve_sites(args, loc_to_pixel)
    if not sites:
        return

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading model ({args.model_name}) once for all sites...", flush=True)
    try:
        model = load_model(args.model_name, args.sam_checkpoint, device)
    except (RuntimeError, FileNotFoundError, ImportError) as e:
        raise SystemExit(f"Could not load {args.model_name}: {e}") from e
    configure_model(model, args.sam3_mode, args.text_prompt, args.sam3_score_threshold, args.fss_stitch_json)

    command_str = " ".join(sys.argv)
    for site in (sites if args.verbose else tqdm(sites, desc="Overall Progress")):
        water_lab = _site_water_lab(site, loc_to_pixel, pixel_csv)
        if water_lab is not None:
            _analyze_site(args, site, water_lab, model, command_str)
