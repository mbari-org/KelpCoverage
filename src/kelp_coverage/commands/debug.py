import argparse
import os
from typing import TYPE_CHECKING, Any
if TYPE_CHECKING:
    pass
from kelp_coverage.io.pixel_values import load_pixel_values


def _debug_image(args: argparse.Namespace, image_path: str, water_lab: Any, device: str, debug_dir: str) -> None:
    from kelp_coverage.core.candidates import check_shortcut_condition, select_prompt_points
    from kelp_coverage.core.color import load_image, rgb_to_lab_gpu
    from kelp_coverage.core.slicing import slice_image
    from kelp_coverage.pipeline import lab_slice
    from kelp_coverage.viz.debug import build_debug_figures, save_debug_visualization

    assert os.path.isfile(image_path), f"image not found: {image_path}"
    assert os.path.isdir(debug_dir), f"not a directory: {debug_dir}"
    image = load_image(image_path, args.downsample_factor, args.clahe)
    lab = rgb_to_lab_gpu(image, device)
    slice_info = slice_image(image, args.slice_size, args.slice_overlap, args.padding)
    threshold = args.override_threshold or args.threshold
    base = os.path.splitext(os.path.basename(image_path))[0]

    for i in sorted(set(args.slice_index)):
        if not 0 <= i < len(slice_info["img_list"]):
            print(f"Slice index {i} out of range (0-{len(slice_info['img_list']) - 1}), skipping.")
            continue
        slice_img = slice_info["img_list"][i]
        content = (slice_img.shape[0] - 2 * args.padding, slice_img.shape[1] - 2 * args.padding)
        points_xy, diagnostics = select_prompt_points(
            lab_slice(lab, slice_info["img_starting_pts"][i], content, args.padding), water_lab,
            threshold=threshold, num_points=args.num_points, grid_size=args.grid_size,
            std_threshold=args.uniformity_std_threshold, slice_size=args.slice_size, return_diagnostics=True,
        )
        diagnostics = diagnostics or {}
        if points_xy is not None:
            diagnostics["final_points_xy"] = points_xy
        is_shortcut, _, _ = check_shortcut_condition(diagnostics, args.uniform_grid_thresh, args.water_grid_thresh)
        figs = build_debug_figures(
            slice_img, diagnostics, threshold, i, is_shortcut=is_shortcut, show_stages=args.visualize_stages,
            show_heatmap=args.heatmap, water_lab=water_lab, device=device, grid_size=args.grid_size,
        )
        save_debug_visualization(figs, debug_dir, base, i, threshold)


def run(args: argparse.Namespace) -> None:
    assert args.image_path, "--image-path is required"
    assert all(i >= 0 for i in args.slice_index), "--slice-index must be non-negative"
    import torch
    from kelp_coverage.core.color import convert_opencv_lab

    loc_to_pixel = load_pixel_values(os.path.join("results", args.pixel_csv))
    if args.site not in loc_to_pixel:
        print(f"Site '{args.site}' not in pixel CSV.")
        return
    device = "cuda" if torch.cuda.is_available() else "cpu"
    water_lab = convert_opencv_lab(*loc_to_pixel[args.site], device=device)
    debug_dir = os.path.join("results", "debug")
    os.makedirs(debug_dir, exist_ok=True)
    for image_path in args.image_path:
        if not os.path.exists(image_path):
            print(f"Not found: {image_path}")
            continue
        _debug_image(args, image_path, water_lab, device, debug_dir)
