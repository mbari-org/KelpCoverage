import argparse
import sys

from PIL import Image

from fss_stitch.config import auto_output_path, load_config
from fss_stitch.geometry import compute_scale_matched_crop_size, compute_support_crop_size
from fss_stitch.image_dir import process_image_dir, validation_query
from fss_stitch.model import LAYOUTS, SUPPORT_RATIO, SUPPORT_RATIO_NSHOT
from fss_stitch.single import collect_single
from fss_stitch.stitch import stitch


def _print_scale_hint(slice_size: int, canvas_size: int, support_ratio: float, compensate: bool) -> None:
    assert slice_size > 0, "slice_size must be positive"
    assert 0.0 < support_ratio < 1.0, "support_ratio must be in (0, 1)"
    rec = compute_scale_matched_crop_size(slice_size, canvas_size, support_ratio, compensate)
    sup_h = round(canvas_size * support_ratio)
    qry_h = canvas_size - sup_h
    print()
    print("── Scale-matching hint ─────────────────────────────────────────")
    print(f"  SAHI slice size     : {slice_size} px from original image")
    if compensate:
        print(f"  Recommended support crop: {rec} px  (compensates for {sup_h}/{qry_h}"
              f" canvas ratio → same visual scale)")
    else:
        print(f"  Recommended support crop: {rec} px  (same spatial extent as slice)")
        print(f"  Note: support will appear {sup_h/qry_h:.2f}× more zoomed than query in canvas")
        print(f"        Use --scale-compensate to equalize visual scale (crop = {round(rec*sup_h/qry_h)} px)")
    print("─────────────────────────────────────────────────────────────────")
    print()


def run_config(args: argparse.Namespace) -> None:
    assert args.config, "--config is required here"
    cfg = load_config(args.config)
    assert cfg["layout"], "config layout must be set"
    if not cfg["output_path"]:
        cfg["output_path"] = auto_output_path(cfg["support_regions"], cfg["name"])
    eff_ratio = cfg.get("support_ratio") or args.support_ratio
    eff_layout = cfg.get("layout", args.layout)
    if args.slice_size:
        hint_ratio = eff_ratio or (SUPPORT_RATIO if eff_layout == "1shot" else SUPPORT_RATIO_NSHOT)
        _print_scale_hint(args.slice_size, cfg["canvas_size"], hint_ratio, args.scale_compensate)
    stitch(
        support_regions=cfg["support_regions"],
        query_path=cfg["query_path"],
        query_crop_xyxy=cfg["query_crop"],
        output_path=cfg["output_path"],
        canvas_size=cfg["canvas_size"],
        support_ratio=eff_ratio,
        layout_type=eff_layout,
    )


def _print_image_dir_header(args: argparse.Namespace, layout: str, n_slots: int, crop_sz: int) -> None:
    assert n_slots > 0 and crop_sz > 0, "slots and crop size must be positive"
    assert layout in LAYOUTS, f"unknown layout {layout!r}"
    print("\n── Image-dir mode ──────────────────────────────────────────────")
    print(f"  Layout    : {layout}  ({n_slots} support slots)")
    print(f"  Crop size : {crop_sz}×{crop_sz} px  "
          f"(tile={args.tile_size}, canvas={args.canvas_size})")
    if args.validate:
        print(f"  Validate  : query preview = first support image, "
              f"{args.tile_size}×{args.tile_size} crop at same origin")
    print()


def run_image_dir(args: argparse.Namespace) -> None:
    assert args.image_dir, "--image-dir is required here"
    assert args.tile_size > 0, "--tile-size must be positive"
    layout = args.layout if args.layout != "auto" else "l_shape"
    n_slots = args.n_slots or (5 if layout == "l_shape" else 3)
    crop_sz = args.crop_size or compute_support_crop_size(args.canvas_size, SUPPORT_RATIO_NSHOT, args.tile_size)
    _print_image_dir_header(args, layout, n_slots, crop_sz)

    regions = process_image_dir(args.image_dir, n_slots, crop_sz, crop_sz, args.backend)
    query_path, query_crop = validation_query(regions, args.tile_size) if args.validate else (None, None)
    stitch(
        support_regions=regions,
        query_path=query_path,
        query_crop_xyxy=query_crop,
        output_path=args.output or auto_output_path(regions, args.name),
        canvas_size=args.canvas_size,
        support_ratio=args.support_ratio,
        layout_type=layout,
    )


def run_single(args: argparse.Namespace) -> None:
    assert hasattr(args, "support"), "parsed CLI arguments required"
    assert args.canvas_size > 0, "--canvas-size must be positive"
    if not args.support:
        print("ERROR: --support or --image-dir is required (or use --config).")
        sys.exit(1)
    support_img = Image.open(args.support)
    query_img = Image.open(args.query) if args.query else None
    if args.slice_size:
        _print_scale_hint(args.slice_size, args.canvas_size, args.support_ratio or SUPPORT_RATIO, args.scale_compensate)
    region, query_crop = collect_single(args, support_img, query_img)
    stitch(
        support_regions=[region],
        query_path=args.query,
        query_crop_xyxy=query_crop,
        output_path=args.output or auto_output_path([region], args.name),
        canvas_size=args.canvas_size,
        support_ratio=args.support_ratio,
        layout_type=args.layout,
    )
