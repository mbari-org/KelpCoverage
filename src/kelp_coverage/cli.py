import argparse
import sys
from typing import TYPE_CHECKING, Any
from kelp_coverage import __version__
from kelp_coverage import config as cfg
if TYPE_CHECKING:
    pass
from kelp_coverage.commands import analyze, debug, heatmap, prepare, setup


def _build_base_parser() -> argparse.ArgumentParser:
    assert cfg.DEFAULT_MODEL_NAME in cfg.MODEL_NAMES, "default model must be supported"
    assert cfg.SAM3_MODE in cfg.SAM3_MODES, "default SAM3 mode must be supported"
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--model-name", type=str, default=cfg.DEFAULT_MODEL_NAME, choices=list(cfg.MODEL_NAMES))
    p.add_argument("--sam-checkpoint", type=str, default=None,
                   help="Weights path or HF repo ID (default: auto-download for the chosen model).")
    p.add_argument("--sam3-mode", type=str, default=cfg.SAM3_MODE, choices=list(cfg.SAM3_MODES))
    p.add_argument("--text-prompt", type=str, default=None, help="Text prompt for SAM3 (e.g. \"water\").")
    p.add_argument("--sam3-score-threshold", type=float, default=cfg.SAM3_SCORE_THRESHOLD)
    p.add_argument("--slice-size", type=int, default=cfg.SLICE_SIZE)
    p.add_argument("--slice-overlap", type=float, default=cfg.SLICE_OVERLAP)
    p.add_argument("--padding", type=int, default=cfg.PADDING)
    p.add_argument("--clahe", action="store_true", default=cfg.CLAHE_ENABLED)
    p.add_argument("--downsample-factor", type=float, default=cfg.DOWNSAMPLE_FACTOR,
                   help="Divide image width and height by this (2 = half resolution).")
    p.add_argument("--pixel-csv", type=str, default="pixel_values.csv")
    p.add_argument("--num-points", type=int, default=cfg.NUM_POINTS)
    p.add_argument("--threshold", type=int, default=cfg.THRESHOLD)
    p.add_argument("--sunglint-margin", type=float, default=cfg.SUNGLINT_MARGIN,
                   help="CIE L* above the water color treated as foam/glint (0 disables).")
    p.add_argument("--grid-size", type=int, default=cfg.GRID_SIZE)
    p.add_argument("--uniformity-std-threshold", type=float, default=cfg.UNIFORMITY_STD_THRESHOLD)
    p.add_argument("--uniform-grid-thresh", type=float, default=cfg.UNIFORM_GRID_THRESH)
    p.add_argument("--water-grid-thresh", type=float, default=cfg.WATER_GRID_THRESH)
    p.add_argument("--verbose", "-v", action="store_true")
    return p


def _add_prepare_parser(sub: Any) -> None:
    assert hasattr(sub, "add_parser"), "sub must be a subparsers action"
    assert "prepare-csv" not in sub.choices, "prepare-csv registered twice"
    pp = sub.add_parser("prepare-csv", help="Convert a raw Tator export into the CSV format the pipeline expects.")
    pp.add_argument("export_csv", help="Raw Tator export CSV.")
    pp.add_argument("site", help="Site name as it appears in $section_name (e.g. Seymour).")
    pp.add_argument("-o", "--output", help="Output path (default: tator_<site>_prepared.csv).")


def _add_setup_parser(sub: Any) -> None:
    assert hasattr(sub, "add_parser"), "sub must be a subparsers action"
    assert "setup" not in sub.choices, "setup registered twice"
    sp = sub.add_parser("setup", help="Download images and compute water LAB color per site.")
    sp.add_argument("--tator-csv", type=str, default="tator_data.csv")
    sp.add_argument("--tator-token", type=str, required=True)
    sp.add_argument("--images", type=int, default=-1)
    sp.add_argument("--start-idx", type=int)
    sp.add_argument("--end-idx", type=int)
    sp.add_argument("--visualize", action="store_true")


def _add_analyze_parser(sub: Any, base: argparse.ArgumentParser) -> None:
    assert hasattr(sub, "add_parser"), "sub must be a subparsers action"
    assert isinstance(base, argparse.ArgumentParser), "base must be a parser"
    assert "analyze" not in sub.choices, "analyze registered twice"
    bool_flag = argparse.BooleanOptionalAction
    ap = sub.add_parser("analyze", parents=[base], help="Run kelp segmentation analysis.")
    ap.add_argument("--site", type=str)
    ap.add_argument("--run-name", type=str, default=None,
                    help="Results subdirectory name (default: hash of the run parameters).")
    ap.add_argument("--tator-csv", type=str, default=None, help="Prepared Tator CSV (image IDs and GPS).")
    ap.add_argument("--images", type=str, help="Comma-separated image filenames.")
    ap.add_argument("--count", type=int, default=-1)
    ap.add_argument("--gpu-batch-size", type=int, default=cfg.GPU_BATCH_SIZE)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--generate-overlay", action="store_true")
    ap.add_argument("--generate-slice-viz", action="store_true")
    ap.add_argument("--generate-coarse-slice-viz", action="store_true")
    ap.add_argument("--slice-viz-max-size", type=int, default=cfg.SLICE_VIZ_MAX_SIZE)
    ap.add_argument("--generate-threshold-viz", action="store_true")
    ap.add_argument("--generate-erosion-viz", action="store_true")
    ap.add_argument("--hierarchical", action=bool_flag, default=cfg.HIERARCHICAL)
    ap.add_argument("--hierarchical-slice-size", type=int, default=cfg.HIERARCHICAL_SLICE_SIZE)
    ap.add_argument("--use-erosion-merge", action=bool_flag, default=cfg.USE_EROSION_MERGE)
    ap.add_argument("--erosion-kernel-size", type=int, default=cfg.EROSION_KERNEL_SIZE)
    ap.add_argument("--use-color-validation", action=bool_flag, default=cfg.USE_COLOR_VALIDATION)
    ap.add_argument("--merge-color-threshold", type=int, default=cfg.MERGE_COLOR_THRESHOLD)
    ap.add_argument("--merge-lightness-threshold", type=float, default=cfg.MERGE_LIGHTNESS_THRESHOLD)
    ap.add_argument("--merge-water-mask", action="store_true", default=False,
                    help="SAM3 text modes: subtract a second 'water' pass from non-water detections.")
    ap.add_argument("--fss-stitch-json", type=str, default=None, metavar="PATH",
                    help="Stitch JSON from scripts/stitch_image.py (required for --sam3-mode fss).")


def _add_debug_parser(sub: Any, base: argparse.ArgumentParser) -> None:
    assert hasattr(sub, "add_parser"), "sub must be a subparsers action"
    assert isinstance(base, argparse.ArgumentParser), "base must be a parser"
    assert "debug-slice" not in sub.choices, "debug-slice registered twice"
    dp = sub.add_parser("debug-slice", parents=[base], help="Per-slice debug visualizations.")
    dp.add_argument("--image-path", type=str, required=True, nargs="+")
    dp.add_argument("--slice-index", type=int, required=True, nargs="+")
    dp.add_argument("--site", type=str, required=True)
    dp.add_argument("--override-threshold", type=int)
    dp.add_argument("--heatmap", action="store_true")
    dp.add_argument("--visualize-stages", action="store_true")


def _add_heatmap_parser(sub: Any) -> None:
    assert hasattr(sub, "add_parser"), "sub must be a subparsers action"
    assert "heatmap" not in sub.choices, "heatmap registered twice"
    hp = sub.add_parser("heatmap", help="Generate geospatial coverage heatmaps.")
    hp.add_argument("--coverage-data", type=str, required=True)
    hp.add_argument("--output", type=str)
    hp.add_argument("--grid-size", type=int, default=30)
    hp.add_argument("--show-grid-values", action="store_true")
    hp.add_argument("--show-points", action="store_true")
    hp.add_argument("--show-point-labels", action="store_true")
    hp.add_argument("--verbose", "-v", action="store_true")


def main() -> None:
    assert sys.argv, "sys.argv must be populated"
    from kelp_coverage.splash import play

    parser = argparse.ArgumentParser(description="Kelp coverage segmentation using Segment Anything Models.")
    parser.add_argument("--splash", action="store_true", help="Show the launch screen.")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)
    base = _build_base_parser()
    _add_prepare_parser(sub)
    _add_setup_parser(sub)
    _add_analyze_parser(sub, base)
    _add_debug_parser(sub, base)
    _add_heatmap_parser(sub)
    args = parser.parse_args()
    play(force=args.splash)
    if args.command == "prepare-csv":
        prepare.run(args)
    elif args.command == "setup":
        setup.run(args)
    elif args.command == "analyze":
        analyze.run(args)
    elif args.command == "debug-slice":
        debug.run(args)
    else:
        heatmap.run(args)


if __name__ == "__main__":
    main()
