"""
stitch_image.py — Build a unified spatial canvas for FSS-SAM3.

Paper: "Few-Shot Semantic Segmentation Meets SAM3" (arXiv:2604.05433)

Layout options
--------------
1shot  (default for 1 support image)
  ┌─────────────────────────────────────────┐
  │   support  (top 60% = 605 px)           │
  ├─────────────────────────────────────────┤
  │   query    (bot 40% = 403 px)           │
  └─────────────────────────────────────────┘

l_shape  (default for 5 support images — best paper 5-shot result, §5.1)
  ┌────────┬────────┬────────┐
  │  sup0  │  sup1  │  sup2  │   ← 3 images top row (each 336×333px)
  ├────┬───┴───┬────┴────────┤
  │ s3 │       │             │   ← 2 images left col (each 333×337px)
  ├────┤ query │             │
  │ s4 │       │             │
  └────┴───────┴─────────────┘   query: 675×675px bottom-right

horizontal_strip  (N support images in top row, query below)
vertical_strip    (N support images in left column, query right)

Scale matching (--slice-size / --scale-compensate)
--------------------------------------------------
SAHI tiles are fixed-pixel crops from the full UAV image.  For best results,
the support crop should represent the same spatial extent as one tile:

  --slice-size 1024          : the support crop hint = 1024 px from original
  --scale-compensate         : adjusts hint to account for canvas ratio so that
                               objects appear at the same visual scale in both
                               support and query regions of the canvas.
                               Hint = slice_size × (support_canvas_h / query_h)

Three supported workflows
--------------------------
Exp 1 — one otter, tight crop (CLI):
    python stitch_image.py \\
        --name exp1_one_otter \\
        --support source.jpg --support-crop 0 0 50 25 --support-bbox 5 5 45 20 \\
        --query  source.jpg  --query-crop  0 200 300 300

Exp 2 — all three otters in one support region (CLI):
    python stitch_image.py \\
        --name exp2_all_otters \\
        --support source.jpg --support-crop 0 0 300 300 \\
        --support-bbox 10 10 60 35 \\
        --support-bbox 70 10 120 35 \\
        --support-bbox 130 10 180 35 \\
        --query  source.jpg  --query-crop  0 200 300 300

Exp 3 — five individual crops in l_shape layout (JSON config):
    python stitch_image.py --config exp3.json

    exp3.json:
    {
      "name": "exp3_five_crops",
      "layout": "l_shape",
      "support": [
        {"image": "source.jpg", "crop": [  0, 0, 50, 25], "bboxes": [[5,  5, 45, 20]]},
        {"image": "source.jpg", "crop": [ 60, 0,110, 25], "bboxes": [[65, 5,105, 20]]},
        {"image": "source.jpg", "crop": [120, 0,170, 25], "bboxes": [[125,5,165, 20]]},
        {"image": "source.jpg", "crop": [180, 0,230, 25], "bboxes": [[185,5,225, 20]]},
        {"image": "source.jpg", "crop": [240, 0,290, 25], "bboxes": [[245,5,285, 20]]}
      ],
      "query": {"image": "source.jpg", "crop": [0, 200, 300, 300]}
    }

Notes
-----
• All bboxes are specified in ORIGINAL image pixel coordinates (before any crop).
• Crop coords are also in original image pixels.
• --output or "output" in config overrides the auto-named directory.
• The output JSON (stitched.jpg.json) is consumed by
  kelp-coverage analyze --model-name sam3 --sam3-mode fss --fss-stitch-json <json>.
"""
import argparse

from fss_stitch.geometry import compute_support_crop_size
from fss_stitch.model import BACKENDS, CANVAS_SIZE, LAYOUTS
from fss_stitch.run import run_config, run_image_dir, run_single


def _add_dir_args(p: argparse.ArgumentParser) -> None:
    assert isinstance(p, argparse.ArgumentParser), "p must be a parser"
    assert compute_support_crop_size() > 0
    p.add_argument("--config", metavar="JSON",
                   help="JSON config file (for multi-slot support, exp 3).\n"
                        "See module docstring for format.  Overrides all other flags.")
    p.add_argument("--image-dir", metavar="DIR",
                   help="Directory of support images.  Each image → one canvas slot.\n"
                        "Images are processed in sorted order.  For each image a\n"
                        "fixed --crop-size px rectangle is placed interactively,\n"
                        "then a bounding box is drawn in the cropped view.")
    p.add_argument("--tile-size", type=int, default=1024, metavar="PX",
                   help="SAHI tile size used during inference (default: 1024).\n"
                        "Drives the auto crop-size calculation for scale consistency.")
    p.add_argument("--crop-size", type=int, default=None, metavar="PX",
                   help="Fixed square crop size for --image-dir mode (px from original).\n"
                        "Default: auto-computed from canvas + tile-size geometry.\n"
                        f"For l_shape + tile=1024: {compute_support_crop_size()} px.")
    p.add_argument("--validate", action="store_true",
                   help="Scale-consistency test: after collecting support crops, also\n"
                        "fill the query preview with a tile_size×tile_size crop from\n"
                        "the FIRST support image at the same origin.\n"
                        "In the saved canvas the top-left support slot should overlay\n"
                        "exactly on the top-left corner of the query preview.")
    p.add_argument("--n-slots", type=int, default=None, metavar="N",
                   help="Number of support slots to fill from --image-dir\n"
                        "(default: auto from --layout, e.g. 5 for l_shape).")


def _add_support_query_args(p: argparse.ArgumentParser) -> None:
    assert isinstance(p, argparse.ArgumentParser), "p must be a parser"
    assert p.formatter_class is argparse.RawTextHelpFormatter, "help text relies on raw formatting"
    p.add_argument("--support", metavar="PATH",
                   help="Support image (single-slot mode).")
    p.add_argument("--support-bbox", nargs=4, type=float, action="append",
                   metavar=("X0", "Y0", "X1", "Y1"),
                   help="Bounding box in ORIGINAL support image pixels.\n"
                        "Repeat for multiple boxes.  Omit to draw interactively.")
    p.add_argument("--support-crop", nargs=4, type=float,
                   metavar=("X0", "Y0", "X1", "Y1"),
                   help="Pre-crop the support image before stitching (original px).")
    p.add_argument("--interactive-support-crop", action="store_true",
                   help="Draw the support crop region interactively.")
    p.add_argument("--query",  metavar="PATH", default=None,
                   help="Optional: preview image for the query slot.\n"
                        "Omit to leave it gray (default).  The real query comes\n"
                        "from SAHI tiles at inference time — this is visual only.")
    p.add_argument("--query-crop", nargs=4, type=float,
                   metavar=("X0", "Y0", "X1", "Y1"),
                   help="Pre-crop the preview query image (original px).")
    p.add_argument("--interactive-query-crop", action="store_true",
                   help="Draw the query preview crop region interactively.")


def _add_layout_output_args(p: argparse.ArgumentParser) -> None:
    assert isinstance(p, argparse.ArgumentParser), "p must be a parser"
    assert p.formatter_class is argparse.RawTextHelpFormatter, "help text relies on raw formatting"
    p.add_argument("--layout", default="auto",
                   choices=["auto"] + list(LAYOUTS),
                   help="Canvas layout (default: auto).\n"
                        "  auto             — 1shot for 1 support, l_shape for 5, horizontal_strip otherwise\n"
                        "  1shot            — support top 60%%, query bottom 40%%\n"
                        "  l_shape          — 5-shot: 3 top + 2 left, query bottom-right (best per paper)\n"
                        "  horizontal_strip — N support in top row, query below\n"
                        "  vertical_strip   — N support in left col, query right")
    p.add_argument("--name", metavar="DIR",
                   help="Name the output directory (overrides auto-name).")
    p.add_argument("--output", metavar="PATH",
                   help="Full output path for stitched.jpg (overrides --name).")
    p.add_argument("--support-ratio", type=float, default=None,
                   help="Fraction of canvas for support band.  Default: 0.6 (1shot) or 0.33 (multi-shot).")
    p.add_argument("--canvas-size", type=int, default=CANVAS_SIZE,
                   help=f"Canvas size in pixels (default {CANVAS_SIZE}).")
    p.add_argument("--slice-size", type=int, default=None, metavar="PX",
                   help="SAHI slice size (px).  Used to print a scale-matching hint for the\n"
                        "support crop so both images represent the same spatial extent.")
    p.add_argument("--scale-compensate", action="store_true",
                   help="When printing the scale hint, adjust for canvas ratio so objects\n"
                        "appear at the same visual pixel scale in both canvas regions.\n"
                        "(Enlarges suggested support crop by support_h / query_h.)")
    p.add_argument("--backend", default="auto", choices=list(BACKENDS),
                   help="UI backend for interactive windows (default: auto).\n"
                        "  auto — try cv2 (with display test), fall back to web browser\n"
                        "  web  — browser UI via localhost, best for WSL\n"
                        "  cv2  — OpenCV windows (needs working display/X11)\n"
                        "  mpl  — matplotlib (slowest)")


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Stitch support + query images into a SAM3 spatial canvas.",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    _add_dir_args(p)
    _add_support_query_args(p)
    _add_layout_output_args(p)
    args = p.parse_args()
    assert args.backend in BACKENDS
    return args


def main() -> None:
    args = _parse_args()
    assert args is not None
    if args.config:
        run_config(args)
    elif args.image_dir:
        run_image_dir(args)
    else:
        run_single(args)


if __name__ == "__main__":
    main()
