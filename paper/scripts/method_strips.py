#!/usr/bin/env python3
"""One comparison figure per scene: the original frame and each method's overlay.

Each scene is written as its own file so it can be placed and sized on its
own. Overlay directories are indexed recursively by frame stem, so scenes may
come from different flights and runs; originals are searched across every
--images-root. A table of what was found prints first, so a missing overlay
shows up on stdout rather than as a grey panel in the paper.

  # paper Fig. 2 (DSC02484); Figs. 3 and 4 use --scenes-file with the agreement_extremes.py lists
  python paper/scripts/method_strips.py \\
      --scenes trinity-2_20250618T165438_Seymour_DSC02484 \\
      --method sam3=results/all_methods/sam3 --method hab=kom_masks \\
      --method sahisam=results/all_methods/sahisam \\
      --label "sam3=SAM3 (zero-shot)" --label hab=Habitat-Mapper --label "sahisam=color-seed MobileSAM" \\
      --images-root images --cols 2 --out-dir results/figures

Repeating a method NAME merges its directories into one column (first listed
wins), for a method whose curated and survey frames are in different directories.
"""

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from PIL import Image, ImageDraw

import common

Cells = List[Tuple[str, Optional[Path]]]

_coverage_cache: Dict[Path, Optional[float]] = {}


def coverage(path: Optional[Path]) -> Optional[float]:
    """Percent of the frame a mask marks as kelp (any non-zero pixel); None when unavailable."""
    if path is None:
        return None
    if path not in _coverage_cache:
        try:
            _coverage_cache[path] = common.coverage_pct(path)
        except OSError as e:
            print(f"  ! coverage unreadable for {path}: {e}")
            _coverage_cache[path] = None
    return _coverage_cache[path]


def index_methods(specs: List[str]) -> Tuple[Dict[str, Dict[str, Path]], Dict[str, Dict[str, Path]], List[str]]:
    """(display files, bare masks, column order). Overlays win for display; masks give coverage."""
    display: Dict[str, Dict[str, Path]] = {}
    masks: Dict[str, Dict[str, Path]] = {}
    order: List[str] = []
    for spec in specs:
        name, disp = common.index_display(spec)
        _, msk = common.index_masks(spec)
        if name not in display:
            display[name], masks[name] = {}, {}
            order.append(name)
        for stem, p in disp.items():
            display[name].setdefault(stem, p)
        for stem, p in msk.items():
            masks[name].setdefault(stem, p)
    return display, masks, order


def resolve(scenes: List[str], display: Dict[str, Dict[str, Path]], order: List[str],
            roots: List[str]) -> Dict[str, Cells]:
    """Per scene, (column, file) cells, printing an OK / MISSING table."""
    width = max(len(s) for s in scenes)
    cols = (["original"] if roots else []) + order
    print("\n" + "scene".ljust(width) + "".join(f"{c:>14}" for c in cols))
    resolved: Dict[str, Cells] = {}
    missing = 0
    for stem in scenes:
        cells: Cells = [("original", common.find_original(roots, stem))] if roots else []
        cells += [(name, display[name].get(stem)) for name in order]
        missing += sum(1 for _, p in cells if p is None)
        print(stem.ljust(width) + "".join(f"{'OK' if p else 'MISSING':>14}" for _, p in cells))
        resolved[stem] = cells
    if missing:
        print(f"\n! {missing} missing panel(s) - those render grey.")
    return resolved


def label_for(name: str, stem: str, masks: Dict[str, Dict[str, Path]], pretty: Dict[str, str],
              args: argparse.Namespace) -> str:
    label = pretty.get(name, name)
    if not args.no_coverage and name != "original":
        pct = coverage(masks.get(name, {}).get(stem))
        if pct is not None:
            label += f"  ({pct:.2f}% cover)"
    return label


def strip(stem: str, cells: Cells, masks: Dict[str, Dict[str, Path]], pretty: Dict[str, str],
          args: argparse.Namespace) -> Image.Image:
    """Label strip over each panel, wrapped into --cols columns."""
    pw, gap, hdr = args.panel, args.gap, args.header
    imgs = [common.load_small(p, pw) if p else Image.new("RGB", (pw, int(pw * 0.66)), "#dddddd")
            for _, p in cells]
    ph = max(int(im.height * pw / im.width) for im in imgs)
    cols = min(args.cols if args.cols > 0 else len(imgs), len(imgs))
    rows = -(-len(imgs) // cols)
    sheet = Image.new("RGB", (cols * pw + (cols - 1) * gap, rows * (hdr + ph) + (rows - 1) * gap), "white")
    d = ImageDraw.Draw(sheet)
    for i, ((name, _p), im) in enumerate(zip(cells, imgs)):
        r, c = divmod(i, cols)
        x, y = c * (pw + gap), r * (hdr + ph + gap)
        sheet.paste(im.resize((pw, ph)), (x, y + hdr))
        if hdr:
            d.text((x + 4, y + max(0, hdr // 2 - 6)), label_for(name, stem, masks, pretty, args),
                   fill="black")
    return sheet


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--scenes", nargs="+", default=[], help="frame stems, one figure per scene")
    ap.add_argument("--scenes-file", action="append", default=[], metavar="TXT",
                    help="repeatable; file of frame stems (agreement_extremes.py --write-list)")
    ap.add_argument("--method", action="append", required=True, metavar="NAME=DIR",
                    help="repeatable; columns follow first appearance")
    ap.add_argument("--images-root", action="append", default=[], metavar="DIR", help="repeatable")
    ap.add_argument("--no-original", action="store_true", help="omit the original-frame column")
    ap.add_argument("--label", action="append", default=[], metavar="NAME=TEXT", help="column header text")
    ap.add_argument("--no-coverage", action="store_true", help="omit the coverage %% (skips reading masks)")
    ap.add_argument("--cols", type=int, default=0, help="panels per row; 0 puts them all on one row")
    ap.add_argument("--panel", type=int, default=900, help="panel width px")
    ap.add_argument("--gap", type=int, default=8)
    ap.add_argument("--header", type=int, default=30, help="label strip height px; 0 for none")
    ap.add_argument("--quality", type=int, default=94)
    ap.add_argument("--prefix", default="fig_strip", help="output filename prefix")
    ap.add_argument("--out-dir", default="results/figures")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    scenes = list(dict.fromkeys(args.scenes + common.read_stems(args.scenes_file)))
    if not scenes:
        sys.exit("No scenes: pass --scenes and/or --scenes-file.")
    display, masks, order = index_methods(args.method)
    pretty = dict(s.partition("=")[::2] for s in args.label)
    roots = [] if args.no_original else args.images_root
    resolved = resolve(scenes, display, order, roots)
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    for stem, cells in resolved.items():
        out = Path(args.out_dir) / f"{args.prefix}_{stem}.jpg"
        im = strip(stem, cells, masks, pretty, args)
        im.save(out, quality=args.quality)
        print(f"wrote {out}  ({im.width}x{im.height})")


if __name__ == "__main__":
    main()
