#!/usr/bin/env python3
"""Select frames by a stated agreement criterion, and contact-sheet them.

IoU is the objective selector; the overlays are the qualitative check. Choosing
the cases by a stated rule rather than by eye is what keeps a figure from being
cherry-picked, so say the rule in the caption. Selection gates on coverage
first, because IoU is degenerate on near-empty frames.

  agree      both find canopy (>= --min-coverage), highest IoU
  middle     both find canopy, IoU nearest the median: the representative frame
  disagree   both find canopy, lowest IoU
  a_only     A finds canopy, B does not (largest A coverage first)
  b_only     B finds canopy, A does not
  best/worst plain IoU extremes, coverage-gated

A is the first method of --pair. The paper's figures used --pair hab sam3:
a_only is then Habitat-Mapper alone (top frame DSC01884, rafting seabirds) and
b_only SAM3 alone (top frame DSC02341), at --min-coverage 0.05.

  python paper/scripts/agreement_extremes.py \\
      --per-image paper/data/agreement_per_image.csv --pair hab sam3 \\
      --select agree a_only b_only --top 5 --min-coverage 0.05 \\
      --write-list results/agreement_site/lists

--write-list writes frames_<mode>.txt for method_strips.py --scenes-file.
Pass --method NAME=DIR (and --images-root) to also draw a contact sheet.
"""

import argparse
import csv
import math
import sys
from pathlib import Path
from statistics import median
from typing import Callable, Dict, List, Tuple

from PIL import Image, ImageDraw

import common

# image, iou, coverage A %, coverage B %
Row = Tuple[str, float, float, float]
Group = Tuple[str, str, List[Row]]


def read_rows(path: str, a: str, b: str) -> List[Row]:
    """Rows of the pair with a defined IoU, coverages in --pair order; both-empty frames tell nothing here."""
    rows = []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            if {r["method_a"], r["method_b"]} != {a, b}:
                continue
            try:
                iou = float(r["iou"])
            except (ValueError, KeyError):
                continue
            ca, cb = float(r["coverage_a_pct"]), float(r["coverage_b_pct"])
            if r["method_a"] != a:
                ca, cb = cb, ca
            if not math.isnan(iou):
                rows.append((r["image"], iou, ca, cb))
    return rows


def selectors(rows: List[Row], names: Tuple[str, str], mc: float) -> Dict[str, Tuple[str, Callable[[], List[Row]]]]:
    """mode -> (description, rows ranked best-first)."""
    a, b = names
    both = [r for r in rows if r[2] >= mc and r[3] >= mc]
    either = [r for r in rows if max(r[2], r[3]) >= mc]
    med = median([r[1] for r in both]) if both else 0.0
    return {
        "agree": (f"high coverage, high IoU (both >= {mc}%)", lambda: sorted(both, key=lambda x: -x[1])),
        "middle": (f"both >= {mc}%, IoU closest to the median ({med:.3f})",
                   lambda: sorted(both, key=lambda x: abs(x[1] - med))),
        "disagree": (f"both >= {mc}% but lowest IoU", lambda: sorted(both, key=lambda x: x[1])),
        "b_only": (f"{b} only: {b} >= {mc}%, {a} < {mc}%",
                   lambda: sorted([r for r in rows if r[3] >= mc and r[2] < mc], key=lambda x: -x[3])),
        "a_only": (f"{a} only: {a} >= {mc}%, {b} < {mc}%",
                   lambda: sorted([r for r in rows if r[2] >= mc and r[3] < mc], key=lambda x: -x[2])),
        "best": ("highest IoU", lambda: sorted(either, key=lambda x: -x[1])),
        "worst": ("lowest IoU", lambda: sorted(either, key=lambda x: x[1])),
    }


def write_lists(list_dir: str, groups: List[Group]) -> None:
    d = Path(list_dir)
    d.mkdir(parents=True, exist_ok=True)
    for mode, _desc, pick in groups:
        (d / f"frames_{mode}.txt").write_text("".join(f"{r[0]}\n" for r in pick))
        print(f"  wrote {d / f'frames_{mode}.txt'}  ({len(pick)} frame(s))")
    (d / "frames_selected.txt").write_text("".join(f"{r[0]}\n" for _m, _d, pick in groups for r in pick))


def contact_sheet(groups: List[Group], names: Tuple[str, str], args: argparse.Namespace) -> Image.Image:
    """Rows = selected frames, columns = [original] + each method's overlay."""
    methods = dict(common.index_display(s) for s in args.method)
    order = [m for m in names if m in methods] + [m for m in methods if m not in names]
    cell, hdr, rowlab, pad = args.cell, 26, 150, 6
    roots = [args.images_root] if args.images_root else []
    tiles = []
    for tag, _desc, pick in groups:
        for img, iou, _ca, _cb in pick:
            paths = ([common.find_original(roots, img)] if roots else []) + [methods[m].get(img) for m in order]
            ts = [common.load_small(p, cell) if p else Image.new("RGB", (cell, cell), "#dddddd") for p in paths]
            tiles.append((tag, img, iou, ts))
    ch = max(int(t.height * cell / t.width) for *_, ts in tiles for t in ts)
    labels = (["original"] if roots else []) + order
    sheet = Image.new("RGB", (rowlab + len(labels) * (cell + pad), hdr + len(tiles) * (ch + pad)), "white")
    d = ImageDraw.Draw(sheet)
    for c, lab in enumerate(labels):
        d.text((rowlab + c * (cell + pad) + 4, 6), lab, fill="black")
    for r, (tag, img, iou, ts) in enumerate(tiles):
        y = hdr + r * (ch + pad)
        d.text((4, y + ch // 2 - 16), tag.upper(), fill="black")
        d.text((4, y + ch // 2), f"IoU {iou:.3f}", fill="black")
        d.text((4, y + ch // 2 + 16), img[-22:], fill="#555555")
        for c, t in enumerate(ts):
            sheet.paste(t.resize((cell, ch)), (rowlab + c * (cell + pad), y))
    return sheet


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--per-image", required=True, help="agreement_per_image.csv")
    ap.add_argument("--pair", nargs=2, required=True, metavar=("A", "B"), help="method pair to rank by")
    ap.add_argument("--method", action="append", default=[], metavar="NAME=DIR",
                    help="repeatable; overlay directories for the contact sheet")
    ap.add_argument("--images-root", default=None, help="original frames, shown as the first column")
    ap.add_argument("--select", nargs="+", default=["agree", "middle", "a_only", "b_only"],
                    choices=["agree", "middle", "disagree", "b_only", "a_only", "best", "worst"])
    ap.add_argument("--min-coverage", type=float, default=0.5,
                    help="percent of the frame a mask must reach to count as finding canopy")
    ap.add_argument("--top", type=int, default=2, help="frames per group")
    ap.add_argument("--write-list", default=None, metavar="DIR", help="write frames_<mode>.txt lists")
    ap.add_argument("--cell", type=int, default=340, help="contact-sheet panel width px")
    ap.add_argument("--out", default="results/agreement_extremes.jpg", help="contact sheet (needs --method)")
    args = ap.parse_args()

    names = (args.pair[0], args.pair[1])
    rows = read_rows(args.per_image, *names)
    if not rows:
        sys.exit(f"No rows for pair {names[0]}/{names[1]} in {args.per_image}")
    sel = selectors(rows, names, args.min_coverage)
    groups: List[Group] = [(m, sel[m][0], sel[m][1]()[:args.top]) for m in args.select]

    print(f"\n-- {names[0]} vs {names[1]}: {len(rows)} frames with a defined IoU --")
    for mode, desc, pick in groups:
        print(f"\n  [{mode}] {desc}\n    {'IoU':>7}  {names[0]:>8}%  {names[1]:>8}%   image")
        for img, iou, ca, cb in pick:
            print(f"    {iou:7.3f}  {ca:8.2f}  {cb:8.2f}   {img}")
        if not pick:
            print("    (no frames matched)")
    if args.write_list:
        write_lists(args.write_list, groups)
    if args.method and any(pick for *_, pick in groups):
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        contact_sheet(groups, names, args).save(out, quality=92)
        print(f"\nwrote {out}")
    print(f"\nSelection rule for the caption: top {args.top} per group ({', '.join(args.select)}), "
          f"canopy = coverage >= {args.min_coverage}%.")


if __name__ == "__main__":
    main()
