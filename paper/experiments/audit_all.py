#!/usr/bin/env python3
"""Census of every frame: classify method agreement, count the classes, contact-sheet them.

Each frame of the --pair A B is classified from agreement_per_image.csv:

  agree        both >= --min-coverage, IoU >= --agree-iou
  disagree     both >= --min-coverage, IoU <  --agree-iou
  A_only       A >= --min-coverage, B below it   (candidate A false positive)
  B_only       B >= --min-coverage, A below it   (candidate B false positive)
  both_empty   neither reaches --min-coverage

Outputs in --out-dir: audit.csv (per-frame class, IoU, coverages), census.txt,
frames_<class>.txt (worst first), problem_frames.txt, frames_control.txt (the
frames where every method pair agrees most strongly) and, when --method dirs are
given, contact sheets in sheets/.

  python paper/experiments/audit_all.py \\
      --per-image paper/data/agreement_per_image.csv --pair sam3 hab \\
      --min-coverage 0.05 --out-dir results/audit_site \\
      --images-root images/trinity-2/20250319T181643 \\
      --method sam3=results/site_20250319/sam3 --method hab=kom_masks_site
"""

import argparse
import csv
import sys
import math
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import common  # noqa: E402

# image, iou, coverage A %, coverage B %, class
Frame = Tuple[str, float, float, float, str]


def read_csv(path: str, a: str, b: str) -> Tuple[List[List], Dict[str, Dict], Dict[str, Dict]]:
    """Rows of the pair (in --pair order), plus every pair's IoU and every method's coverage per frame."""
    rows: List[List] = []
    all_pairs: Dict[str, Dict] = {}
    all_cov: Dict[str, Dict] = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            try:
                iou = float(r["iou"])
            except (ValueError, KeyError):
                iou = float("nan")
            all_pairs.setdefault(r["image"], {})[tuple(sorted((r["method_a"], r["method_b"])))] = iou
            cov = all_cov.setdefault(r["image"], {})
            cov[r["method_a"]], cov[r["method_b"]] = float(r["coverage_a_pct"]), float(r["coverage_b_pct"])
            if {r["method_a"], r["method_b"]} == {a, b}:
                flip = r["method_a"] != a
                ca = float(r["coverage_b_pct"] if flip else r["coverage_a_pct"])
                cb = float(r["coverage_a_pct"] if flip else r["coverage_b_pct"])
                rows.append([r["image"], iou, ca, cb])
    return rows, all_pairs, all_cov


def classify(iou: float, ca: float, cb: float, names: Tuple[str, str], mc: float, agree_iou: float) -> str:
    if ca >= mc and cb >= mc:
        return "agree" if not math.isnan(iou) and iou >= agree_iou else "disagree"
    if ca >= mc:
        return f"{names[0]}_only"
    if cb >= mc:
        return f"{names[1]}_only"
    return "both_empty"


def severity(r: Frame, names: Tuple[str, str]) -> float:
    """Sort key, worst first: largest one-sided coverage, lowest disagreeing IoU."""
    _img, iou, ca, cb, cls = r
    if cls == f"{names[0]}_only":
        return -ca
    if cls == f"{names[1]}_only":
        return -cb
    if cls == "disagree":
        return iou if not math.isnan(iou) else 0.0
    return -max(ca, cb)


def write_census(outdir: Path, frames: List[Frame], names: Tuple[str, str], mc: float, agree_iou: float) -> None:
    a, b = names
    counts = Counter(r[4] for r in frames)
    total = len(frames)
    lines = [f"{a} vs {b}   n={total}   min-coverage={mc}%  agree-iou={agree_iou}", ""]
    for cls in (f"{a}_only", f"{b}_only", "disagree", "agree", "both_empty"):
        c = counts.get(cls, 0)
        note = f"  <- candidate {cls[:-5]} false positives" if cls.endswith("_only") else ""
        lines.append(f"  {cls:<16s} {c:4d}  ({c / total * 100:5.1f}%){note}")
    text = "\n".join(lines)
    print("\n" + text)
    (outdir / "census.txt").write_text(text + "\n")
    with open(outdir / "audit.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image", "class", "iou", f"coverage_{a}_pct", f"coverage_{b}_pct"])
        for img, iou, ca, cb, cls in sorted(frames, key=lambda r: (r[4], -r[3])):
            w.writerow([img, cls, f"{iou:.4f}", f"{ca:.3f}", f"{cb:.3f}"])


def write_list(path: Path, stems: List[str], root: Optional[str]) -> None:
    """One frame per line: its path under root when found, else the bare stem."""
    roots = [root] if root else []
    path.write_text("".join(f"{common.find_original(roots, s) or s}\n" for s in stems))


def write_class_lists(outdir: Path, frames: List[Frame], names: Tuple[str, str], args: argparse.Namespace) -> None:
    by_class: Dict[str, List[Frame]] = {}
    for r in frames:
        by_class.setdefault(r[4], []).append(r)
    print("\nper-class frame lists:")
    for cls in sorted(by_class):
        group = sorted(by_class[cls], key=lambda r: severity(r, names))
        write_list(outdir / f"frames_{cls}.txt", [r[0] for r in group], args.images_root)
        print(f"  {str(outdir / f'frames_{cls}.txt'):<56} {len(group):4d}")
    wanted = args.problem_classes or [f"{names[0]}_only", f"{names[1]}_only", "disagree"]
    problems = sorted((r for r in frames if r[4] in wanted), key=lambda r: severity(r, names))
    write_list(outdir / "problem_frames.txt", [r[0] for r in problems], args.images_root)
    print(f"\n{len(problems)} frame(s) in {' + '.join(wanted)} -> {outdir / 'problem_frames.txt'}")


def write_control(outdir: Path, all_pairs: Dict[str, Dict], all_cov: Dict[str, Dict],
                  args: argparse.Namespace) -> None:
    """Frames where every method sees canopy and every pair agrees, ranked by the worst pair."""
    cands = []
    for img, pairs in all_pairs.items():
        ious = [v for v in pairs.values() if not math.isnan(v)]
        covs = list(all_cov.get(img, {}).values())
        if len(ious) == len(pairs) and ious and covs and min(covs) >= args.min_coverage \
                and min(ious) >= args.control_min_iou:
            cands.append((img, min(ious), min(covs)))
    pick = sorted(cands, key=lambda x: -x[1])[:args.control_set]
    write_list(outdir / "frames_control.txt", [p[0] for p in pick], args.images_root)
    print(f"\ncontrol set: {len(pick)} frame(s) where every method agrees -> {outdir / 'frames_control.txt'}")
    for img, mi, cv in pick:
        print(f"    worst-pair IoU {mi:.3f}   min coverage {cv:5.2f}%   {img}")


def sheet_frames(frames: List[Frame], args: argparse.Namespace) -> List[Frame]:
    rows = [r for r in frames if not args.only or r[4] in args.only]
    if not args.only and not args.include_empty:
        rows = [r for r in rows if r[4] != "both_empty"]
    rows.sort(key=lambda r: (r[4], -r[3]))
    return rows[:args.max_sheet_frames]


def blank(cell: int) -> Image.Image:
    return Image.new("RGB", (cell, cell), "#ddd")


def draw_page(chunk: List[Frame], methods: Dict[str, Dict[str, Path]], order: List[str],
              names: Tuple[str, str], args: argparse.Namespace) -> Image.Image:
    cell, pad, hdr, rowlab = args.cell, 6, 24, 190
    labels = (["original"] if args.images_root else []) + order
    tiles = []
    for img, iou, ca, cb, cls in chunk:
        ts = []
        if args.images_root:
            o = common.find_original([args.images_root], img)
            ts.append(common.load_small(o, cell) if o else blank(cell))
        ts += [common.load_small(p, cell) if (p := methods[m].get(img)) else blank(cell) for m in order]
        tiles.append((img, iou, ca, cb, cls, ts))
    ch = max(int(t.height * cell / t.width) for *_, ts in tiles for t in ts)
    sheet = Image.new("RGB", (rowlab + len(labels) * (cell + pad), hdr + len(tiles) * (ch + pad)), "white")
    d = ImageDraw.Draw(sheet)
    for c, lab in enumerate(labels):
        d.text((rowlab + c * (cell + pad) + 4, 6), lab, fill="black")
    for r, (img, iou, ca, cb, cls, ts) in enumerate(tiles):
        y = hdr + r * (ch + pad)
        d.text((4, y + 4), cls, fill="black")
        d.text((4, y + 20), "IoU n/a" if math.isnan(iou) else f"IoU {iou:.3f}", fill="black")
        d.text((4, y + 36), f"{names[0]} {ca:.2f}%", fill="#333333")
        d.text((4, y + 52), f"{names[1]} {cb:.2f}%", fill="#333333")
        d.text((4, y + 72), img[-24:], fill="#777777")
        for c, t in enumerate(ts):
            sheet.paste(t.resize((cell, ch)), (rowlab + c * (cell + pad), y))
    return sheet


def write_sheets(outdir: Path, frames: List[Frame], names: Tuple[str, str], args: argparse.Namespace) -> None:
    methods = dict(common.index_display(s) for s in args.method)
    order = [m for m in names if m in methods] + [m for m in methods if m not in names]
    rows = sheet_frames(frames, args)
    if not rows:
        print("no frames to sheet")
        return
    sheetdir = outdir / "sheets"
    sheetdir.mkdir(exist_ok=True)
    n_pages = (len(rows) + args.per_page - 1) // args.per_page
    for page in range(n_pages):
        chunk = rows[page * args.per_page:(page + 1) * args.per_page]
        draw_page(chunk, methods, order, names, args).save(sheetdir / f"page_{page + 1:02d}.jpg", quality=88)
    print(f"wrote {n_pages} contact sheet(s) covering {len(rows)} frame(s) -> {sheetdir}")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--per-image", required=True)
    ap.add_argument("--pair", nargs=2, required=True, metavar=("A", "B"))
    ap.add_argument("--method", action="append", default=[], metavar="NAME=DIR",
                    help="repeatable; overlay directories for the contact sheets (omit to skip them)")
    ap.add_argument("--images-root", default=None, help="original frames; lists then hold their paths")
    ap.add_argument("--min-coverage", type=float, default=0.5,
                    help="percent of the frame a mask must reach to count as finding canopy")
    ap.add_argument("--agree-iou", type=float, default=0.4, help="IoU at or above which a pair agrees")
    ap.add_argument("--per-page", type=int, default=6)
    ap.add_argument("--cell", type=int, default=300)
    ap.add_argument("--only", nargs="*", default=None, help="only sheet these classes")
    ap.add_argument("--include-empty", action="store_true", help="also sheet both_empty frames")
    ap.add_argument("--max-sheet-frames", type=int, default=120)
    ap.add_argument("--problem-classes", nargs="+", default=None, metavar="CLASS",
                    help="classes written to problem_frames.txt (default: both one-sided classes + disagree)")
    ap.add_argument("--control-set", type=int, default=5, metavar="N", help="frames in frames_control.txt; 0 skips")
    ap.add_argument("--control-min-iou", type=float, default=0.5,
                    help="minimum IoU on every method pair for a control frame")
    ap.add_argument("--out-dir", default="results/audit_site")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    names = (args.pair[0], args.pair[1])
    rows, all_pairs, all_cov = read_csv(args.per_image, *names)
    if not rows:
        raise SystemExit(f"No rows for pair {names[0]}/{names[1]} in {args.per_image}")
    frames: List[Frame] = [(img, iou, ca, cb, classify(iou, ca, cb, names, args.min_coverage, args.agree_iou))
                           for img, iou, ca, cb in rows]
    outdir = Path(args.out_dir)
    outdir.mkdir(parents=True, exist_ok=True)
    write_census(outdir, frames, names, args.min_coverage, args.agree_iou)
    write_class_lists(outdir, frames, names, args)
    if args.control_set:
        write_control(outdir, all_pairs, all_cov, args)
    if args.method:
        write_sheets(outdir, frames, names, args)
    print(f"wrote {outdir / 'audit.csv'}, {outdir / 'census.txt'}")


if __name__ == "__main__":
    main()
