#!/usr/bin/env python3
"""Split the frames of a method pair by outcome, from agreement_per_image.csv alone.

Reads only the CSV agreement_matrix.py writes, so it takes seconds rather than
reloading every mask. For each pair (or the one named by --pair A B) it reports:

  both_present   both methods find canopy           (case B in the paper)
  A_only/B_only  exactly one does, split by which   (case E)
  both_empty     neither does                       (case N)

and recomputes IoU(scored) and IoU(both_present) per stratum. Neither one-sided
class is an error count: without ground truth this cannot say which method is
right. They are candidate lists for review by eye.

  python paper/scripts/agreement_breakdown.py \\
      --per-image paper/data/agreement_per_image.csv \\
      --pair sam3 hab --min-coverage 0.0 --list-dir results/agreement_site/lists

--min-coverage sets what counts as finding canopy (percent of the frame a mask
must exceed); 0.0 means any pixel, 0.05 ignores bird-sized specks.
"""

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# (image, iou, coverage A %, coverage B %, coverage taken from exact pixel counts)
Row = Tuple[str, float, float, float, bool]
Classes = Dict[str, List[Tuple[str, float]]]


def mean(xs: List[float]) -> float:
    return sum(xs) / len(xs) if xs else float("nan")


def std(xs: List[float]) -> float:
    if len(xs) < 2:
        return float("nan")
    m = mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / len(xs))


def parse_row(r: Dict[str, str]) -> Optional[Row]:
    """Coverage from the pixel columns when present (exact), else the percentages."""
    try:
        ca, cb = float(r["coverage_a_pct"]), float(r["coverage_b_pct"])
    except (KeyError, ValueError):
        return None
    try:
        iou = float(r["iou"])
    except (KeyError, ValueError):
        iou = float("nan")
    try:
        total = int(r["pixels_total"])
        return r["image"], iou, 100.0 * int(r["pixels_a"]) / total, 100.0 * int(r["pixels_b"]) / total, True
    except (KeyError, ValueError, ZeroDivisionError):
        return r["image"], iou, ca, cb, False


def read_pairs(path: str, pair: Optional[List[str]]) -> Dict[Tuple[str, str], List[Row]]:
    pairs: Dict[Tuple[str, str], List[Row]] = defaultdict(list)
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            a, b = r["method_a"], r["method_b"]
            if pair and {a, b} != set(pair):
                continue
            row = parse_row(r)
            if row is not None:
                pairs[(a, b)].append(row)
    return pairs


def classify(row: Row, names: Tuple[str, str], mc: float) -> str:
    """IoU is NaN only when the pixel union is empty, so it decides both_empty;
    coverage decides the direction of a one-sided frame."""
    _img, iou, ca, cb, exact = row
    a_has, b_has = ca > mc, cb > mc
    if math.isnan(iou):
        return "both_empty"
    if a_has and b_has:
        return "both_present"
    if a_has or b_has:
        return f"{names[0] if a_has else names[1]}_only"
    if mc > 0:
        return "both_below_threshold"
    return "inconsistent" if exact else "one_sided_unresolved"


def report_pair(names: Tuple[str, str], cls: Classes, n: int, n_exact: int, mc: float) -> List[str]:
    a_only, b_only = f"{names[0]}_only", f"{names[1]}_only"
    src = ("exact pixel counts" if n_exact == n else "rounded coverage %" if n_exact == 0
           else f"pixel counts for {n_exact}/{n}, coverage % for the rest")
    print(f"\n== {names[0]} vs {names[1]} - {n} frames (canopy = coverage > {mc}%; direction from {src}) ==")
    order = ["both_present", a_only, b_only, "both_below_threshold", "one_sided_unresolved", "inconsistent",
             "both_empty"]
    for k in order:
        v = cls.get(k, [])
        if v or k in ("both_present", a_only, b_only, "both_empty"):
            print(f"  {k:<22s} {len(v):>5d}  ({100 * len(v) / n:5.1f}%)")
    if cls.get("one_sided_unresolved"):
        print(f"\n  ! {len(cls['one_sided_unresolved'])} frame(s) have pixels but both coverages read 0.000; "
              "re-run agreement_matrix.py to resolve their direction from pixel counts.")
    if cls.get("inconsistent"):
        print(f"\n  !! {len(cls['inconsistent'])} frame(s) report zero pixels but a defined IoU; inspect these.")
    na, nb = len(cls.get(a_only, [])), len(cls.get(b_only, []))
    if na + nb:
        print(f"\n  one-sided frames: {na + nb} - {na} from {names[0]}, {nb} from {names[1]}")
        print(f"  direction ratio : {na}:{nb}  ({names[0]}:{names[1]})")
    scored = [i for k, v in cls.items() if k != "both_empty" for _f, i in v if not math.isnan(i)]
    bp = [i for _f, i in cls.get("both_present", []) if not math.isnan(i)]
    print(f"\n  IoU(scored)       n={len(scored):>4d}  {mean(scored):.4f} +/- {std(scored):.4f}"
          "   [every frame with a defined IoU]")
    print(f"  IoU(both_present) n={len(bp):>4d}  {mean(bp):.4f} +/- {std(bp):.4f}   [placement only]")
    return order


def write_lists(list_dir: str, names: Tuple[str, str], cls: Classes, order: List[str]) -> None:
    d = Path(list_dir)
    d.mkdir(parents=True, exist_ok=True)
    for k in order:
        v = sorted(cls.get(k, []), key=lambda x: x[1])      # largest disagreement first
        p = d / f"frames_{names[0]}_{names[1]}_{k}.txt"
        p.write_text("".join(f"{img}\n" for img, _ in v))
        print(f"  wrote {p}  ({len(v)})")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--per-image", required=True, help="agreement_per_image.csv from agreement_matrix.py")
    ap.add_argument("--pair", nargs=2, default=None, metavar=("A", "B"), help="one method pair; default: all")
    ap.add_argument("--min-coverage", type=float, default=0.0,
                    help="percent of the frame a mask must exceed to count as finding canopy")
    ap.add_argument("--list-dir", default=None, metavar="DIR", help="write frames_<A>_<B>_<class>.txt lists")
    args = ap.parse_args()

    pairs = read_pairs(args.per_image, args.pair)
    if not pairs:
        raise SystemExit(f"No matching rows in {args.per_image}")
    for (a, b), rows in sorted(pairs.items()):
        flip = bool(args.pair) and (a, b) != tuple(args.pair)
        names = (b, a) if flip else (a, b)
        cls: Classes = defaultdict(list)
        for img, iou, ca, cb, exact in rows:
            row = (img, iou, cb, ca, exact) if flip else (img, iou, ca, cb, exact)
            cls[classify(row, names, args.min_coverage)].append((img, iou))
        order = report_pair(names, cls, len(rows), sum(1 for r in rows if r[4]), args.min_coverage)
        if args.list_dir:
            write_lists(args.list_dir, names, cls, order)
    print("\nNeither one-sided class is an error count; they are candidate lists for review by eye.")


if __name__ == "__main__":
    main()
