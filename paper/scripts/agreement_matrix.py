#!/usr/bin/env python3
"""Pairwise agreement between segmentation methods (no ground truth required).

None of the methods is ground truth, so this measures AGREEMENT, not accuracy.
The paper's claim is that zero-shot SAM3 agrees with the supervised
Habitat-Mapper at least as well as the seed-point baseline does; that holds even
though Habitat-Mapper is itself imperfect, because both are compared with the
same reference.

Every frame of every pair falls in one stratum:

  both_empty    neither method finds canopy. IoU is 0/0, so the frame is
                counted, never averaged.
  one_empty     exactly one finds canopy. IoU is a real 0.0, maximal
                disagreement, and stays in the mean.
  both_present  both find canopy; IoU measures placement.

IoU(scored) averages every frame with a defined IoU (one_empty + both_present)
and is the headline number. IoU(both_present) measures placement once both
methods detect canopy; quote it only beside the scored mean.

  # from the masks (writes agreement_per_image.csv as well)
  python paper/scripts/agreement_matrix.py \\
      --method sam3=results/site_20250319/sam3 \\
      --method sahisam=results/site_20250319/sahisam \\
      --method hab=kom_masks_site \\
      --output-dir results/agreement_site

  # from the committed per-image CSV, no masks needed
  python paper/scripts/agreement_matrix.py \\
      --per-image paper/data/agreement_per_image.csv --output-dir results/agreement_site

Masks are white (non-zero) on kelp, which is what run_all_methods.py and
run_habitat_mapper.py write; --invert NAME flips a water-positive method.
"""

import argparse
import csv
import itertools
import math
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

import common

PER_IMAGE_FIELDS = ["image", "method_a", "method_b", "iou", "dice", "coverage_a_pct", "coverage_b_pct",
                    "coverage_diff_pct", "stratum", "pixels_a", "pixels_b", "pixels_total"]
SUMMARY_FIELDS = ["method_a", "method_b", "n_frames", "n_both_empty", "n_one_empty", "n_both_present",
                  "n_scored", "mean_iou", "std_iou", "mean_iou_both_present", "mean_dice", "mean_coverage_diff_pct"]

# (iou, dice, |coverage difference|, stratum) for one frame of one pair
Score = Tuple[float, float, float, str]


def stratum_of(pixels_a: int, pixels_b: int) -> str:
    if pixels_a == 0 and pixels_b == 0:
        return "both_empty"
    if pixels_a == 0 or pixels_b == 0:
        return "one_empty"
    return "both_present"


def pair_row(stem: str, a: str, b: str, ma: np.ndarray, mb: np.ndarray) -> List[str]:
    """One per-image CSV row. Coverage at six decimals plus raw pixel counts, so a
    tiny one-sided mask can never round to the same row as an empty frame."""
    inter, union = int((ma & mb).sum()), int((ma | mb).sum())
    pa, pb, total = int(ma.sum()), int(mb.sum()), int(ma.size)
    iou = inter / union if union else float("nan")
    dice = 2 * inter / (pa + pb) if pa + pb else float("nan")
    ca, cb = pa / total * 100, pb / total * 100
    return [stem, a, b, f"{iou:.4f}", f"{dice:.4f}", f"{ca:.6f}", f"{cb:.6f}", f"{abs(ca - cb):.6f}",
            stratum_of(pa, pb), str(pa), str(pb), str(total)]


def rows_from_masks(specs: List[str], invert: List[str]) -> List[List[str]]:
    methods = dict(common.index_masks(s) for s in specs)
    for name, files in methods.items():
        print(f"{name:>10s}: {len(files)} mask(s)")
    if len(methods) < 2:
        raise SystemExit("Need at least two --method entries.")
    shared = set.intersection(*(set(f) for f in methods.values()))
    if not shared:
        raise SystemExit("No frames common to all methods.")
    print(f"\n{len(shared)} frame(s) common to all methods\n")

    rows = []
    for stem in sorted(shared):
        masks = {n: common.read_mask(files[stem]) for n, files in methods.items()}
        masks = {n: ~m if n in invert else m for n, m in masks.items()}
        if len({m.shape for m in masks.values()}) > 1:
            print(f"skip {stem}: mask shapes differ")
            continue
        for a, b in itertools.combinations(sorted(masks), 2):
            rows.append(pair_row(stem, a, b, masks[a], masks[b]))
    return rows


def rows_from_csv(path: str) -> List[List[str]]:
    """Missing pixel-count columns read as empty strings."""
    with open(path, newline="") as f:
        return [[r.get(k, "") for k in PER_IMAGE_FIELDS] for r in csv.DictReader(f)]


def summarise(rows: List[List[str]]) -> Dict[Tuple[str, str], List[Score]]:
    agg: Dict[Tuple[str, str], List[Score]] = defaultdict(list)
    for r in rows:
        agg[(r[1], r[2])].append((float(r[3]), float(r[4]), float(r[7]), r[8]))
    return agg


def _mean(xs: List[float]) -> float:
    return float(np.mean(xs)) if xs else float("nan")


def summary_stats(vals: List[Score]) -> Tuple[List[int], List[float]]:
    """Counts (frames, both_empty, one_empty, both_present, scored) and full-precision
    means (IoU scored, its std, IoU both_present, Dice, |coverage difference|)."""
    ious = [v[0] for v in vals if not math.isnan(v[0])]
    ious_bp = [v[0] for v in vals if v[3] == "both_present" and not math.isnan(v[0])]
    dices = [v[1] for v in vals if not math.isnan(v[1])]
    counts = [len(vals)] + [sum(1 for v in vals if v[3] == s) for s in ("both_empty", "one_empty", "both_present")]
    std = float(np.std(ious)) if ious else float("nan")
    return counts + [len(ious)], [_mean(ious), std, _mean(ious_bp), _mean(dices), _mean([v[2] for v in vals])]


def write_outputs(outdir: Path, rows: List[List[str]], write_per_image: bool) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    if write_per_image:
        with open(outdir / "agreement_per_image.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(PER_IMAGE_FIELDS)
            w.writerows(rows)
    print("-- mean agreement --")
    with open(outdir / "agreement_summary.csv", "w", newline="") as f, \
            open(outdir / "agreement_table.tex", "w") as t:
        w = csv.writer(f)
        w.writerow(SUMMARY_FIELDS)
        t.write("% method A & method B & n & IoU (scored) & IoU (both present) & Dice & |Dcoverage| (%)\\\\\n")
        for (a, b), vals in sorted(summarise(rows).items()):
            n, (mi, si, mbp, md, mdiff) = summary_stats(vals)
            w.writerow([a, b, *n, *(f"{x:.4f}" for x in (mi, si, mbp, md, mdiff))])
            t.write(f"{a} & {b} & {n[4]} & {mi:.3f}$\\pm${si:.3f} & {mbp:.3f} & {md:.3f} & {mdiff:.2f}\\\\\n")
            print(f"  {a:>8s} vs {b:<8s} frames={n[0]} scored={n[4]} "
                  f"[both_empty={n[1]} one_empty={n[2]} both_present={n[3]}]")
            print(f"           IoU(scored)={mi:.3f}+/-{si:.3f}  IoU(both_present)={mbp:.3f}  Dice={md:.3f}  "
                  f"|dcov|={mdiff:.2f}%")
    print(f"\nwrote {outdir}/agreement_summary.csv and agreement_table.tex"
          + (" and agreement_per_image.csv" if write_per_image else ""))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--method", action="append", metavar="NAME=DIR", help="repeatable; directory of masks")
    src.add_argument("--per-image", metavar="CSV", help="recompute the summary from an agreement_per_image.csv")
    ap.add_argument("--invert", nargs="*", default=[], help="method names whose masks are water-positive")
    ap.add_argument("--output-dir", default="results/agreement_site")
    args = ap.parse_args()

    rows = rows_from_csv(args.per_image) if args.per_image else rows_from_masks(args.method, args.invert)
    write_outputs(Path(args.output_dir), rows, write_per_image=not args.per_image)
    print("Report these as agreement between methods, not accuracy: none of them is ground truth.")


if __name__ == "__main__":
    main()
