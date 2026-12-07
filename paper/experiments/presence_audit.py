#!/usr/bin/env python3
"""Frame-level presence/absence audit: a person judges each frame, every method is scored.

The reference is one human call per frame (is there canopy in it?); the script
reads each method's mask and derives the confusion matrix itself, so the
scorer never sees an overlay first.

The sample is drawn from every frame where at least one method found canopy,
plus a slice of frames where none did: without those a canopy every method
missed could never appear. Sampling is seeded so the sheet is reproducible.

  template  pick the frames and write a sheet with a blank has_kelp column
  compute   read the filled sheet and score each method (needs the masks, or
            --coverage with a per-frame coverage CSV)

  python paper/experiments/presence_audit.py template \\
      --per-image paper/data/agreement_per_image.csv \\
      --sample 30 --include-empty 10 --seed 0 --out presence_sheet.csv

  python paper/experiments/presence_audit.py compute --sheet paper/experiments/data/presence_sheet.csv \\
      --coverage paper/experiments/data/survey_coverage.csv --out results/presence_audit
"""

import argparse
import csv
import math
import random
import sys
from pathlib import Path
from typing import Dict, List, Optional, Set

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import common  # noqa: E402

TRUE_WORDS = ("y", "yes", "1", "true")
FALSE_WORDS = ("n", "no", "0", "false")


def cmd_template(args: argparse.Namespace) -> None:
    detected: Set[str] = set()
    empty: Set[str] = set()
    with open(args.per_image, newline="") as f:
        for r in csv.DictReader(f):
            try:
                iou = float(r["iou"])
            except (KeyError, ValueError):
                iou = float("nan")
            # NaN IoU: the pixel union was empty, so neither method of that pair found anything.
            (empty if math.isnan(iou) else detected).add(r["image"])
    empty -= detected
    rng = random.Random(args.seed)
    pick = sorted(rng.sample(sorted(detected), min(args.sample, len(detected))))
    pick_e = sorted(rng.sample(sorted(empty), min(args.include_empty, len(empty))))
    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image", "has_kelp", "stratum", "notes"])
        w.writerows([s, "", "detected_by_some", ""] for s in pick)
        w.writerows([s, "", "detected_by_none", ""] for s in pick_e)
    print(f"Wrote {args.out}: {len(pick)} of {len(detected)} frames some method detected, "
          f"{len(pick_e)} of {len(empty)} that none did (seed={args.seed}).")
    print("Open each frame and put y or n in has_kelp. Judge the frame itself, not an overlay; "
          "blank rows are skipped, not counted as 'no'.")


def read_truth(sheet: str) -> Dict[str, bool]:
    truth: Dict[str, bool] = {}
    with open(sheet, newline="") as f:
        for r in csv.DictReader(f):
            v = (r.get("has_kelp") or "").strip().lower()
            if v in TRUE_WORDS + FALSE_WORDS:
                truth[r["image"]] = v in TRUE_WORDS
    return truth


def coverage_lookup(args: argparse.Namespace, stems: Set[str]) -> Dict[str, Dict[str, float]]:
    """{method: {stem: coverage %}} for the scored stems, from a coverage CSV or from the masks."""
    out: Dict[str, Dict[str, float]] = {}
    if args.coverage:
        with open(args.coverage, newline="") as f:
            for r in csv.DictReader(f):
                out.setdefault(r["method"], {})[r["image"]] = float(r["coverage_pct"])
        keep = [common.split_spec(s)[0] for s in args.method] if args.method else list(out)
        return {m: out[m] for m in keep if m in out}
    for spec in args.method:
        name, idx = common.index_masks(spec)
        out[name] = {stem: common.coverage_pct(p) for stem, p in idx.items() if stem in stems}
    return out


def ratio(num: float, den: float) -> float:
    return num / den if den else float("nan")


def score(truth: Dict[str, bool], cov: Dict[str, float], mc: float) -> Optional[List]:
    """[tp, fp, fn, tn, precision, recall, f1, specificity], or None if no frame was found."""
    cells = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
    for stem, has in truth.items():
        if stem not in cov:
            continue
        said = cov[stem] > mc
        cells[("t" if has == said else "f") + ("p" if said else "n")] += 1
    if not sum(cells.values()):
        return None
    tp, fp, fn, tn = cells["tp"], cells["fp"], cells["fn"], cells["tn"]
    p, r = ratio(tp, tp + fp), ratio(tp, tp + fn)
    f1 = 2 * p * r / (p + r) if not (math.isnan(p) or math.isnan(r)) and p + r else float("nan")
    return [tp, fp, fn, tn, p, r, f1, ratio(tn, tn + fp)]


def cmd_compute(args: argparse.Namespace) -> None:
    truth = read_truth(args.sheet)
    if not truth:
        sys.exit("No scored rows: fill has_kelp with y or n first.")
    print(f"\n{len(truth)} scored frame(s): {sum(truth.values())} with canopy, "
          f"{len(truth) - sum(truth.values())} without\n")
    rows = []
    for name, cov in coverage_lookup(args, set(truth)).items():
        s = score(truth, cov, args.min_coverage)
        if s is None:
            print(f"  ! {name}: no coverage for any scored frame")
            continue
        rows.append([name, *s])
    print(f"{'method':<10} {'TP':>4} {'FP':>4} {'FN':>4} {'TN':>4}  {'precision':>9} {'recall':>7} {'F1':>6} "
          f"{'specificity':>11}")
    for n, tp, fp, fn, tn, p, r, f1, sp in rows:
        print(f"{n:<10} {tp:>4} {fp:>4} {fn:>4} {tn:>4}  {p:>9.3f} {r:>7.3f} {f1:>6.3f} {sp:>11.3f}")
    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)
    with open(outdir / "presence_audit.csv", "w", newline="") as f, \
            open(outdir / "presence_audit_table.tex", "w") as t:
        w = csv.writer(f)
        w.writerow(["method", "tp", "fp", "fn", "tn", "precision", "recall", "f1", "specificity"])
        t.write("% method & TP & FP & FN & TN & precision & recall & F1\\\\\n")
        for n, tp, fp, fn, tn, p, r, f1, sp in rows:
            w.writerow([n, tp, fp, fn, tn, f"{p:.4f}", f"{r:.4f}", f"{f1:.4f}", f"{sp:.4f}"])
            t.write(f"{n} & {tp} & {fp} & {fn} & {tn} & {p:.2f} & {r:.2f} & {f1:.2f}\\\\\n")
    print(f"\nwrote {outdir}/presence_audit.csv and presence_audit_table.tex")
    print("This is frame-level presence/absence: it scores which frames a method flags, not how well it "
          "delineates canopy. The counts are unweighted, so they describe the sample, not the survey.")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("template")
    t.add_argument("--per-image", required=True, help="agreement_per_image.csv; defines the population")
    t.add_argument("--sample", type=int, default=30, help="frames drawn from those some method detected")
    t.add_argument("--include-empty", type=int, default=10, help="frames drawn from those no method detected")
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--out", default="presence_sheet.csv")
    c = sub.add_parser("compute")
    c.add_argument("--sheet", required=True)
    c.add_argument("--method", action="append", default=[], metavar="NAME=DIR",
                   help="repeatable; mask directory per method (or, with --coverage, the methods to keep)")
    c.add_argument("--coverage", default=None, metavar="CSV",
                   help="per-frame coverage (columns method,image,coverage_pct) instead of reading masks")
    c.add_argument("--min-coverage", type=float, default=0.0,
                   help="percent of the frame a mask must exceed to count as 'canopy present'")
    c.add_argument("--out", default="results/presence_audit")
    args = ap.parse_args()
    if args.cmd == "compute" and not (args.method or args.coverage):
        sys.exit("compute needs --method NAME=DIR or --coverage CSV")
    {"template": cmd_template, "compute": cmd_compute}[args.cmd](args)


if __name__ == "__main__":
    main()
