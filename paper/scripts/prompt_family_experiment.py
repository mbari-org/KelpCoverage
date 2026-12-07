#!/usr/bin/env python3
"""Controlled prompt-vocabulary experiment (paper Table V and Fig. 5).

For each target, run a fixed set of prompt families (common name, generic
class, scientific name, morphological description, plural) on the same
frames, and report detection, mask area and stability across frames.

  python paper/scripts/prompt_family_experiment.py \\
      --config paper/data/prompt_families_species.json \\
      --threshold 0.2 --min-area-pct 0.01 --output-dir results/prompt_families_species

Writes in --output-dir:
  prompt_family_results.csv   per (target, family, frame): detected, mask area %, runtime
  prompt_family_summary.csv   per (target, family): detection rate, mean / std area
  prompt_family_verdicts.csv  blank verdict sheet (full / partial / none), filled by eye
  prompt_family_table.tex     the paper table, '?' until the verdicts are filled
  overlays/<target>/          scoring view: matplotlib overlay with the prompt and area in the title
  masks/<target>/             the target mask (255 = target)
  overlays_clean/<target>/    figure panel: mask in red over the frame, no title or legend

A non-empty mask can still miss the animal, so the table is built from the
verdicts, not from the detection flag. After filling the verdict column:

  python paper/scripts/prompt_family_experiment.py --config ... --output-dir ... --rebuild-table

Verdicts: full = every instance of the target and nothing else; partial = some
instances, or the target plus non-target structure; none = no instance.

Areas come from tiles merged with "OR" in water space, which under-reports a
foreground prompt along tile seams (see common.run_sam3_text), so they are a
detection signal, not a coverage estimate.
"""

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

import common

FAMILY_ORDER = ["common", "generic", "scientific", "morphological", "contextual", "plural"]
VERDICT_COL = {"full": 0, "partial": 1, "none": 2}
SUMMARY_FIELDS = ["target", "family", "prompt", "n_images", "detection_rate", "area_mean_pct", "area_std_pct"]


def write_verdict_template(path: Path, summary: List[List[str]]) -> None:
    """Blank sheet; only an empty mask is decidable without looking, so those are pre-filled 'none'."""
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["target", "family", "prompt", "cov_pct", "verdict"])
        for target, family, prompt, _n, rate, mean, _std in summary:
            w.writerow([target, family, prompt, mean, "none" if float(rate) == 0.0 else ""])


def write_paper_table(path: Path, cfg: Dict[str, Any], summary: List[List[str]],
                      verdicts: Dict[Tuple[str, str], str]) -> None:
    """Table body: one block per target, a mark in the All / Some / None column per family."""
    prompts = {(r[0], r[1]): r[2] for r in summary}
    with open(path, "w") as t:
        t.write("% Requires \\newcommand{\\hit}{$\\times$} in the preamble.\n"
                "% Columns: Family & Example prompt & All & Some & None\n"
                "% Header:  & & \\multicolumn{3}{c@{}}{Target segmented} \\\\\n"
                "%          \\cmidrule(l){3-5}\n"
                "%          Family & Example prompt & All & Some & None \\\\\n")
        for target, spec in cfg["targets"].items():
            t.write(f"\\multicolumn{{5}}{{@{{}}l}}{{{spec.get('label', target)}}}\\\\\n")
            for family in (f for f in FAMILY_ORDER if (target, f) in prompts):
                v = verdicts.get((target, family), "")
                cells = ["", "", ""] if v in VERDICT_COL else ["?", "?", "?"]
                if v in VERDICT_COL:
                    cells[VERDICT_COL[v]] = "\\hit"
                p = prompts[(target, family)]
                p = f"\\textit{{{p}}}" if family == "scientific" else p
                t.write(f"{family.capitalize()} & ``{p}'' & " + " & ".join(f"{c:5s}" for c in cells) + "\\\\\n")
            t.write("\\addlinespace[2pt]\n")


def rebuild_table(cfg: Dict[str, Any], out: Path) -> None:
    sm, vd = out / "prompt_family_summary.csv", out / "prompt_family_verdicts.csv"
    if not sm.exists() or not vd.exists():
        sys.exit(f"need {sm} and a filled {vd}; run the sweep first.")
    with open(sm, newline="") as f:
        summary = list(csv.reader(f))[1:]
    verdicts, blank = {}, []
    with open(vd, newline="") as f:
        for r in csv.DictReader(f):
            v = (r.get("verdict") or "").strip().lower()
            if v in VERDICT_COL:
                verdicts[(r["target"], r["family"])] = v
            else:
                blank.append(f"{r['target']}/{r['family']}")
    if blank:
        print(f"  ! {len(blank)} row(s) have no verdict and print as '?': {', '.join(blank)}")
    write_paper_table(out / "prompt_family_table.tex", cfg, summary, verdicts)
    print(f"wrote {out / 'prompt_family_table.tex'}")


def scoring_overlay(image: np.ndarray, water: np.ndarray, prompt: str, title: str, path: Path) -> None:
    """The pipeline's overlay with the prompt and area in the title: the view the verdicts are made from."""
    from kelp_coverage.models.sam3_masks import WATER_PROMPTS
    from kelp_coverage.viz.overlay import save_overlay

    label = "Kelp" if prompt.lower().strip() in WATER_PROMPTS else prompt.title()
    save_overlay(image, water, title, str(path), label=label)


def run_target(model: Any, target: str, spec: Dict[str, Any], args: argparse.Namespace, device: str,
               rows: List[List[str]]) -> None:
    from clean_overlays import overlay, rgb

    out = Path(args.output_dir)
    dirs = {k: out / k / target for k in ("overlays", "masks", "overlays_clean")}
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    for family, prompt in spec["prompts"].items():
        common.set_sam3_prompt(model, prompt, args.threshold)
        for image_path in spec["images"]:
            name = Path(image_path).stem
            t0 = time.time()
            image, water, area = common.run_sam3_text(image_path, model, device, args.slice_size, args.slice_overlap,
                                                      "OR")
            runtime = time.time() - t0
            detected = area >= args.min_area_pct
            scoring_overlay(image, water, prompt, f"{target} - {family}: \u201c{prompt}\u201d  ({area:.2f}%)",
                            dirs["overlays"] / f"{family}_{name}.jpg")
            common.save_kelp_mask(water, dirs["masks"] / f"{family}_{name}.png")
            overlay(image, ~water, rgb(args.overlay_color), args.overlay_alpha, args.overlay_outline).save(
                dirs["overlays_clean"] / f"{family}_{name}.jpg", quality=95)
            rows.append([target, family, prompt, name, str(int(detected)), f"{area:.4f}", f"{runtime:.1f}"])
            print(f"[{target:>10s}] {family:<14s} {name}: area={area:.3f}%  detected={detected}  {runtime:.1f}s")
            common.flush_gpu()


def summarise(rows: List[List[str]]) -> List[List[str]]:
    groups: Dict[Tuple[str, str, str], List[Tuple[int, float]]] = {}
    for target, family, prompt, _name, det, area, _rt in rows:
        groups.setdefault((target, family, prompt), []).append((int(det), float(area)))
    out = []
    for (target, family, prompt), vals in sorted(groups.items()):
        areas = [a for _, a in vals]
        out.append([target, family, prompt, str(len(vals)), f"{sum(d for d, _ in vals) / len(vals):.2f}",
                    f"{float(np.mean(areas)):.3f}", f"{float(np.std(areas)):.3f}"])
    return out


def write_csv(path: Path, header: List[str], rows: List[List[str]]) -> None:
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True, help="JSON: targets -> images and per-family prompts")
    ap.add_argument("--checkpoint", default="facebook/sam3")
    ap.add_argument("--output-dir", default="results/prompt_families")
    ap.add_argument("--threshold", type=float, default=0.2, help="SAM3 confidence threshold")
    ap.add_argument("--slice-size", type=int, default=1024)
    ap.add_argument("--slice-overlap", type=float, default=0.2)
    ap.add_argument("--min-area-pct", type=float, default=0.01, help="mask area (%% of frame) that counts as detected")
    ap.add_argument("--overlay-color", default="red", help="fill colour of the overlays_clean panels")
    ap.add_argument("--overlay-alpha", type=float, default=0.45)
    ap.add_argument("--overlay-outline", type=int, default=3, metavar="PX", help="solid ring around each region")
    ap.add_argument("--rebuild-table", action="store_true",
                    help="no sweep: rebuild the table from the summary and the filled verdicts")
    args = ap.parse_args()

    cfg = json.loads(Path(args.config).read_text())
    out = Path(args.output_dir)
    if args.rebuild_table:
        rebuild_table(cfg, out)
        return
    out.mkdir(parents=True, exist_ok=True)
    device = common.device_name()
    first = next(iter(cfg["targets"].values()))
    model = common.load_sam3(args.checkpoint, device, next(iter(first["prompts"].values())), args.threshold)
    rows: List[List[str]] = []
    for target, spec in cfg["targets"].items():
        run_target(model, target, spec, args, device, rows)
    write_csv(out / "prompt_family_results.csv",
              ["target", "family", "prompt", "image", "detected", "mask_area_pct", "runtime_s"], rows)
    summary = summarise(rows)
    write_csv(out / "prompt_family_summary.csv", SUMMARY_FIELDS, summary)
    write_verdict_template(out / "prompt_family_verdicts.csv", summary)
    write_paper_table(out / "prompt_family_table.tex", cfg, summary, {})
    print(f"\nWrote results, summary and table to {out}. Fill the verdict column of "
          f"{out / 'prompt_family_verdicts.csv'} from the overlays, then re-run with --rebuild-table.")


if __name__ == "__main__":
    main()
