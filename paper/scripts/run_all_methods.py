#!/usr/bin/env python3
"""Run SAM3 (text) and the seed-point MobileSAM baseline over a folder of frames.

Writes <stem>_kelp_mask.png (kelp = 255) and <stem>_overlay.jpg per frame under
<output-dir>/<method>/, plus coverage_summary.json. Those directories are what
agreement_matrix.py and method_strips.py read.

  # the 476-frame survey, as run for the paper
  python paper/scripts/run_all_methods.py \\
      --image-dir images/trinity-2/20250319T181643 \\
      --methods sam3 sahisam --text-prompt "giant kelp" --threshold 0.2 \\
      --output-dir results/site_20250319

  # one frame, to compare with its coverage in paper/data/agreement_per_image.csv
  python paper/scripts/run_all_methods.py --methods sam3 \\
      --images images/trinity-2/20250319T181643/trinity-2_20250319T181643_Seymour_DSC02341.JPG

Method names: `sam3` is the zero-shot text run; `sahisam` is the seed-point
baseline (colour-seeded MobileSAM, hierarchical 1024 + 4096 px passes). The
names are the ones used in paper/data/agreement_per_image.csv.

The seed-point baseline is calibrated per site: frames are grouped by flight
(`trinity-2_<timestamp>`) and each group uses its water colour from
--pixel-csv, or one computed from its own frames when the CSV has no row.

Each method runs in its own subprocess. A CUDA out-of-memory error on an 8 GB
card can leave the allocator unusable, so a clean process per model is the
reliable way to run both back to back.
"""

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

import common


def isolate(args: argparse.Namespace) -> int:
    """Re-run this script once per method; returns the last non-zero exit code."""
    base = [sys.executable, str(Path(__file__).resolve())]
    for p in args.images:
        base += ["--images", p]
    if args.image_dir:
        base += ["--image-dir", args.image_dir]
    base += ["--threshold", str(args.threshold), "--checkpoint", args.checkpoint,
             "--mobile-sam-checkpoint", args.mobile_sam_checkpoint, "--slice-size", str(args.slice_size),
             "--slice-overlap", str(args.slice_overlap), "--output-dir", args.output_dir,
             "--pixel-csv", args.pixel_csv, "--gpu-batch-size", str(args.gpu_batch_size),
             "--coarse-slice-size", str(args.coarse_slice_size)]
    if args.limit:
        base += ["--limit", str(args.limit)]
    rc = 0
    for m in args.methods:
        cmd = base + ["--methods", m] + (["--text-prompt", *args.text_prompt] if m == "sam3" else [])
        print(f"\n=== isolated run: {m} ===", flush=True)
        r = subprocess.run(cmd, check=False)
        if r.returncode != 0:
            print(f"!! {m} exited {r.returncode}")
            rc = r.returncode
    return rc


def run_sam3(args: argparse.Namespace, images: List[Path], outroot: Path, device: str) -> List[Dict[str, Any]]:
    """One output directory per prompt: sam3/ for a single prompt, sam3_<prompt>/ for several."""
    model = common.load_sam3(args.checkpoint, device, args.text_prompt[0], args.threshold)
    summary = []
    for prompt in args.text_prompt:
        tag = "sam3" if len(args.text_prompt) == 1 else f"sam3_{common.slug(prompt)}"
        out = outroot / tag
        out.mkdir(parents=True, exist_ok=True)
        common.set_sam3_prompt(model, prompt, args.threshold)
        merge = common.foreground_merge(prompt)
        print(f"-- SAM3  prompt={prompt!r}  threshold={args.threshold}  merge={merge} -> {out}")
        for p in images:
            t0 = time.time()
            image, water, cov = common.run_sam3_text(str(p), model, device, args.slice_size, args.slice_overlap,
                                                     merge)
            common.save_kelp_mask(water, out / f"{p.stem}_kelp_mask.png")
            common.save_red_overlay(image, water, out / f"{p.stem}_overlay.jpg")
            summary.append({"method": tag, "image": p.stem, "prompt": prompt, "threshold": args.threshold,
                            "coverage_pct": round(float(cov), 4)})
            print(f"   {p.stem[:52]:<54s} {cov:6.3f}%  {time.time() - t0:.0f}s")
            common.flush_gpu()
    return summary


def site_water_colours(groups: Dict[str, List[Path]], pixel_csv: str) -> Dict[str, Any]:
    """OpenCV-LAB water colour per site: from the calibration CSV, else from the site's frames."""
    from kelp_coverage.io.pixel_analysis import find_representative_lab_color
    from kelp_coverage.io.pixel_values import load_pixel_values

    known = load_pixel_values(pixel_csv) if Path(pixel_csv).exists() else {}
    colours: Dict[str, Any] = {}
    for site, paths in groups.items():
        if site in known:
            colours[site], src = known[site], "csv"
        else:
            with tempfile.TemporaryDirectory() as td:
                for p in paths:
                    try:
                        Path(td, p.name).symlink_to(p.resolve())
                    except OSError:
                        shutil.copy2(p, Path(td, p.name))
                colours[site], src = find_representative_lab_color(td), "computed"
        print(f"   {site}: LAB={colours[site]} [{src}]  ({len(paths)} frame(s))")
    return colours


def run_seed_point(args: argparse.Namespace, images: List[Path], outroot: Path,
                   device: str) -> List[Dict[str, Any]]:
    from kelp_coverage.core.color import convert_opencv_lab
    from kelp_coverage.io.pixel_analysis import extract_location
    from kelp_coverage.models.loader import load_model

    groups: Dict[str, List[Path]] = {}
    for p in images:
        groups.setdefault(extract_location(p.name) or "unknown", []).append(p)
    print(f"\n-- seed-point MobileSAM: {len(groups)} site group(s)")
    colours = site_water_colours(groups, args.pixel_csv)

    model = load_model("mobile_sam", args.mobile_sam_checkpoint, device)
    out = outroot / "sahisam"
    out.mkdir(parents=True, exist_ok=True)
    summary = []
    for site, paths in groups.items():
        if colours[site] is None:
            print(f"   !! no water colour for {site}; skipping")
            continue
        # The CSV holds OpenCV uint8 LAB; the pipeline compares in true CIELAB.
        water_lab = convert_opencv_lab(*colours[site], device=device)
        for p in paths:
            t0 = time.time()
            image, water, cov = common.run_seed_point(
                str(p), model, device, water_lab, args.slice_size, args.slice_overlap, args.gpu_batch_size,
                args.coarse_slice_size or None)
            common.save_kelp_mask(water, out / f"{p.stem}_kelp_mask.png")
            common.save_red_overlay(image, water, out / f"{p.stem}_overlay.jpg")
            summary.append({"method": "sahisam", "image": p.stem, "coverage_pct": round(float(cov), 4)})
            print(f"   {p.stem[:52]:<54s} {cov:6.3f}%  {time.time() - t0:.0f}s")
    return summary


def write_summary(outroot: Path, summary: List[Dict[str, Any]]) -> None:
    """Merge into coverage_summary.json; per-method subprocesses each add their rows."""
    path = outroot / "coverage_summary.json"
    prior = json.loads(path.read_text()) if path.exists() else []
    seen = {(r.get("method"), r.get("image")) for r in summary}
    merged = [r for r in prior if (r.get("method"), r.get("image")) not in seen] + summary
    path.write_text(json.dumps(merged, indent=2))
    print(f"\nwrote {path} ({len(summary)} new, {len(merged)} total)")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--image-dir", default=None, help="folder of frames to process")
    ap.add_argument("--images", nargs="*", default=[], help="explicit frame paths")
    ap.add_argument("--methods", nargs="+", default=["sam3", "sahisam"], choices=["sam3", "sahisam"])
    ap.add_argument("--text-prompt", nargs="+", default=["giant kelp"],
                    help="SAM3 prompt(s); one output directory per prompt")
    ap.add_argument("--threshold", type=float, default=0.2, help="SAM3 confidence threshold")
    ap.add_argument("--checkpoint", default="facebook/sam3")
    ap.add_argument("--mobile-sam-checkpoint", default="mobile_sam.pt")
    ap.add_argument("--slice-size", type=int, default=1024)
    ap.add_argument("--slice-overlap", type=float, default=0.2)
    ap.add_argument("--coarse-slice-size", type=int, default=4096,
                    help="seed-point coarse pass tile size; 0 runs the fine pass only")
    ap.add_argument("--gpu-batch-size", type=int, default=8, help="seed-point tiles encoded per GPU batch")
    ap.add_argument("--pixel-csv", default="paper/data/pixel_values.csv",
                    help="water colour per site; sites missing from it are computed from their frames")
    ap.add_argument("--output-dir", default="results/all_methods")
    ap.add_argument("--limit", type=int, default=None, help="first N frames only")
    ap.add_argument("--no-isolate", action="store_true", help="run every method in this process")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    if len(args.methods) > 1 and not args.no_isolate:
        sys.exit(isolate(args))

    images = common.list_frames(args.image_dir, args.images)[: args.limit]
    if not images:
        sys.exit("No input frames: pass --images and/or --image-dir.")
    device = common.device_name()
    print(f"{len(images)} frame(s); methods={args.methods}; device={device}\n")
    outroot = Path(args.output_dir)
    outroot.mkdir(parents=True, exist_ok=True)

    summary: List[Dict[str, Any]] = []
    if "sam3" in args.methods:
        summary += run_sam3(args, images, outroot, device)
    if "sahisam" in args.methods:
        summary += run_seed_point(args, images, outroot, device)
    write_summary(outroot, summary)


if __name__ == "__main__":
    main()
