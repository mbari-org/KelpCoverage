#!/usr/bin/env python3
"""Run Habitat-Mapper (formerly Kelp-O-Matic) over UAV frames.

Habitat-Mapper lives in its own environment and reads GeoTIFF:

    hab segment kelp-rgb input.tif output.tif

This wrapper converts each JPEG to TIFF, calls `hab` (through `conda run -n
<env>` when --env is given), and writes <stem>.png (kelp = 255) and
<stem>_overlay.jpg into --output-dir, the form agreement_matrix.py and
method_strips.py read. kelp-rgb emits classes {0, 2}; any non-zero class counts
as kelp unless --kelp-classes names them.

  python paper/scripts/run_habitat_mapper.py --env hab \\
      --image-dir images/trinity-2/20250319T181643 --output-dir kom_masks_site
"""

import argparse
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from PIL import Image

import common


def to_tiff(src: Path, dst: Path, use_gdal: bool) -> Path:
    if dst.exists():
        return dst
    if use_gdal:
        subprocess.run(["gdal_translate", "-of", "GTiff", str(src), str(dst)], check=True)
    else:
        Image.open(src).convert("RGB").save(dst, format="TIFF")
    return dst


def hab_cmd(env: Optional[str], args: List[str]) -> List[str]:
    return ["conda", "run", "--no-capture-output", "-n", env, *args] if env else args


def write_outputs(frame: Path, kelp: np.ndarray, outdir: Path, overlay: bool) -> None:
    Image.fromarray((kelp * 255).astype(np.uint8)).save(outdir / f"{frame.stem}.png")
    if not overlay:
        return
    rgb = np.array(Image.open(frame).convert("RGB"))
    if rgb.shape[:2] != kelp.shape:
        print(f"    !! size mismatch {rgb.shape[:2]} vs {kelp.shape}; no overlay")
        return
    common.save_red_overlay(rgb, ~kelp, outdir / f"{frame.stem}_overlay.jpg")


def segment(frame: Path, args: argparse.Namespace, workdir: Path) -> Optional[np.ndarray]:
    """Run hab on one frame; returns the class map, or None if it failed."""
    tif_in = to_tiff(frame, workdir / f"{frame.stem}.tif", args.gdal)
    tif_out = workdir / f"{frame.stem}_mask.tif"
    cmd = hab_cmd(args.env, ["hab", "segment", args.model, str(tif_in), str(tif_out)])
    print("    +", " ".join(cmd))
    r = subprocess.run(cmd, check=False)
    classes = None
    if r.returncode != 0 or not tif_out.exists():
        print(f"    !! hab failed ({r.returncode}); skipping")
    else:
        classes = np.array(Image.open(tif_out))
        classes = classes[..., 0] if classes.ndim == 3 else classes
    if not args.keep_tif:
        tif_in.unlink(missing_ok=True)
        tif_out.unlink(missing_ok=True)
    return classes


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--images", nargs="*", default=[], help="input JPEG paths")
    ap.add_argument("--image-dir", default=None, help="process every .JPG here")
    ap.add_argument("--env", default=None, help="conda env containing `hab` (omit if it is on PATH)")
    ap.add_argument("--output-dir", default="kom_masks")
    ap.add_argument("--work-dir", default="kom_work", help="holds the TIFF conversions")
    ap.add_argument("--model", default="kelp-rgb")
    ap.add_argument("--gdal", action="store_true", help="convert with gdal_translate instead of Pillow")
    ap.add_argument("--keep-tif", action="store_true", help="keep the (large) intermediate TIFFs")
    ap.add_argument("--kelp-classes", nargs="+", type=int, default=None, help="class ids counted as kelp")
    ap.add_argument("--no-overlay", action="store_true")
    args = ap.parse_args()

    frames = common.list_frames(args.image_dir, args.images)
    if not frames:
        sys.exit("No input images found.")
    if not args.env and not shutil.which("hab"):
        sys.exit("`hab` is not on PATH and no --env was given.")
    outdir, workdir = Path(args.output_dir), Path(args.work_dir)
    outdir.mkdir(parents=True, exist_ok=True)
    workdir.mkdir(parents=True, exist_ok=True)

    results: Dict[str, float] = {}
    for frame in frames:
        print(f"[{frame.stem}]")
        classes = segment(frame, args, workdir)
        if classes is None:
            continue
        kelp = np.isin(classes, args.kelp_classes) if args.kelp_classes else classes > 0
        breakdown = {int(c): round(float((classes == c).mean() * 100), 3) for c in np.unique(classes)}
        results[frame.stem] = float(kelp.mean() * 100)
        print(f"    per-class coverage % : {breakdown}\n    kelp coverage        : {results[frame.stem]:.3f}%")
        write_outputs(frame, kelp, outdir, not args.no_overlay)
    for stem, pct in results.items():
        print(f"  {pct:7.3f}%   {stem}")


if __name__ == "__main__":
    main()
