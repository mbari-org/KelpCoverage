#!/usr/bin/env python3
"""Text prompt alone vs text plus FSS exemplars on the same frame.

Runs SAM3 over the frame's tiles twice, once with the text prompt only and
once with the exemplar canvas (few-shot segmentation), and optionally a third
time with a mismatched canvas, e.g. seal exemplars on an otter frame, to test
whether the exemplars transfer a concept or only match appearance. Tiles are
merged as the union of detections.

  python paper/experiments/fss_text_vs_exemplar.py \\
      --image images/trinity-2/20250319T181643/trinity-2_20250319T181643_Seymour_DSC02214.JPG \\
      --stitch-json paper/data/otter_5shot/stitched.jpg.json --text-prompt otter \\
      --output-dir results/fss_ablation/DSC02214

Writes <variant>/full_mask.png (target = 255) and full_overlay.jpg,
comparison_figure.jpg (the variants side by side) and ablation_stats.json
(detected area per variant).
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import common  # noqa: E402


def segment(model: Any, image: np.ndarray, args: argparse.Namespace, fss: bool) -> Tuple[np.ndarray, int]:
    """Water mask (True = not target) of the whole frame, and the number of tiles."""
    from kelp_coverage.core.mask import reconstruct_mask_gpu
    from kelp_coverage.core.slicing import slice_image

    info = slice_image(image, args.slice_size, args.slice_overlap)
    results = []
    for tile in info["img_list"]:
        water = model.segment_fss(tile) if fss else model.segment_text(tile)[0]
        results.append((water.cpu(), np.array([]), np.empty((0, 4))))
    water = reconstruct_mask_gpu(results, info, "cpu", "AND")
    common.flush_gpu()
    return water.numpy(), len(results)


def run_variant(model: Any, image: np.ndarray, args: argparse.Namespace, name: str,
                stitch_json: Optional[str]) -> Dict[str, Any]:
    from kelp_coverage.pipeline import configure_model

    configure_model(model, "fss" if stitch_json else "text", args.text_prompt, args.confidence, stitch_json)
    water, n_tiles = segment(model, image, args, bool(stitch_json))
    out = Path(args.output_dir) / name
    out.mkdir(parents=True, exist_ok=True)
    common.save_kelp_mask(water, out / "full_mask.png")
    common.save_red_overlay(image, water, out / "full_overlay.jpg")
    pct = 100.0 * float((~water).sum()) / water.size
    print(f"[{name}] detected {pct:.3f}% of the frame over {n_tiles} tiles")
    return {"full_coverage_pct": round(pct, 3), "n_tiles": n_tiles, "stitch_json": stitch_json}


def comparison_figure(names: List[str], outdir: Path) -> None:
    panels: List[Image.Image] = [Image.open(outdir / n / "full_overlay.jpg") for n in names]
    h = min(p.height for p in panels)
    panels = [p.resize((int(p.width * h / p.height), h)) for p in panels]
    gap = 12
    combo = Image.new("RGB", (sum(p.width for p in panels) + gap * (len(panels) - 1), h + 40), "white")
    draw = ImageDraw.Draw(combo)
    x = 0
    for p, name in zip(panels, names):
        combo.paste(p, (x, 40))
        draw.text((x + 8, 8), name.replace("_", " "), fill="black")
        x += p.width + gap
    combo.save(outdir / "comparison_figure.jpg", quality=92)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--image", required=True)
    ap.add_argument("--stitch-json", required=True, help="exemplar canvas of the target")
    ap.add_argument("--mismatch-json", default=None, help="exemplar canvas of a different animal (control)")
    ap.add_argument("--text-prompt", default="otter")
    ap.add_argument("--output-dir", default="results/fss_ablation")
    ap.add_argument("--checkpoint", default="facebook/sam3")
    ap.add_argument("--slice-size", type=int, default=1024)
    ap.add_argument("--slice-overlap", type=float, default=0.2)
    ap.add_argument("--confidence", type=float, default=0.5)
    args = ap.parse_args()

    from kelp_coverage.models.loader import load_model

    image = np.array(Image.open(args.image).convert("RGB"))
    model = load_model("sam3", args.checkpoint, common.device_name())
    variants = {"text_only": None, "fss_exemplar": args.stitch_json}
    if args.mismatch_json:
        variants["mismatched_exemplar"] = args.mismatch_json
    stats = {name: run_variant(model, image, args, name, sj) for name, sj in variants.items()}
    outdir = Path(args.output_dir)
    comparison_figure(list(variants), outdir)
    (outdir / "ablation_stats.json").write_text(json.dumps(stats, indent=2))
    print(f"\nwrote {outdir / 'comparison_figure.jpg'} and {outdir / 'ablation_stats.json'}")


if __name__ == "__main__":
    main()
