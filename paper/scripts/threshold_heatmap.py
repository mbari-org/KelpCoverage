#!/usr/bin/env python3
"""Colour every pixel by the highest SAM3 confidence threshold at which it is still segmented.

One forward pass per tile replaces a sweep of separate runs, and the result is
exact. Sam3Processor scores each instance as

    sigmoid(query_logit) * sigmoid(presence_logit)

and keeps it when that score exceeds the threshold. The threshold never changes
mask geometry, so a pixel is segmented at threshold t exactly when some mask
covering it scores above t. Keeping, per pixel, the maximum score of the masks
covering it therefore holds every threshold at once: the mask at t is
{pixel : heat > t}.

Read it by persistence. Real canopy holds its area over many steps; artefacts
such as dark wave crests vanish within one or two. The paper's 0.2 sits above
the artefacts' ceiling and below the canopy's.

  # kelp (paper Sec. II, threshold choice)
  python paper/scripts/threshold_heatmap.py --images testing_images/*.JPG \\
      --prompts "giant kelp" --floor 0.05 --step 0.05 --output-dir results/threshold_heatmap

  # otter, text prompt and FSS exemplars, shared colour bar (paper Fig. 7)
  python paper/scripts/threshold_heatmap.py --images <DSC02214.JPG> --prompts otter \\
      --no-legend --output-dir results/threshold_heatmap_otter
  python paper/scripts/threshold_heatmap.py --images <DSC02214.JPG> --prompts otter \\
      --no-legend --stitch-json paper/data/otter_5shot/stitched.jpg.json \\
      --output-dir results/threshold_heatmap_otter

Per (frame, prompt): <frame>__<prompt>_<text|fss>_heat.jpg (heat over the frame,
with a colour bar unless --no-legend, which writes legend_<prompt>.png once
instead), optionally the float32 map as .npy; and threshold_heatmap.csv with
the detected area at every step.

Requires the sam3 package's internals (tested with sam3 0.1.4).
"""

import argparse
import csv
import sys
import types
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from PIL import Image, ImageDraw

import common

LEGEND_W, LEGEND_TOP, BAR_W = 190, 44, 26


def _heat_grounding(proc: Any, state: Dict) -> Dict:
    """Sam3Processor._forward_grounding, keeping a per-pixel max-score map in state["heat"].

    Masks are upscaled and folded in one at a time, so peak memory stays at one
    mask however many instances the low floor threshold lets through.
    """
    import torch
    from sam3.model import box_ops
    from sam3.model.data_misc import interpolate

    with torch.inference_mode():
        out = proc.model.forward_grounding(backbone_out=state["backbone_out"], find_input=proc.find_stage,
                                           geometric_prompt=state["geometric_prompt"], find_target=None)
        probs = (out["pred_logits"].sigmoid() * out["presence_logit_dec"].sigmoid().unsqueeze(1)).squeeze(-1)
        keep = probs > proc.confidence_threshold
        probs, masks, boxes = probs[keep], out["pred_masks"][keep], out["pred_boxes"][keep]
        h, w = state["original_height"], state["original_width"]
        heat = torch.zeros((h, w), dtype=torch.float32, device=proc.device)
        for i in range(len(masks)):
            up = interpolate(masks[i:i + 1].unsqueeze(1), (h, w), mode="bilinear", align_corners=False)
            covered = up.sigmoid().squeeze() > 0.5
            heat = torch.where(covered, heat.clamp_min(float(probs[i])), heat)
        scale = torch.tensor([w, h, w, h], device=proc.device)
        binary = (heat > 0).unsqueeze(0).unsqueeze(0)
        state.update(heat=heat, masks=binary, masks_logits=binary.float(), scores=probs,
                     boxes=box_ops.box_cxcywh_to_xyxy(boxes) * scale[None, :])
    return state


def tile_heat_text(model: Any, tile: np.ndarray) -> np.ndarray:
    """(H, W) float32: per-pixel maximum score of the text-prompt masks covering it."""
    proc = model.processor
    state = proc.set_image(Image.fromarray(tile))
    original = proc._forward_grounding
    proc._forward_grounding = types.MethodType(_heat_grounding, proc)
    try:
        state = proc.set_text_prompt(model.text_prompt, state)
    finally:
        proc._forward_grounding = original
    heat = state["heat"].float().cpu().numpy()
    del state
    common.flush_gpu()
    if heat.shape != tile.shape[:2]:
        import cv2
        heat = cv2.resize(heat, (tile.shape[1], tile.shape[0]), interpolation=cv2.INTER_NEAREST)
    return heat


def tile_heat_fss(model: Any, tile: np.ndarray) -> np.ndarray:
    """(H, W) float32 for the FSS canvas: the same per-instance score, read off the query region."""
    import cv2
    import torch

    canvas, layout = model._build_fss_canvas(tile)
    state = model._run_fss(canvas)
    size = model._fss_canvas_size
    masks, scores = state.get("masks"), state.get("scores")
    heat = torch.zeros((size, size), dtype=torch.float32)
    if masks is not None and len(masks) > 0 and scores is not None:
        m_cpu, s_cpu = masks[:, 0].cpu().bool(), scores.cpu().float()
        for i in range(len(m_cpu)):
            heat = torch.where(m_cpu[i], heat.clamp_min(float(s_cpu[i])), heat)
    query = heat[layout["qy0"]:layout["qy1"], layout["qx0"]:layout["qx1"]].numpy()
    del state, masks, scores, heat
    common.flush_gpu()
    # Nearest, not bilinear: interpolating between instance scores would invent thresholds.
    return cv2.resize(query, (tile.shape[1], tile.shape[0]), interpolation=cv2.INTER_NEAREST)


def frame_heat(model: Any, image: np.ndarray, args: argparse.Namespace, prompt: str) -> np.ndarray:
    """Tile the frame, score each tile, combine overlaps with max (the union of detections)."""
    from kelp_coverage.core.slicing import slice_image

    info = slice_image(image, args.slice_size, args.slice_overlap)
    h, w = image.shape[:2]
    full = np.zeros((h, w), dtype=np.float32)
    tiles = list(zip(info["img_list"], info["img_starting_pts"]))
    for i, (tile, (x, y)) in enumerate(tiles):
        heat = tile_heat_fss(model, tile) if args.stitch_json else tile_heat_text(model, tile)
        th, tw = min(heat.shape[0], h - y), min(heat.shape[1], w - x)
        view = full[y:y + th, x:x + tw]
        np.maximum(view, heat[:th, :tw], out=view)
        if (i + 1) % 10 == 0 or i + 1 == len(tiles):
            print(f"    {prompt!r}: {i + 1}/{len(tiles)} tiles", flush=True)
    return full


def _legend(levels: np.ndarray, lut: np.ndarray, title: str, height: int) -> Image.Image:
    """Stacked colour bar, one band per level; labels thinned when bands are too thin for text."""
    n = len(levels)
    band = max(6, (height - LEGEND_TOP - 10) // n)
    panel = Image.new("RGB", (LEGEND_W, max(height, LEGEND_TOP + n * band + 10)), "white")
    d = ImageDraw.Draw(panel)
    d.text((10, 10), "captured at threshold", fill="black")
    d.text((10, 24), title[:26], fill="#555555")
    every = 1 if band >= 14 else max(1, round(14 / band))
    for k, t in enumerate(levels):
        y = LEGEND_TOP + k * band
        b, g, r = (int(v) for v in lut[k])
        d.rectangle([10, y, 10 + BAR_W, y + band], fill=(r, g, b))
        if k % every == 0 or k == n - 1:
            d.line([10 + BAR_W, y, 14 + BAR_W, y], fill="#333333")
            d.text((18 + BAR_W, y - 5), f"> {t:.2f}", fill="black")
    d.rectangle([10, LEGEND_TOP, 10 + BAR_W, LEGEND_TOP + n * band], outline="#888888")
    return panel


def render(frame: np.ndarray, heat: np.ndarray, levels: np.ndarray, title: str, render_width: int,
           alpha: float, legend: bool) -> Tuple[Image.Image, Image.Image]:
    """Quantised heat over the frame. Returns (image, legend panel); the image carries the
    legend unless legend=False, so a stacked figure can show one shared bar."""
    import cv2

    h, w = heat.shape
    lvl = np.zeros((h, w), dtype=np.uint8)     # 0 = never detected; k = survives levels[k-1]
    for k, t in enumerate(levels, start=1):
        lvl[heat > t] = k
    scale = max(1, int(round(w / render_width)))
    small = frame
    if scale > 1:
        # Max-filter before decimating, so fronds a few pixels wide survive the downscale.
        grown = cv2.dilate(lvl, np.ones((scale, scale), np.uint8))
        lvl = np.asarray(cv2.resize(grown, (w // scale, h // scale), interpolation=cv2.INTER_NEAREST), np.uint8)
        small = cv2.resize(frame, (w // scale, h // scale), interpolation=cv2.INTER_AREA)
    ramp = np.linspace(30, 255, len(levels)).astype(np.uint8)
    lut = cv2.applyColorMap(ramp.reshape(-1, 1), getattr(cv2, "COLORMAP_TURBO", cv2.COLORMAP_JET)).reshape(-1, 3)
    base = cv2.cvtColor(small, cv2.COLOR_RGB2BGR)
    colored = base.copy()
    for k in range(1, len(levels) + 1):
        m = lvl == k
        if m.any():
            colored[m] = ((1 - alpha) * base[m] + alpha * lut[k - 1]).astype(np.uint8)
    frame_img = Image.fromarray(cv2.cvtColor(colored, cv2.COLOR_BGR2RGB))
    panel = _legend(levels, lut, title, lvl.shape[0])
    if not legend:
        return frame_img, panel
    canvas = Image.new("RGB", (lvl.shape[1] + LEGEND_W, panel.height), "white")
    canvas.paste(frame_img, (0, 0))
    canvas.paste(panel, (lvl.shape[1], 0))
    return canvas, panel


def report(rows: List[List[str]], stem: str, prompt: str, full: np.ndarray, levels: np.ndarray) -> None:
    print(f"\n    threshold   detected area %   (frame {stem}, {prompt!r})")
    prev = None
    for t in levels:
        pct = float((full > t).sum()) / full.size * 100.0
        print(f"      > {t:.2f}      {pct:8.4f}" + ("" if prev is None else f"   ({pct - prev:+.3f})"))
        rows.append([stem, prompt, f"{t:.2f}", f"{pct:.4f}"])
        prev = pct


def load_model(args: argparse.Namespace, device: str) -> Any:
    """SAM3 with the confidence threshold at the floor, so every level above it is recorded."""
    from kelp_coverage.models.loader import load_model as load
    model = load("sam3", args.checkpoint, device)
    model.mode = "fss" if args.stitch_json else "text"
    model.score_threshold = args.floor
    model.processor.confidence_threshold = args.floor
    if args.stitch_json:
        model.init_fss_support(args.stitch_json)
        print(f"FSS mode: exemplars from {args.stitch_json}")
    return model


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--images", nargs="+", required=True)
    ap.add_argument("--prompts", nargs="+", default=["giant kelp"])
    ap.add_argument("--floor", type=float, default=0.05,
                    help="lowest threshold evaluated, and the confidence threshold of the single pass")
    ap.add_argument("--step", type=float, default=0.05)
    ap.add_argument("--top", type=float, default=0.95, help="highest threshold shown")
    ap.add_argument("--checkpoint", default="facebook/sam3")
    ap.add_argument("--slice-size", type=int, default=1024)
    ap.add_argument("--slice-overlap", type=float, default=0.2)
    ap.add_argument("--downsample", type=float, default=1.0, help="load_image divisor; 2.0 = half resolution")
    ap.add_argument("--render-width", type=int, default=1600)
    ap.add_argument("--alpha", type=float, default=0.60)
    ap.add_argument("--stitch-json", default=None, help="score the FSS exemplar canvas instead of the text prompt")
    ap.add_argument("--save-npy", action="store_true", help="also write the float32 score map")
    ap.add_argument("--no-legend", action="store_true",
                    help="write the heat image without its colour bar and save the bar once as legend_<prompt>.png")
    ap.add_argument("--output-dir", default="results/threshold_heatmap")
    return ap.parse_args()


def main() -> None:
    from kelp_coverage.core.color import load_image
    from kelp_coverage.models.sam3_masks import is_background_prompt

    args = parse_args()
    frames = [p for p in args.images if Path(p).exists()]
    for p in sorted(set(args.images) - set(frames)):
        print(f"  ! missing, skipped: {p}")
    if not frames:
        sys.exit("No input frames exist.")
    levels = np.round(np.arange(args.floor, args.top + 1e-9, args.step), 4)
    outdir = Path(args.output_dir)
    outdir.mkdir(parents=True, exist_ok=True)
    model = load_model(args, common.device_name())

    rows: List[List[str]] = []
    for fi, path in enumerate(frames):
        image = load_image(path, downsample_factor=args.downsample)
        print(f"\n== [{fi + 1}/{len(frames)}] {Path(path).name} - {image.shape[1]}x{image.shape[0]} ==")
        for prompt in args.prompts:
            if is_background_prompt(prompt):
                print(f"  ! {prompt!r} is a background prompt; its map would show water. Skipped.")
                continue
            model.text_prompt = prompt
            full = frame_heat(model, image, args, prompt)
            stem = Path(path).stem
            report(rows, stem, prompt, full, levels)
            tag = common.slug(prompt) + ("_fss" if args.stitch_json else "_text")
            canvas, panel = render(image, full, levels, prompt, args.render_width, args.alpha, not args.no_legend)
            canvas.save(outdir / f"{stem}__{tag}_heat.jpg", quality=92)
            if args.no_legend:
                panel.save(outdir / f"legend_{common.slug(prompt)}.png")
            if args.save_npy:
                np.save(outdir / f"{stem}__{tag}_heat.npy", full)
            print(f"    wrote {outdir / f'{stem}__{tag}_heat.jpg'}")

    with open(outdir / "threshold_heatmap.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame", "prompt", "threshold", "detected_pct"])
        w.writerows(rows)
    print(f"\nwrote {outdir / 'threshold_heatmap.csv'}")


if __name__ == "__main__":
    main()
