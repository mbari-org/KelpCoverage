#!/usr/bin/env python3
"""Draw the prompt-sweep masks over their frames as figure panels (paper Fig. 5).

Each panel is the frame with the target mask blended in a solid colour and,
for targets only a few hundred pixels across, ringed by a solid outline.
No inference is involved; colour, opacity and outline can be changed freely.

  python paper/scripts/clean_overlays.py \\
      --masks results/prompt_families_species/masks --images-root images \\
      --out results/prompt_families_species/overlays_clean

Masks named <family>_<frame stem>.png are matched to <frame stem>.JPG under
any --images-root, and the tree under --masks is mirrored into --out.
"""

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None

FRAME_EXTS = (".JPG", ".jpg", ".jpeg", ".png", ".PNG", ".tif", ".tiff")
COLORS = {
    "red": (220, 30, 30), "magenta": (230, 0, 200), "orange": (255, 120, 0), "yellow": (255, 215, 0),
    "lime": (120, 255, 0), "cyan": (0, 220, 255), "white": (255, 255, 255),
}
RGB = Tuple[int, int, int]


def rgb(spec: str) -> RGB:
    """A name from COLORS, '#rrggbb' / '#rgb', or 'R,G,B'."""
    s = str(spec).strip()
    if s.lower() in COLORS:
        return COLORS[s.lower()]
    h = s[1:] if s.startswith("#") else ""
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    if len(h) == 6:
        return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    parts = s.split(",")
    if len(parts) == 3:
        return int(parts[0]), int(parts[1]), int(parts[2])
    sys.exit(f"colour: want a name ({', '.join(COLORS)}), #rrggbb, or R,G,B - got {spec!r}")


def dilate(m: np.ndarray, r: int) -> np.ndarray:
    """r rounds of 4-connected dilation."""
    out = m
    for _ in range(r):
        s = out
        out = s.copy()
        out[1:, :] |= s[:-1, :]
        out[:-1, :] |= s[1:, :]
        out[:, 1:] |= s[:, :-1]
        out[:, :-1] |= s[:, 1:]
    return out


def overlay(image: np.ndarray, mask: np.ndarray, color: RGB = (220, 30, 30), alpha: float = 0.45,
            outline: int = 0) -> Image.Image:
    """Blend color over mask (True = target), optionally ringing each region with a solid outline."""
    if mask.shape != image.shape[:2]:
        mask = np.asarray(Image.fromarray(mask.astype(np.uint8) * 255)
                          .resize((image.shape[1], image.shape[0]), Image.Resampling.NEAREST)) > 127
    out = image.astype(np.float32)
    col = np.array(color, dtype=np.float32)
    out[mask] = out[mask] * (1.0 - alpha) + col * alpha
    if outline:
        out[dilate(mask, outline) & ~mask] = col
    return Image.fromarray(out.astype(np.uint8))


def index_frames(roots: List[str]) -> Dict[str, Path]:
    """{stem: path} for every image under any root; first root wins."""
    idx: Dict[str, Path] = {}
    for root in roots:
        for q in Path(root).rglob("*") if Path(root).is_dir() else []:
            if q.suffix in FRAME_EXTS:
                idx.setdefault(q.stem, q)
    return idx


def match_frame(mask_stem: str, frames: Dict[str, Path]) -> Optional[Path]:
    """The frame whose stem is the longest suffix of <family>_<frame stem>."""
    if mask_stem in frames:
        return frames[mask_stem]
    hits = [stem for stem in frames if mask_stem.endswith(stem)]
    return frames[max(hits, key=len)] if hits else None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--masks", required=True, metavar="DIR", help="mask tree; non-zero = target")
    ap.add_argument("--images-root", action="append", required=True, metavar="DIR", help="repeatable")
    ap.add_argument("--out", required=True, metavar="DIR", help="mirrors the --masks tree")
    ap.add_argument("--color", default="red")
    ap.add_argument("--alpha", type=float, default=0.45)
    ap.add_argument("--outline", type=int, default=3, metavar="PX", help="solid ring around each region; 0 for none")
    ap.add_argument("--quality", type=int, default=95)
    args = ap.parse_args()

    src_root, out_root = Path(args.masks), Path(args.out)
    frames = index_frames(args.images_root)
    masks = sorted(src_root.rglob("*.png"))
    if not frames or not masks:
        sys.exit(f"nothing to do: {len(masks)} mask(s) under {src_root}, {len(frames)} frame(s)")
    for m in masks:
        frame = match_frame(m.stem, frames)
        if frame is None:
            print(f"  ! no frame for {m.name} under {args.images_root}")
            continue
        mask = np.asarray(Image.open(m).convert("L")) > 127
        dst = out_root / m.relative_to(src_root).with_suffix(".jpg")
        dst.parent.mkdir(parents=True, exist_ok=True)
        overlay(np.asarray(Image.open(frame).convert("RGB")), mask, rgb(args.color), args.alpha,
                args.outline).save(dst, quality=args.quality)
        print(f"  {dst.relative_to(out_root)}   {100.0 * mask.mean():.3f}% of frame")


if __name__ == "__main__":
    main()
