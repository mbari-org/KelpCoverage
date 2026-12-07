#!/usr/bin/env python3
"""Stack the text-prompt and FSS confidence maps under one shared colour bar (paper Fig. 7).

Both maps use identical bands, so one bar serves both; a duplicated bar would
squeeze each copy until its labels are unreadable at column width.

  python paper/scripts/stack_heatmaps.py --dir results/threshold_heatmap_otter \\
      --legend results/threshold_heatmap_otter/legend_otter.png --out results/figures/fig5_fss_otter.jpg

The two renders are found by the suffix threshold_heatmap.py writes: _text and
_fss (pass --top / --bottom to name them). Use --legend with the bar written by
threshold_heatmap.py --no-legend; without it, the bar is cut out of the top
render at the first full-height white gutter in its right half (--legend-x
overrides the detected column).
"""

import argparse
import sys
from pathlib import Path
from typing import List, Optional, Union

from PIL import Image, ImageDraw, ImageFont

Image.MAX_IMAGE_PIXELS = None


def find_legend_x(im: Image.Image, min_run: int = 4, from_frac: float = 0.5) -> Optional[int]:
    """Leftmost column of the legend panel, or None. JPEG ringing leaves the gutter a few levels
    short of white, so a column counts as white when at most 1% of it is below 240."""
    g = im.convert("L")
    w, h = g.size
    budget = max(2, round(h * 0.01))
    run = 0
    for x in range(int(w * from_frac), w):
        if sum(g.crop((x, 0, x + 1, h)).histogram()[:240]) <= budget:
            run += 1
            if run >= min_run:
                return x - run + 1
        else:
            run = 0
    return None


def pick(d: Optional[Path], tag: str, explicit: Optional[str], exclude: List[str]) -> Path:
    if explicit:
        if not Path(explicit).exists():
            sys.exit(f"{explicit} not found")
        return Path(explicit)
    if d is None:
        sys.exit("give --dir, or both --top and --bottom")
    skip = {Path(x).resolve() for x in exclude}
    cand = [p for p in sorted(d.iterdir()) if p.suffix.lower() in (".jpg", ".jpeg", ".png")
            and "stacked" not in p.stem and not p.stem.startswith("legend") and p.resolve() not in skip]
    hits = [p for p in cand if tag in p.stem]
    if not hits and tag == "_text":
        hits = [p for p in cand if "_fss" not in p.stem]     # renders from before the _text suffix
    if not hits:
        sys.exit(f"No '{tag}' render in {d}. Found: {', '.join(p.name for p in cand)}")
    if len(hits) > 1:
        print(f"  ! {len(hits)} '{tag}' renders; using {hits[0].name}")
    return hits[0]


def burn_labels(panels: List[Image.Image], labels: str, size: int) -> None:
    try:
        font: Union[ImageFont.FreeTypeFont, ImageFont.ImageFont] = ImageFont.truetype("DejaVuSans-Bold.ttf", size)
    except OSError:
        font = ImageFont.load_default()
    for im, name in zip(panels, (s.strip() for s in labels.split(","))):
        d = ImageDraw.Draw(im)
        pad, txt = max(4, size // 3), f"({name})"
        box = d.textbbox((0, 0), txt, font=font)
        d.rectangle([pad, pad, pad * 2 + box[2] - box[0], pad * 2 + box[3] - box[1]], fill=(255, 255, 255))
        d.text((pad + pad // 2, pad), txt, fill=(0, 0, 0), font=font)


def legend_panel(args: argparse.Namespace, top: Image.Image) -> Image.Image:
    """The shared bar: a separate legend image, or the strip cut from the top render (sets args.legend_x)."""
    if args.legend:
        if not Path(args.legend).exists():
            sys.exit(f"{args.legend} not found")
        args.legend_x = top.width
        return Image.open(args.legend).convert("RGB")
    lx = args.legend_x if args.legend_x is not None else find_legend_x(top)
    if lx is None or not 0 < lx < top.width:
        sys.exit("Could not find the legend gutter; pass --legend-x or --legend.")
    args.legend_x = lx
    return top.crop((lx, 0, top.width, top.height))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dir", help="directory holding both renders")
    ap.add_argument("--top", help="the text-prompt render (overrides --dir)")
    ap.add_argument("--bottom", help="the FSS render (overrides --dir)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--legend", default=None, metavar="PNG", help="legend image from threshold_heatmap.py --no-legend")
    ap.add_argument("--legend-x", type=int, default=None, help="x where the legend starts; detected by default")
    ap.add_argument("--legend-scale", type=float, default=1.4, help="enlarge the single legend")
    ap.add_argument("--gutter", type=int, default=10, help="pixels between the two panels")
    ap.add_argument("--labels", default="", help="burn panel labels in, e.g. 'a,b'")
    ap.add_argument("--label-size", type=int, default=0, help="label size (default 3%% of the panel height)")
    args = ap.parse_args()

    d = Path(args.dir) if args.dir else None
    skip = [args.out] + ([args.legend] if args.legend else [])
    top_p, bot_p = pick(d, "_text", args.top, skip), pick(d, "_fss", args.bottom, skip)
    print(f"top    {top_p.name}\nbottom {bot_p.name}")
    top, bot = Image.open(top_p).convert("RGB"), Image.open(bot_p).convert("RGB")
    if top.size != bot.size:
        print(f"  ! sizes differ ({top.size} vs {bot.size}); scaling the bottom panel to match")
        bot = bot.resize(top.size, Image.Resampling.LANCZOS)
    w, h = top.size
    legend = legend_panel(args, top)
    lx = args.legend_x
    panels = [im.crop((0, 0, lx, h)) for im in (top, bot)]
    if args.labels:
        burn_labels(panels, args.labels, args.label_size or max(14, round(h * 0.03)))
    if args.legend_scale != 1.0:
        legend = legend.resize((max(1, round(legend.width * args.legend_scale)),
                                max(1, round(legend.height * args.legend_scale))), Image.Resampling.LANCZOS)
    out = Image.new("RGB", (lx + legend.width, max(h * 2 + args.gutter, legend.height)), (255, 255, 255))
    out.paste(panels[0], (0, 0))
    out.paste(panels[1], (0, h + args.gutter))
    out.paste(legend, (lx, max(0, (out.height - legend.height) // 2)))   # centred on the seam
    dst = Path(args.out)
    dst.parent.mkdir(parents=True, exist_ok=True)
    out.save(dst, quality=95)
    print(f"\nwrote {dst}  ({out.width}x{out.height}); legend is {100 * legend.width / out.width:.1f}% of the width")


if __name__ == "__main__":
    main()
