#!/usr/bin/env python3
"""Render an FSS stitch canvas with its exemplar boxes drawn on (paper Fig. 6).

The canvas tool saves stitched.jpg without the boxes: they exist only as
coordinates in stitched.jpg.json, because SAM3 receives them as geometric
prompts. This draws them back on, with the query region outlined. It shows
what the model was given, not what it predicted.

  python paper/scripts/draw_canvas.py --stitch-json paper/data/otter_5shot/stitched.jpg.json \\
      --out results/figures/fig2_fss_canvas_input.jpg
"""

import argparse
import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--stitch-json", required=True)
    ap.add_argument("--out", default="results/figures/fig2_fss_canvas_input.jpg")
    ap.add_argument("--box-color", default="#ff2d2d")
    ap.add_argument("--query-color", default="#33ccff")
    ap.add_argument("--width", type=int, default=4, help="box line width px")
    ap.add_argument("--no-query-outline", action="store_true")
    ap.add_argument("--labels", action="store_true", help="add 'exemplar N' / 'query region' captions")
    ap.add_argument("--scale", type=int, default=2, help="upscale before drawing so thin boxes survive a column")
    args = ap.parse_args()

    info = json.loads(Path(args.stitch_json).read_text())
    # stitched_image is recorded relative to where the canvas tool ran; fall back to beside the JSON.
    img_path = Path(info["stitched_image"])
    if not img_path.exists():
        img_path = Path(args.stitch_json).parent / img_path.name
    if not img_path.exists():
        sys.exit(f"canvas image not found: {info['stitched_image']}")

    im = Image.open(img_path).convert("RGB")
    k = max(1, args.scale)
    if k > 1:
        im = im.resize((im.width * k, im.height * k), Image.Resampling.LANCZOS)
    d = ImageDraw.Draw(im)
    boxes = info.get("canvas_boxes_xyxy") or []
    for i, b in enumerate(boxes, 1):
        x0, y0, x1, y1 = (v * k for v in b)
        d.rectangle([x0, y0, x1, y1], outline=args.box_color, width=args.width)
        if args.labels:
            d.text((x0 + 4, max(0, y0 - 14)), f"exemplar {i}", fill=args.box_color)
    if not args.no_query_outline and info.get("query_region_xyxy"):
        qx0, qy0, qx1, qy1 = (v * k for v in info["query_region_xyxy"])
        d.rectangle([qx0, qy0, qx1 - 1, qy1 - 1], outline=args.query_color, width=args.width)
        if args.labels:
            d.text((qx0 + 6, qy0 + 6), "query region (a SAHI tile at inference)", fill=args.query_color)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    im.save(out, quality=94)
    print(f"wrote {out}  ({im.width}x{im.height}, {len(boxes)} exemplar box(es), "
          f"layout {info.get('layout_type', '?')})")


if __name__ == "__main__":
    main()
