import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image

from fss_stitch.canvas import GRAY, Boxes, build_nshot_canvas, build_support_canvas
from fss_stitch.geometry import apply_crop
from fss_stitch.model import CANVAS_SIZE, LAYOUTS, SUPPORT_RATIO, SUPPORT_RATIO_NSHOT, SupportRegion

Built = Tuple[Image.Image, Boxes, Boxes, List[Dict[str, Any]], List[int]]


def resolve_layout(layout_type: str, n: int) -> str:
    assert n >= 0, "region count must be non-negative"
    assert layout_type == "auto" or layout_type in LAYOUTS, f"unknown layout {layout_type!r}"
    if layout_type != "auto":
        return layout_type
    if n == 1:
        return "1shot"
    if n == 5:
        return "l_shape"
    return "horizontal_strip"


def _paste_query(canvas: Image.Image, query_path: str, query_crop: Optional[list], region: List[int]) -> None:
    qx0, qy0, qx1, qy1 = region
    assert qx1 > qx0 and qy1 > qy0, "query region must be non-empty"
    assert query_path, "query_path must be non-empty"
    query_img = Image.open(query_path).convert("RGB")
    canvas.paste(apply_crop(query_img, query_crop).resize((qx1 - qx0, qy1 - qy0), Image.Resampling.BILINEAR), (qx0, qy0))


def _build(
    regions: List[SupportRegion], layout_type: str, canvas_size: int, support_ratio: float,
    query_path: Optional[str], query_crop: Optional[list],
) -> Built:
    assert regions, "at least one support region is required"
    assert canvas_size > 0, "canvas_size must be positive"
    if layout_type == "1shot":
        support_h = round(canvas_size * support_ratio)
        support_img, boxes_xyxy, boxes_norm, slot_info = build_support_canvas(regions, canvas_size, support_h, canvas_size)
        canvas = Image.new("RGB", (canvas_size, canvas_size), GRAY)
        canvas.paste(support_img, (0, 0))
        query_region = [0, support_h, canvas_size, canvas_size]
    else:
        canvas, boxes_xyxy, boxes_norm, slot_info, region = build_nshot_canvas(
            regions, layout_type, canvas_size, support_ratio,
        )
        query_region = list(region)
    if query_path:
        _paste_query(canvas, query_path, query_crop, query_region)
    return canvas, boxes_xyxy, boxes_norm, slot_info, query_region


def print_summary(slot_info: List[Dict[str, Any]], layout_type: str, query_region_xyxy: List[int]) -> None:
    assert len(query_region_xyxy) == 4, "query region must be [x0, y0, x1, y1]"
    assert layout_type, "layout_type must be non-empty"
    qx0, qy0, qx1, qy1 = query_region_xyxy
    print()
    print(f"=== Resolution summary  (layout: {layout_type}) ===")
    for s in slot_info:
        w_o, h_o = s["image_size_wh"]
        w_c, h_c = s["cropped_size_wh"]
        if "canvas_slot_xywh" in s:
            _, _, cw, ch = s["canvas_slot_xywh"]
        else:
            x0, x1 = s["canvas_slot_x"]
            cw, ch = x1 - x0, None
        zoom_str = f"  (×{(w_o * h_o) / (w_c * h_c):.1f} zoom)" if s["crop_xyxy"] else ""
        slot_canvas = f"{cw}×{ch}" if ch else f"w={cw}"
        print(f"  Support slot {s['slot_index']}: {w_o}×{h_o}  →  crop {w_c}×{h_c}"
              f"  →  canvas {slot_canvas}{zoom_str}")
    print(f"  Query slot     : gray placeholder  {qx1 - qx0}×{qy1 - qy0}px"
          f"  (replaced per SAHI tile at inference)")
    print()


def _print_boxes(boxes_xyxy: Boxes, boxes_norm: Boxes, layout_type: str, query_region_xyxy: List[int]) -> None:
    assert len(boxes_xyxy) == len(boxes_norm), "one normalised box per canvas box"
    assert len(query_region_xyxy) == 4, "query region must be [x0, y0, x1, y1]"
    print()
    print(f"=== {len(boxes_xyxy)} canvas box(es)  layout={layout_type} ===")
    for i, (b, bn) in enumerate(zip(boxes_xyxy, boxes_norm)):
        print(f"  Box {i+1}  xyxy: {[round(v,1) for v in b]}"
              f"  norm_cxcywh: {[round(v,4) for v in bn]}")
    qx0, qy0, qx1, qy1 = query_region_xyxy
    print(f"  Query region  : ({qx0},{qy0})→({qx1},{qy1})  {qx1-qx0}×{qy1-qy0}px")


def stitch(
    support_regions: List[SupportRegion],
    query_path: Optional[str] = None,
    query_crop_xyxy: Optional[list] = None,
    output_path: str = "stitched.jpg",
    canvas_size: int = CANVAS_SIZE,
    support_ratio: Optional[float] = None,
    layout_type: str = "auto",
) -> Dict[str, Any]:
    assert output_path, "output_path must be non-empty"
    layout_type = resolve_layout(layout_type, len(support_regions))
    if support_ratio is None:
        support_ratio = SUPPORT_RATIO if layout_type == "1shot" else SUPPORT_RATIO_NSHOT
    assert 0.0 < support_ratio < 1.0, "support_ratio must be in (0, 1)"
    canvas, boxes_xyxy, boxes_norm, slot_info, query_region = _build(
        support_regions, layout_type, canvas_size, support_ratio, query_path, query_crop_xyxy,
    )
    support_h = round(canvas_size * support_ratio)

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path, quality=95)
    print(f"Saved canvas        → {output_path}")
    print_summary(slot_info, layout_type, query_region)

    result = {
        "stitched_image":           output_path,
        "layout_type":              layout_type,
        "canvas_size":              canvas_size,
        "support_ratio":            support_ratio,
        "support_canvas_h":         support_h,
        "query_canvas_h":           canvas_size - support_h,
        "query_start_row":          query_region[1],
        "query_region_xyxy":        query_region,
        "support_slots":            slot_info,
        "canvas_boxes_xyxy":        boxes_xyxy,
        "canvas_boxes_norm_cxcywh": boxes_norm,
    }
    json_path = output_path + ".json"
    with open(json_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"Saved metadata      → {json_path}")
    _print_boxes(boxes_xyxy, boxes_norm, layout_type, query_region)
    return result
