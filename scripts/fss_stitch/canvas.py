from typing import Any, Dict, List, Tuple

from PIL import Image

from fss_stitch.geometry import (
    Slot,
    apply_crop,
    bbox_to_canvas,
    slot_layouts_horizontal_strip,
    slot_layouts_lshape,
    slot_layouts_vertical_strip,
)
from fss_stitch.model import SupportRegion

Boxes = List[List[float]]
GRAY = (128, 128, 128)


def _place_region(
    target: Image.Image, region: SupportRegion, slot: Slot, canvas_size: int,
) -> Tuple[Boxes, Boxes, Dict[str, Any]]:
    ox, oy, cw, ch = slot
    assert cw > 0 and ch > 0, "slot must be non-empty"
    assert region.image_path, "support region needs an image"
    img = Image.open(region.image_path).convert("RGB")
    w_orig, h_orig = img.size
    cropped = apply_crop(img, region.crop_xyxy)
    crop_w, crop_h = cropped.size
    target.paste(cropped.resize((cw, ch), Image.Resampling.BILINEAR), (ox, oy))

    boxes_xyxy, boxes_norm = [], []
    for bbox in region.bboxes_xyxy:
        b_xyxy, b_norm = bbox_to_canvas(bbox, region.crop_xyxy, crop_w, crop_h, ox, oy, cw, ch, canvas_size)
        boxes_xyxy.append(b_xyxy)
        boxes_norm.append(b_norm)
    sizes = {"image_size_wh": [w_orig, h_orig], "cropped_size_wh": [crop_w, crop_h]}
    return boxes_xyxy, boxes_norm, sizes


def _nshot_slots(layout_type: str, canvas_size: int, s_thick: int, n: int) -> List[Slot]:
    assert n > 0, "at least one support region is required"
    assert canvas_size > 0, "canvas_size must be positive"
    if layout_type == "l_shape":
        if n > 5:
            raise ValueError("l_shape supports at most 5 support images.")
        return slot_layouts_lshape(canvas_size, s_thick)
    if layout_type == "vertical_strip":
        return slot_layouts_vertical_strip(canvas_size, s_thick, n)
    if layout_type == "horizontal_strip":
        return slot_layouts_horizontal_strip(canvas_size, s_thick, n)
    raise ValueError(f"Unknown layout_type: {layout_type!r}")


def build_nshot_canvas(
    regions: List[SupportRegion], layout_type: str, canvas_size: int, split_ratio: float,
) -> Tuple[Image.Image, Boxes, Boxes, List[Dict[str, Any]], Slot]:
    assert regions, "at least one support region is required"
    assert 0.0 < split_ratio < 1.0, "split_ratio must be in (0, 1)"
    slots = _nshot_slots(layout_type, canvas_size, round(canvas_size * split_ratio), len(regions))
    qx0, qy0, qw, qh = slots[-1]
    canvas = Image.new("RGB", (canvas_size, canvas_size))

    canvas_boxes_xyxy: Boxes = []
    canvas_boxes_norm: Boxes = []
    slot_info = []
    for i, (region, slot) in enumerate(zip(regions, slots[:len(regions)])):
        boxes_xyxy, boxes_norm, sizes = _place_region(canvas, region, slot, canvas_size)
        canvas_boxes_xyxy += boxes_xyxy
        canvas_boxes_norm += boxes_norm
        slot_info.append({
            "slot_index":               i,
            "image":                    region.image_path,
            "image_size_wh":            sizes["image_size_wh"],
            "crop_xyxy":                region.crop_xyxy,
            "cropped_size_wh":          sizes["cropped_size_wh"],
            "canvas_slot_xywh":         list(slot),
            "bboxes_original_xyxy":     [list(b) for b in region.bboxes_xyxy],
            "canvas_boxes_xyxy":        boxes_xyxy,
            "canvas_boxes_norm_cxcywh": boxes_norm,
        })

    # The gray query slot is replaced by each SAHI tile at inference time.
    canvas.paste(Image.new("RGB", (qw, qh), GRAY), (qx0, qy0))
    return canvas, canvas_boxes_xyxy, canvas_boxes_norm, slot_info, (qx0, qy0, qx0 + qw, qy0 + qh)


def build_support_canvas(
    regions: List[SupportRegion], canvas_w: int, support_h: int, canvas_size: int,
) -> Tuple[Image.Image, Boxes, Boxes, List[Dict[str, Any]]]:
    assert regions, "at least one support region is required"
    assert canvas_w > 0 and support_h > 0, "support band must be non-empty"
    n = len(regions)
    support_img = Image.new("RGB", (canvas_w, support_h))

    canvas_boxes_xyxy: Boxes = []
    canvas_boxes_norm: Boxes = []
    slot_info = []
    for i, region in enumerate(regions):
        slot_x0 = round(i * canvas_w / n)
        slot_x1 = round((i+1) * canvas_w / n) if i < n-1 else canvas_w
        boxes_xyxy, boxes_norm, sizes = _place_region(
            support_img, region, (slot_x0, 0, slot_x1 - slot_x0, support_h), canvas_size,
        )
        canvas_boxes_xyxy += boxes_xyxy
        canvas_boxes_norm += boxes_norm
        slot_info.append({
            "slot_index":             i,
            "image":                  region.image_path,
            "image_size_wh":          sizes["image_size_wh"],
            "crop_xyxy":              region.crop_xyxy,
            "cropped_size_wh":        sizes["cropped_size_wh"],
            "canvas_slot_x":          [slot_x0, slot_x1],
            "bboxes_original_xyxy":   [list(b) for b in region.bboxes_xyxy],
            "canvas_boxes_xyxy":      boxes_xyxy,
            "canvas_boxes_norm_cxcywh": boxes_norm,
        })
    return support_img, canvas_boxes_xyxy, canvas_boxes_norm, slot_info
