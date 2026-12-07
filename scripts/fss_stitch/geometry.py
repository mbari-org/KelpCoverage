from typing import List, Optional, Tuple

from PIL import Image

from fss_stitch.model import CANVAS_SIZE, SUPPORT_RATIO, SUPPORT_RATIO_NSHOT

Slot = Tuple[int, int, int, int]


def apply_crop(img: Image.Image, crop: Optional[list]) -> Image.Image:
    assert img.width > 0 and img.height > 0, "image must be non-empty"
    if crop is None:
        return img
    assert len(crop) == 4, "crop must be [x0, y0, x1, y1]"
    x0, y0, x1, y1 = int(crop[0]), int(crop[1]), int(crop[2]), int(crop[3])
    w, h = img.size
    return img.crop((max(0, x0), max(0, y0), min(w, x1), min(h, y1)))


def bbox_to_canvas(
    bbox_orig: list,
    crop_xyxy: Optional[list],
    crop_w: int,
    crop_h: int,
    slot_x0: int,
    slot_y0: int,
    slot_w: int,
    slot_h: int,
    canvas_size: int,
) -> Tuple[List[float], List[float]]:
    assert len(bbox_orig) == 4, "bbox must be [x0, y0, x1, y1]"
    assert crop_w > 0 and crop_h > 0 and canvas_size > 0, "sizes must be positive"
    ox = crop_xyxy[0] if crop_xyxy else 0
    oy = crop_xyxy[1] if crop_xyxy else 0
    bx0, by0, bx1, by1 = bbox_orig[0]-ox, bbox_orig[1]-oy, bbox_orig[2]-ox, bbox_orig[3]-oy

    sx, sy = slot_w / crop_w, slot_h / crop_h
    cx0 = bx0 * sx + slot_x0
    cy0 = by0 * sy + slot_y0
    cx1 = bx1 * sx + slot_x0
    cy1 = by1 * sy + slot_y0
    canvas_xyxy = [cx0, cy0, cx1, cy1]

    s = canvas_size
    norm_cxcywh = [
        (cx0+cx1)/2/s,
        (cy0+cy1)/2/s,
        (cx1-cx0)/s,
        (cy1-cy0)/s,
    ]
    return canvas_xyxy, norm_cxcywh


def compute_support_crop_size(
    canvas_size: int = CANVAS_SIZE,
    split_ratio: float = SUPPORT_RATIO_NSHOT,
    tile_size: int = 1024,
) -> int:
    # Crop side C so a C x C support crop has the same pixels-per-source-pixel
    # in its canvas slot as a SAHI tile in the query slot.
    assert canvas_size > 0 and tile_size > 0, "sizes must be positive"
    assert 0.0 < split_ratio < 1.0, "split_ratio must be in (0, 1)"
    s_thick = round(canvas_size * split_ratio)
    t_size = canvas_size - s_thick
    top_w = canvas_size // 3
    avg_slot = (top_w + s_thick) / 2
    return round(avg_slot * tile_size / t_size)


def compute_scale_matched_crop_size(
    slice_size: int,
    canvas_size: int = CANVAS_SIZE,
    support_ratio: float = SUPPORT_RATIO,
    compensate: bool = False,
) -> int:
    assert slice_size > 0 and canvas_size > 0, "sizes must be positive"
    assert 0.0 < support_ratio < 1.0, "support_ratio must be in (0, 1)"
    sup_h = round(canvas_size * support_ratio)
    qry_h = canvas_size - sup_h
    if compensate:
        return round(slice_size * sup_h / qry_h)
    return slice_size


def slot_layouts_lshape(canvas_size: int, s_thick: int) -> List[Slot]:
    # Same geometry as FSS-SAM3's Parameterized5ShotEvaluator.create_canvas():
    # slots 0-4 are support (3 top, 2 left), slot 5 is the query.
    assert canvas_size > 0, "canvas_size must be positive"
    assert 0 < s_thick < canvas_size, "support band must fit in the canvas"
    t_size = canvas_size - s_thick
    top_w = canvas_size // 3
    left_h = t_size // 2
    return [
        (0,        0,              top_w,                    s_thick),
        (top_w,    0,              top_w,                    s_thick),
        (top_w*2,  0,              canvas_size - top_w * 2,  s_thick),
        (0,        s_thick,        s_thick,                  left_h),
        (0,        s_thick + left_h, s_thick,                t_size - left_h),
        (s_thick,  s_thick,        t_size,                   t_size),
    ]


def slot_layouts_vertical_strip(canvas_size: int, s_thick: int, n: int) -> List[Slot]:
    assert n > 0, "at least one support slot is required"
    assert 0 < s_thick < canvas_size, "support band must fit in the canvas"
    t_size = canvas_size - s_thick
    sub_h = canvas_size // n
    layouts = []
    for i in range(n):
        h = sub_h if i < n - 1 else canvas_size - sub_h * (n - 1)
        layouts.append((0, i * sub_h, s_thick, h))
    layouts.append((s_thick, 0, t_size, canvas_size))
    return layouts


def slot_layouts_horizontal_strip(canvas_size: int, s_thick: int, n: int) -> List[Slot]:
    assert n > 0, "at least one support slot is required"
    assert 0 < s_thick < canvas_size, "support band must fit in the canvas"
    t_size = canvas_size - s_thick
    sub_w = canvas_size // n
    layouts = []
    for i in range(n):
        w = sub_w if i < n - 1 else canvas_size - sub_w * (n - 1)
        layouts.append((i * sub_w, 0, w, s_thick))
    layouts.append((0, s_thick, canvas_size, t_size))
    return layouts
