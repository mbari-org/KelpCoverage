import os
from typing import Dict, List, Tuple
import numpy as np
import torch
from PIL import Image as PILImage
from kelp_coverage import config


def resolve_canvas_path(image_path: str, stitch_json_path: str) -> str:
    assert image_path, "stitch JSON names no canvas image"
    assert stitch_json_path, "stitch_json_path must be non-empty"
    if os.path.isfile(image_path):
        return image_path
    beside_json = os.path.join(os.path.dirname(os.path.abspath(stitch_json_path)), os.path.basename(image_path))
    if os.path.isfile(beside_json):
        return beside_json
    raise FileNotFoundError(f"Canvas image '{image_path}' not found (also looked in {os.path.dirname(beside_json)})")


def fss_query_region(info: Dict, canvas: int) -> Tuple[int, int, int, int]:
    assert canvas > 0, "canvas size must be positive"
    if "query_region_xyxy" in info:
        qx0, qy0, qx1, qy1 = [int(v) for v in info["query_region_xyxy"]]
    else:
        qy0 = int(info.get("query_start_row", round(canvas * config.FSS_SUPPORT_RATIO)))
        qx0, qx1, qy1 = 0, canvas, canvas
    assert 0 <= qx0 < qx1 <= canvas and 0 <= qy0 < qy1 <= canvas, "query region outside canvas"
    return qx0, qy0, qx1, qy1


def fss_norm_boxes(info: Dict, canvas: int) -> List[List[float]]:
    assert canvas > 0, "canvas size must be positive"
    if info.get("canvas_boxes_norm_cxcywh"):
        return [list(b) for b in info["canvas_boxes_norm_cxcywh"]]

    raw_boxes = info.get("canvas_boxes_xyxy") or [info.get("canvas_box_xyxy")]
    norm_boxes = []
    for box in raw_boxes:
        if box is None:
            continue
        x0, y0, x1, y1 = box
        x, y, w, h = torch.tensor([x0, y0, x1 - x0, y1 - y0], dtype=torch.float32).unbind(-1)
        cxcywh = torch.stack([x + 0.5 * w, y + 0.5 * h, w, h]) / canvas
        norm_boxes.append(cxcywh.tolist())
    assert all(len(b) == 4 for b in norm_boxes), "boxes must have 4 coordinates"
    return norm_boxes


def fss_confidence_map(state: Dict, region: Tuple[int, int, int, int], h: int, w: int) -> np.ndarray:
    assert region[0] < region[2] and region[1] < region[3], "query region must be non-empty"
    assert h > 0 and w > 0, "tile size must be positive"
    qx0, qy0, qx1, qy1 = region
    logits = state.get("masks_logits")
    if logits is None:
        logits = state.get("masks")
    if logits is None or len(logits) == 0:
        conf_query = np.zeros((qy1 - qy0, qx1 - qx0), dtype=np.float32)
    else:
        logits_f = logits.cpu().float() if isinstance(logits, torch.Tensor) else torch.tensor(
            np.asarray(logits), dtype=torch.float32)
        canvas_conf = torch.max(logits_f[:, 0], dim=0)[0]
        mn, mx = canvas_conf.min().item(), canvas_conf.max().item()
        if mx > 1.0 or mn < 0.0:
            canvas_conf = torch.sigmoid(canvas_conf)
        elif mx > mn:
            canvas_conf = (canvas_conf - mn) / (mx - mn)
        conf_query = canvas_conf[qy0:qy1, qx0:qx1].numpy()
    resized = PILImage.fromarray((conf_query * 255).astype(np.uint8)).resize((w, h), PILImage.Resampling.BILINEAR)
    return np.array(resized).astype(np.float32) / 255.0
