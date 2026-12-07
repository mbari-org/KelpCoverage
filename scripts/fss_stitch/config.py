import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from fss_stitch.model import CANVAS_SIZE, SupportRegion


def _support_regions(entries: List[Dict[str, Any]]) -> List[SupportRegion]:
    assert isinstance(entries, list), "'support' must be a list"
    assert all("image" in s for s in entries), "every support entry needs an 'image'"
    regions = []
    for s in entries:
        bboxes = s.get("bboxes") or ([s["bbox"]] if "bbox" in s else [])
        regions.append(SupportRegion(image_path=s["image"], crop_xyxy=s.get("crop"), bboxes_xyxy=bboxes))
    return regions


def _query(query: Any) -> Tuple[Optional[str], Optional[list]]:
    assert query is None or isinstance(query, (str, dict)), "'query' must be a path or an object"
    if query is None:
        return None, None
    if isinstance(query, str):
        return query, None
    result = query.get("image"), query.get("crop")
    assert result[0] is None or isinstance(result[0], str), "query 'image' must be a path"
    return result


def load_config(config_path: str) -> Dict[str, Any]:
    assert config_path, "config_path must be non-empty"
    with open(config_path) as f:
        cfg = json.load(f)
    assert isinstance(cfg, dict), "config must be a JSON object"
    query_path, query_crop = _query(cfg.get("query"))

    name = cfg.get("name")
    output_path = cfg.get("output")
    if output_path is None and name:
        out_dir = Path(name)
        out_dir.mkdir(parents=True, exist_ok=True)
        output_path = str(out_dir / "stitched.jpg")

    return {
        "name":            name,
        "layout":          cfg.get("layout", "auto"),
        "support_regions": _support_regions(cfg.get("support", [])),
        "query_path":      query_path,
        "query_crop":      query_crop,
        "canvas_size":     cfg.get("canvas_size",  CANVAS_SIZE),
        "support_ratio":   cfg.get("support_ratio", None),
        "output_path":     output_path,
    }


def auto_output_path(support_regions: List[SupportRegion], name: Optional[str]) -> str:
    assert name or support_regions, "need a name or at least one support region"
    out_dir = Path(name) if name else Path(f"{Path(support_regions[0].image_path).stem}__canvas")
    out_dir.mkdir(parents=True, exist_ok=True)
    result = str(out_dir / "stitched.jpg")
    assert out_dir.is_dir()
    return result
