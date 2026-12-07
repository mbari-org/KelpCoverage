import json
import os
from typing import Any, Dict, List, Optional, Tuple
import torch
from tqdm import tqdm
from kelp_coverage import config as cfg
from kelp_coverage.core.color import convert_opencv_lab
from kelp_coverage.models.loader import SegmentationModel
from kelp_coverage.models.sam3 import SAM3Model
from kelp_coverage.pipeline.params import MergeParams, OutputParams, SliceParams
from kelp_coverage.pipeline.image import Metadata, analyze_image


def _load_checkpoint(json_path: str) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    assert json_path.endswith(".json"), "checkpoint must be a .json file"
    if not os.path.exists(json_path):
        return {}, {}
    try:
        with open(json_path) as f:
            data = json.load(f)
        results = {r["image_name"]: r for r in data.get("results", [])}
    except (json.JSONDecodeError, KeyError):
        print("Warning: could not parse existing results.json; starting fresh.")
        return {}, {}
    assert isinstance(data, dict), "results.json must contain an object"
    return results, data


def _write_checkpoint(json_path: str, results: Dict[str, Any], out: OutputParams, existing_top: Dict[str, Any]) -> None:
    assert json_path.endswith(".json"), "checkpoint must be a .json file"
    assert os.path.isdir(os.path.dirname(json_path) or "."), "checkpoint directory must exist"
    output = {
        "command":  existing_top.get("command", out.command_str),
        "run_args": existing_top.get("run_args", out.run_args),
        "results":  list(results.values()),
    }
    with open(json_path, "w") as f:
        json.dump(output, f, indent=4)


def _metadata_column(df: Any, name: str) -> List[Any]:
    assert len(df.columns) > 0, "metadata table has no columns"
    assert name, "column name must be non-empty"
    return list(df[name].values) if name in df.columns else [None] * len(df)


def _load_tator_metadata(tator_csv: Optional[str]) -> Metadata:
    assert tator_csv is None or isinstance(tator_csv, str), "tator_csv must be a path"
    if not tator_csv or not os.path.exists(tator_csv):
        return {}
    import pandas as pd
    df = pd.read_csv(tator_csv, low_memory=False)
    if "$name" not in df.columns:
        return {}
    df = df.drop_duplicates(subset="$name", keep="first")
    columns = zip(_metadata_column(df, "$id"), _metadata_column(df, "latitude"), _metadata_column(df, "longitude"))
    metadata = dict(zip(df["$name"], columns))
    assert len(metadata) == len(df), "duplicate image names in metadata"
    return metadata


def _log_error(run_dir: str, image_path: str, error: Exception) -> None:
    assert os.path.isdir(run_dir), "run_dir must exist"
    assert image_path, "image_path must be non-empty"
    print(f"ERROR processing {os.path.basename(image_path)}: {error}")
    with open(os.path.join(run_dir, "error_log.txt"), "a") as f:
        f.write(f"{image_path}: {error}\n")


def process_site(
    image_paths: List[str], model: SegmentationModel, water_lab: torch.Tensor, device: str,
    p: SliceParams, m: MergeParams, out: OutputParams,
) -> None:
    assert water_lab.shape == (3,), "water_lab must be (3,)"
    assert out.run_dir, "run_dir must be non-empty"
    os.makedirs(os.path.join(out.run_dir, "masks"), exist_ok=True)
    os.makedirs(os.path.join(out.run_dir, "visualizations"), exist_ok=True)
    json_path = os.path.join(out.run_dir, "results.json")
    results, existing_top = _load_checkpoint(json_path)
    metadata = _load_tator_metadata(out.tator_csv)
    unsaved = 0
    try:
        for image_path in (image_paths if out.verbose else tqdm(image_paths, desc=f"Processing {out.site_name}")):
            image_name = os.path.basename(image_path)
            if not out.overwrite and image_name in results:
                continue
            try:
                results[image_name] = analyze_image(image_path, model, water_lab, device, p, m, out, metadata)
            except Exception as e:
                _log_error(out.run_dir, image_path, e)
                continue
            unsaved += 1
            if unsaved >= cfg.CHECKPOINT_INTERVAL:
                _write_checkpoint(json_path, results, out, existing_top)
                unsaved = 0
    finally:
        if unsaved > 0:
            _write_checkpoint(json_path, results, out, existing_top)


def configure_model(
    model: SegmentationModel, sam3_mode: Optional[str], text_prompt: Optional[str],
    score_threshold: Optional[float], fss_stitch_json: Optional[str],
) -> None:
    if not isinstance(model, SAM3Model):
        return
    assert sam3_mode is None or sam3_mode in cfg.SAM3_MODES, f"unknown SAM3 mode '{sam3_mode}'"
    assert score_threshold is None or 0.0 <= score_threshold <= 1.0, "score_threshold must be in [0, 1]"
    if sam3_mode is not None:
        model.mode = sam3_mode
    if text_prompt:
        model.text_prompt = text_prompt
    if score_threshold is not None:
        model.score_threshold = score_threshold
        model.processor.confidence_threshold = score_threshold
    if model.mode == "fss":
        if not fss_stitch_json:
            raise ValueError("--fss-stitch-json is required when --sam3-mode fss is set.")
        model.init_fss_support(fss_stitch_json)


def run_analysis(
    image_paths: List[str], model: SegmentationModel, water_lab_opencv: Tuple[int, int, int],
    p: SliceParams, m: MergeParams, out: OutputParams,
) -> None:
    assert image_paths, "image_paths must be non-empty"
    assert len(water_lab_opencv) == 3, "water_lab_opencv must be (L, A, B)"
    device = model.device
    water_lab = convert_opencv_lab(*water_lab_opencv, device=device)
    process_site(image_paths, model, water_lab, device, p, m, out)
