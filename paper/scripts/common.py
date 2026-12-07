"""Helpers shared by the paper scripts.

File handling is plain Python and Pillow. The model runners import torch and
kelp_coverage lazily, so the analysis and figure scripts that only read saved
outputs run without a GPU stack.
"""

import contextlib
import gc
import glob
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None

MASK_SUFFIXES = ("_kelp_mask", "_mask", "_overlay", "_water_mask")
IMAGE_EXTS = (".jpg", ".jpeg", ".png")
FRAME_EXTS = (".JPG", ".jpg", ".jpeg", ".png", ".PNG")

# Seed-point fallback for a tile with no water-coloured seed point:
# mean L* above and mean LAB distance below these -> water, else kelp.
FALLBACK_BRIGHTNESS = 100.0
FALLBACK_DISTANCE = 55.0


# -- names and paths ---------------------------------------------------------

def canonical(stem: str) -> str:
    """Strip the suffix a run appends, so masks and overlays match the frame stem."""
    for suf in MASK_SUFFIXES:
        if stem.endswith(suf):
            stem = stem[: -len(suf)]
    return stem


def slug(text: str) -> str:
    return "".join(c if c.isalnum() else "_" for c in text)[:40]


def split_spec(spec: str) -> Tuple[str, str]:
    """'NAME=PATH' -> (NAME, PATH); exits on a malformed spec."""
    name, _, pattern = spec.partition("=")
    if not name or not pattern:
        sys.exit(f"--method must be NAME=DIR, got {spec!r}")
    return name, pattern


def _image_files(pattern: str) -> Iterable[Path]:
    for base in glob.glob(pattern) or [pattern]:
        b = Path(base)
        if b.is_dir():
            yield from (q for q in b.rglob("*") if q.suffix.lower() in IMAGE_EXTS)


def index_masks(spec: str) -> Tuple[str, Dict[str, Path]]:
    """'NAME=DIR' -> (NAME, {stem: mask}); bare masks only, overlays skipped."""
    name, pattern = split_spec(spec)
    found: Dict[str, Path] = {}
    for q in _image_files(pattern):
        if "_overlay" not in q.name:
            found.setdefault(canonical(q.stem), q)
    return name, found


def index_display(spec: str) -> Tuple[str, Dict[str, Path]]:
    """'NAME=DIR' -> (NAME, {stem: file}); an *_overlay file wins over the bare mask."""
    name, pattern = split_spec(spec)
    found: Dict[str, Path] = {}
    for q in _image_files(pattern):
        key = canonical(q.stem)
        if key not in found or "_overlay" in q.name:
            found[key] = q
    return name, found


def find_original(roots: Iterable[str], stem: str) -> Optional[Path]:
    """First frame named <stem>.<ext> under any root (searched recursively)."""
    for root in roots:
        r = Path(root)
        if not r.is_dir():
            continue
        for ext in FRAME_EXTS:
            hits = sorted(r.rglob(stem + ext))
            if hits:
                return hits[0]
    return None


def read_stems(paths: Iterable[str]) -> List[str]:
    """Frame stems from text files, one per line; blank lines and # comments skipped."""
    stems: List[str] = []
    for f in paths:
        for line in Path(f).read_text().splitlines():
            s = line.strip()
            if s and not s.startswith("#"):
                stems.append(canonical(Path(s).stem))
    return list(dict.fromkeys(stems))


def list_frames(image_dir: Optional[str], extra: Iterable[str] = ()) -> List[Path]:
    """Explicit paths plus every .JPG/.jpg in image_dir, missing ones reported."""
    paths = [Path(p) for p in extra]
    if image_dir:
        d = Path(image_dir)
        paths += sorted(list(d.glob("*.JPG")) + list(d.glob("*.jpg")))
    for p in paths:
        if not p.exists():
            print(f"  ! not found: {p}")
    return [p for p in paths if p.exists()]


# -- images and masks --------------------------------------------------------

def load_small(path: Path, target_w: int, oversample: int = 2) -> Image.Image:
    """Open a frame already downscaled; JPEG draft mode skips the full 42 MP decode."""
    im: Image.Image = Image.open(path)
    with contextlib.suppress(AttributeError, ValueError, OSError):
        im.draft("RGB", (target_w * oversample, target_w * oversample))
    im = im.convert("RGB")
    im.thumbnail((target_w * oversample, target_w * oversample), Image.Resampling.BILINEAR)
    return im


def read_mask(path: Path) -> np.ndarray:
    """Boolean mask, True wherever the stored PNG is non-zero."""
    return np.asarray(Image.open(path).convert("L")) > 0


def coverage_pct(path: Path) -> float:
    m = read_mask(path)
    return float(m.sum()) / m.size * 100.0


def save_kelp_mask(water: np.ndarray, path: Path) -> None:
    """Write a pipeline water mask (True = water) as a kelp mask PNG (kelp = 255)."""
    Image.fromarray(((~water) * 255).astype(np.uint8)).save(path)


def save_red_overlay(image: np.ndarray, water: np.ndarray, path: Path) -> None:
    """Kelp blended 55% red over the frame, the form every method's overlay uses."""
    import cv2
    kelp = ~water
    ov = image.copy()
    if kelp.any():
        ov[kelp] = (0.45 * ov[kelp] + 0.55 * np.array([255, 0, 0])).astype(np.uint8)
    cv2.imwrite(str(path), cv2.cvtColor(ov, cv2.COLOR_RGB2BGR))


# -- GPU runners -------------------------------------------------------------

def device_name() -> str:
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


def flush_gpu() -> None:
    """Collect garbage and release cached CUDA blocks between runs."""
    import torch
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def load_sam3(checkpoint: str, device: str, prompt: str, threshold: float) -> Any:
    """SAM3 in text mode with the prompt and confidence threshold set explicitly."""
    from kelp_coverage.models.loader import load_model
    from kelp_coverage.pipeline import configure_model
    model = load_model("sam3", checkpoint, device)
    configure_model(model, "text", prompt, threshold, None)
    return model


def set_sam3_prompt(model: Any, prompt: str, threshold: float) -> None:
    from kelp_coverage.pipeline import configure_model
    configure_model(model, "text", prompt, threshold, None)


def run_sam3_text(
    image_path: str, model: Any, device: str, slice_size: int, slice_overlap: float, merge: str,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """One SAM3 text pass. Returns (image, water mask, kelp coverage %).

    Tiles are merged in water space. "AND" there is the union of the per-tile
    target detections, the right reading of a foreground prompt such as
    "giant kelp"; "OR" is their intersection, which drops canopy along tile
    seams. The survey run uses foreground_merge(prompt); the prompt sweep uses
    "OR" for every prompt.
    """
    import torch
    from kelp_coverage.core.color import load_image
    from kelp_coverage.core.mask import calculate_coverage, reconstruct_mask_gpu
    from kelp_coverage.pipeline import process_image

    image = load_image(image_path)
    unused_lab = torch.tensor([50.0, 0.0, 0.0], device=device)
    results, info = process_image(image_path, model, unused_lab, device, slice_size=slice_size,
                                  slice_overlap=slice_overlap, image=image)
    water = reconstruct_mask_gpu(results, info, device, merge)
    return image, water.cpu().numpy(), calculate_coverage(water)


def foreground_merge(prompt: str) -> str:
    """Tile merge for a prompt: "OR" for background prompts ("water"), else "AND"."""
    from kelp_coverage.models.sam3_masks import is_background_prompt
    return "OR" if is_background_prompt(prompt) else "AND"


def _fallback_tile(lab: Any, water_lab: Any, device: str, shape: Tuple[int, int]) -> Any:
    """All-water or all-kelp for a tile with no seed point, from its mean colour."""
    import torch
    brightness = lab[:, :, 0].mean().item()
    distance = torch.linalg.norm(lab - water_lab, dim=2).mean().item()
    is_water = brightness > FALLBACK_BRIGHTNESS and distance < FALLBACK_DISTANCE
    return (torch.ones if is_water else torch.zeros)(shape, dtype=torch.bool, device=device)


def _seed_tiles(
    info: Dict, lab_tensor: Any, water_lab: Any, device: str, slice_size: int,
) -> Tuple[List[Any], List[Tuple[int, np.ndarray, np.ndarray]]]:
    """Per tile: a shortcut / fallback mask, or a pending (index, tile, points) for SAM."""
    import torch
    from kelp_coverage import config as cfg
    from kelp_coverage.core.candidates import check_shortcut_condition, select_prompt_points
    from kelp_coverage.pipeline import lab_slice

    results: List[Any] = [None] * len(info["img_list"])
    pending: List[Tuple[int, np.ndarray, np.ndarray]] = []
    for i, tile in enumerate(info["img_list"]):
        shape = (tile.shape[0], tile.shape[1])
        lab = lab_slice(lab_tensor, info["img_starting_pts"][i], shape, 0)
        points, diag = select_prompt_points(
            lab, water_lab, num_points=cfg.NUM_POINTS, threshold=cfg.THRESHOLD, grid_size=cfg.GRID_SIZE,
            std_threshold=cfg.UNIFORMITY_STD_THRESHOLD, slice_size=slice_size, return_diagnostics=True)
        shortcut, _, _ = check_shortcut_condition(diag or {}, cfg.UNIFORM_GRID_THRESH, cfg.WATER_GRID_THRESH)
        if shortcut:
            results[i] = torch.ones(shape, dtype=torch.bool, device=device)
        elif points is None or len(points) == 0:
            results[i] = _fallback_tile(lab, water_lab, device, shape)
        else:
            pending.append((i, tile, points))
    return results, pending


def _seed_pass(
    image: np.ndarray, model: Any, lab_tensor: Any, water_lab: Any, device: str,
    slice_size: int, slice_overlap: float, batch: int,
) -> Tuple[List[Tuple[Any, np.ndarray, np.ndarray]], Dict]:
    """One tiled seed-point pass, in the (mask, points, boxes) form reconstruct_mask_gpu reads."""
    from kelp_coverage.core.slicing import slice_image

    info = slice_image(image, slice_size, slice_overlap, 0)
    masks, pending = _seed_tiles(info, lab_tensor, water_lab, device, slice_size)
    for b in range(0, len(pending), batch):
        chunk = pending[b:b + batch]
        tensor, sizes = model.preprocess([tile for _, tile, _ in chunk])
        embeddings = model.encode(tensor)
        for j, (idx, tile, pts) in enumerate(chunk):
            masks[idx] = model.decode(embeddings[j].unsqueeze(0), pts, tile.shape[:2], sizes[j]).to(device)
    no_boxes = np.empty((0, 4))
    return [(m, np.array([]), no_boxes) for m in masks], info


def run_seed_point(
    image_path: str, model: Any, device: str, water_lab: Any, slice_size: int, slice_overlap: float,
    batch: int, coarse_size: Optional[int],
) -> Tuple[np.ndarray, np.ndarray, float]:
    """The seed-point (colour-seeded MobileSAM) baseline used in the paper.

    Two passes, fine tiles merged with OR and coarse tiles with AND, combined by
    merge_hierarchical_masks; coarse_size=None runs the fine pass alone. A tile
    the colour shortcut marks as open water skips SAM, and a tile with no seed
    point falls back to all-water or all-kelp on its mean colour, so a tile of
    dense canopy with no visible water is counted as kelp. (`kelp-coverage
    analyze` marks such a tile water.)
    """
    from kelp_coverage.core.color import load_image, rgb_to_lab_gpu
    from kelp_coverage.core.mask import calculate_coverage, merge_hierarchical_masks, reconstruct_mask_gpu

    image = load_image(image_path)
    lab_tensor = rgb_to_lab_gpu(image, device)
    fine = _seed_pass(image, model, lab_tensor, water_lab, device, slice_size, slice_overlap, batch)
    water = reconstruct_mask_gpu(fine[0], fine[1], device, "OR")
    if coarse_size:
        coarse = _seed_pass(image, model, lab_tensor, water_lab, device, coarse_size, slice_overlap, batch)
        coarse_water = reconstruct_mask_gpu(coarse[0], coarse[1], device, "AND")
        water = merge_hierarchical_masks(water, coarse_water, lab_tensor, water_lab)
    coverage = calculate_coverage(water)
    out = water.cpu().numpy()
    del water, lab_tensor
    flush_gpu()
    return image, out, coverage
