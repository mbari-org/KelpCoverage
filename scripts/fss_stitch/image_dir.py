import sys
from pathlib import Path
from typing import List, Optional, Tuple

from PIL import Image

from fss_stitch.geometry import apply_crop
from fss_stitch.model import SupportRegion
from fss_stitch.select import select_bboxes, select_center_fixed_crop

_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp"}


def _list_images(image_dir: str) -> List[Path]:
    assert image_dir, "image_dir must be non-empty"
    files = sorted(p for p in Path(image_dir).iterdir() if p.suffix.lower() in _IMAGE_EXTENSIONS)
    if not files:
        print(f"No images found in {image_dir}")
        sys.exit(1)
    print(f"Found {len(files)} image(s) in {image_dir}")
    print("  Available: " + ", ".join(p.name for p in files))
    assert all(p.is_file() for p in files)
    return files


def _collect_one(path: Path, img: Image.Image, crop_in_img: int, slot_num: int, n_slots: int,
                 crop_wh: Tuple[int, int], backend: str) -> SupportRegion:
    assert 1 <= slot_num <= n_slots, "slot number out of range"
    assert crop_in_img >= 1, "crop counter starts at 1"
    crop_w, crop_h = crop_wh
    suffix = f" (crop #{crop_in_img})" if crop_in_img > 1 else ""
    label = f"Support {slot_num}/{n_slots} — {path.name}{suffix}"
    print(f"\n── Support {slot_num}/{n_slots}: {path.name}{suffix}"
          f"  ({img.width}×{img.height}) ──")
    print(f"  Step 1 — place {crop_w}×{crop_h} crop (click to center on target)")
    crop = select_center_fixed_crop(img, crop_w, crop_h, label, backend)

    print("  Step 2 — draw bounding box(es) around the target in the crop")
    bboxes_in_crop = select_bboxes(apply_crop(img, crop), label=f"support {slot_num}", backend=backend)
    ox, oy = crop[0], crop[1]
    bboxes_orig = [[b[0]+ox, b[1]+oy, b[2]+ox, b[3]+oy] for b in bboxes_in_crop]
    return SupportRegion(image_path=str(path), crop_xyxy=crop, bboxes_xyxy=bboxes_orig)


def _wants_another(path: Path, remaining: int) -> bool:
    assert remaining > 0, "only asked while slots remain"
    assert path.name, "path must name a file"
    ans = input(
        f"\n  Add another crop from {path.name}? "
        f"({remaining} slot(s) remaining) [y/N]: "
    ).strip().lower()
    return ans in ("y", "yes")


def process_image_dir(image_dir: str, n_slots: int, crop_w: int, crop_h: int, backend: str) -> List[SupportRegion]:
    assert n_slots > 0, "n_slots must be positive"
    assert crop_w > 0 and crop_h > 0, "crop size must be positive"
    regions: List[SupportRegion] = []
    for path in _list_images(image_dir):
        if len(regions) >= n_slots:
            break
        img = Image.open(path).convert("RGB")
        for crop_in_img in range(1, n_slots + 1):
            regions.append(_collect_one(path, img, crop_in_img, len(regions) + 1, n_slots, (crop_w, crop_h), backend))
            remaining = n_slots - len(regions)
            if remaining <= 0 or not _wants_another(path, remaining):
                break

    if len(regions) < n_slots:
        print(f"\nWarning: only {len(regions)} support region(s) collected "
              f"(layout expects {n_slots}).")
    return regions


def validation_query(regions: List[SupportRegion], tile_size: int) -> Tuple[Optional[str], Optional[list]]:
    assert regions and regions[0].crop_xyxy, "validation needs a cropped first support region"
    assert tile_size > 0, "tile_size must be positive"
    qx0, qy0 = regions[0].crop_xyxy[0], regions[0].crop_xyxy[1]
    query_crop = [qx0, qy0, qx0 + tile_size, qy0 + tile_size]
    print(f"\n── Validation query crop: {query_crop}  ({tile_size}×{tile_size})")
    print("   Same top-left as support[0] — in the saved canvas the top-left")
    print("   support slot should overlay exactly on the top-left of the query.")
    return regions[0].image_path, query_crop
