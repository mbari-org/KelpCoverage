import argparse
from typing import List, Optional, Tuple

from PIL import Image

from fss_stitch.geometry import apply_crop
from fss_stitch.model import SupportRegion
from fss_stitch.select import select_bboxes, select_region


def _fully_interactive(support_img: Image.Image, backend: str) -> Tuple[Optional[list], List[list]]:
    assert support_img.width > 0, "support image must be non-empty"
    assert backend, "backend must be set"
    print("\n── Step 1/2: Support crop (optional) ──────────────────────────")
    print("  Draw a region to zoom in on the area of interest.")
    print("  Close or press Enter WITHOUT drawing to use the full image.")
    support_crop = select_region(support_img, "STEP 1 — Support crop (optional)", optional=True)

    print("\n── Step 2/2: Bounding box(es) ─────────────────────────────────")
    view_img = apply_crop(support_img, support_crop) if support_crop else support_img
    bboxes_on_view = select_bboxes(view_img, label="support", backend=backend)
    if not support_crop:
        return support_crop, bboxes_on_view
    ox, oy = int(support_crop[0]), int(support_crop[1])
    return support_crop, [[b[0]+ox, b[1]+oy, b[2]+ox, b[3]+oy] for b in bboxes_on_view]


def _from_flags(args: argparse.Namespace, support_img: Image.Image,
                query_img: Optional[Image.Image]) -> Tuple[Optional[list], List[list], Optional[list]]:
    assert args.support, "--support is required here"
    assert support_img.width > 0, "support image must be non-empty"
    if args.support_bbox:
        bboxes = [list(b) for b in args.support_bbox]
        print(f"Using {len(bboxes)} bbox(es) from CLI.")
    else:
        print("\nNo --support-bbox — opening interactive bbox window.")
        bboxes = select_bboxes(support_img, backend=args.backend)

    query_crop: Optional[list]
    support_crop = list(args.support_crop) if args.support_crop else (
        select_region(support_img, "Support crop region") if args.interactive_support_crop else None
    )
    if args.query_crop:
        query_crop = list(args.query_crop)
    elif args.interactive_query_crop and query_img:
        query_crop = select_region(query_img, "Query crop — zoom in on region of interest")
    else:
        query_crop = None
    return support_crop, bboxes, query_crop


def collect_single(args: argparse.Namespace, support_img: Image.Image,
                   query_img: Optional[Image.Image]) -> Tuple[SupportRegion, Optional[list]]:
    assert args.support, "--support is required here"
    assert args.backend, "backend must be set"
    if not args.support_bbox and not args.support_crop:
        support_crop, bboxes = _fully_interactive(support_img, args.backend)
        query_crop = None
    else:
        support_crop, bboxes, query_crop = _from_flags(args, support_img, query_img)
    return SupportRegion(image_path=args.support, crop_xyxy=support_crop, bboxes_xyxy=bboxes), query_crop
