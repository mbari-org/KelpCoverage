import argparse
import os
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    pass
from kelp_coverage.io.pixel_values import save_pixel_values


def run(args: argparse.Namespace) -> None:
    assert args.tator_csv, "--tator-csv must be non-empty"
    from kelp_coverage.io.tator_download import download_images_and_get_pixels
    assert args.images == -1 or args.images > 0, "--images must be -1 or positive"
    os.makedirs("results", exist_ok=True)
    os.makedirs("images", exist_ok=True)
    loc_to_pixel = download_images_and_get_pixels(
        file_path=args.tator_csv,
        tator_token=args.tator_token,
        images_dir="images",
        images_per_location=args.images,
        start_idx=args.start_idx,
        end_idx=args.end_idx,
        visualize=args.visualize,
    )
    save_pixel_values(loc_to_pixel, os.path.join("results", "pixel_values.csv"))
