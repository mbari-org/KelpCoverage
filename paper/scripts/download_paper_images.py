#!/usr/bin/env python3
"""Download the frames the paper uses from Tator.

The lists in paper/data/tator/ carry each frame's Tator $id and $name:
paper_frames.csv (comparison, threshold-map, prompt-sweep and FSS frames,
tagged by purpose) and survey_frames.csv (the 476-frame Seymour survey).
Frames land in images/<part1>/<part2>/, e.g.
images/trinity-2/20250319T181643/, the layout `kelp-coverage setup` uses.

  python paper/scripts/download_paper_images.py --check
  python paper/scripts/download_paper_images.py --tator-token "$TATOR_TOKEN"
  python paper/scripts/download_paper_images.py --tator-token "$TATOR_TOKEN" --survey
  python paper/scripts/download_paper_images.py --tator-token "$TATOR_TOKEN" --purpose fss_query

The download also measures each flight's water colour and writes it to
--pixel-csv; the values the paper used are in paper/data/pixel_values.csv.
"""

import argparse
import csv
import os
import sys
import tempfile
from pathlib import Path
from typing import Dict, List

DATA = Path(__file__).resolve().parents[1] / "data" / "tator"


def read_list(path: Path) -> List[Dict[str, str]]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def select(args: argparse.Namespace) -> List[Dict[str, str]]:
    rows = [r for r in read_list(Path(args.list))
            if not args.purpose or set(args.purpose) & set(r.get("purpose", "").split(";"))]
    if args.survey:
        rows += read_list(DATA / "survey_frames.csv")
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--list", default=str(DATA / "paper_frames.csv"), help="Tator list with $id and $name")
    ap.add_argument("--purpose", nargs="*", default=None,
                    help="only these purposes: comparison threshold_map prompt_kelp prompt_species fss_query fss_exemplar")
    ap.add_argument("--survey", action="store_true", help="also download the 476 survey frames (about 9 GB)")
    ap.add_argument("--tator-token", default=os.environ.get("TATOR_TOKEN"), help="default: $TATOR_TOKEN")
    ap.add_argument("--images-dir", default="images")
    ap.add_argument("--pixel-csv", default="results/pixel_values.csv", help="where the water colours are written")
    ap.add_argument("--check", action="store_true", help="list what would be downloaded and stop")
    args = ap.parse_args()

    rows = select(args)
    have = [r for r in rows if (Path(args.images_dir) / Path(*r["$name"].split("_")[:2]) / r["$name"]).exists()]
    print(f"{len(rows)} frame(s) selected, {len(have)} already under {args.images_dir}/")
    if args.check:
        for r in rows:
            print(f"  {r['$id']:>8}  {r['$name']}  {r.get('purpose', 'survey')}")
        return
    if not args.tator_token:
        sys.exit("A Tator token is required (--tator-token or $TATOR_TOKEN); --check works without one.")

    from kelp_coverage.io.pixel_values import save_pixel_values
    from kelp_coverage.io.tator_download import download_images_and_get_pixels

    with tempfile.TemporaryDirectory() as td:
        subset = Path(td) / "frames.csv"
        with open(subset, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["$id", "$name"], extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)
        result = download_images_and_get_pixels(file_path=str(subset), tator_token=args.tator_token,
                                                images_dir=args.images_dir, images_per_location=-1)
    Path(args.pixel_csv).parent.mkdir(parents=True, exist_ok=True)
    save_pixel_values(result, args.pixel_csv)
    print(f"\nframes under {args.images_dir}/, water colours in {args.pixel_csv}")


if __name__ == "__main__":
    main()
