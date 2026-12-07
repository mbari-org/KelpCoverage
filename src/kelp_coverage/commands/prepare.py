import argparse
import os
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    pass


def run(args: argparse.Namespace) -> None:
    from kelp_coverage.io.tator_csv import prepare_tator_csv_file
    assert args.export_csv and args.site, "export CSV and site are required"
    if not os.path.isfile(args.export_csv):
        raise SystemExit(f"File not found: {args.export_csv}")
    output = args.output or f"tator_{args.site.lower()}_prepared.csv"
    prepare_tator_csv_file(args.export_csv, args.site, output)
