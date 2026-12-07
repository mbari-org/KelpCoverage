import argparse
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    pass


def run(args: argparse.Namespace) -> None:
    assert args.coverage_data, "--coverage-data must be non-empty"
    from kelp_coverage.io.heatmap import generate_heatmap
    assert args.grid_size > 0, "--grid-size must be positive"
    generate_heatmap(
        coverage_json=args.coverage_data,
        output_path=args.output,
        grid_cell_size=args.grid_size,
        show_grid_values=args.show_grid_values,
        show_points=args.show_points,
        show_point_labels=args.show_point_labels,
    )
