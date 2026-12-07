# Reference

[Back to README](../README.md)

Run `kelp-coverage <command> --help` for the same information from the command line.

## Input

- Image file names start with `<site>_<YYYYMM>_`, e.g. `Seymour_202302_DSC00981.JPG`. `prepare-csv` produces these
  names from a Tator export.
- Images are stored in `images/<site>/<YYYYMM>/` under the working directory. `setup` creates this layout.
- The Tator CSV needs the columns `$id`, `$name`, `latitude`, `longitude` (and `$section_name` for `prepare-csv`).
- `results/pixel_values.csv` holds the water color per survey. `setup` writes it; `analyze` adds any survey that is
  missing.

## Commands

### `prepare-csv`

```bash
kelp-coverage prepare-csv <tator_export.csv> <site> [-o output.csv]
```

Keeps rows whose `$section_name` (e.g. `2023/02/Seymour`) contains `<site>` and renames `$name` from
`DSC00981.JPG` to `Seymour_202302_DSC00981.JPG`. Default output: `tator_<site>_prepared.csv`.

### `setup`

Downloads images from Tator and writes `results/pixel_values.csv`.

| Option | Default | Meaning |
|---|---|---|
| `--tator-csv` | `tator_data.csv` | Prepared Tator CSV |
| `--tator-token` | required | Tator API token |
| `--images` | `-1` (all) | Images to download per survey |
| `--start-idx`, `--end-idx` | none | Row range per survey (sorted by `$id`) |
| `--visualize` | off | Show LAB histograms per survey |

### `analyze`

Segments images and writes masks and `results.json`. Processes every survey in `results/pixel_values.csv` unless
`--site` is given. Images already in `results.json` are skipped, so an interrupted run can be restarted.

Method-specific options: [SAM3](sam3.md#options), [seed-point SAM](seed_point.md#options).

| Option | Default | Meaning |
|---|---|---|
| `--site` | all | One survey, e.g. `Seymour_202302` |
| `--tator-csv` | none | Prepared Tator CSV; needed for GPS (and therefore heatmaps) |
| `--run-name` | hash of settings | Name of the results folder |
| `--images` | all | Comma-separated file names to process |
| `--count` | `-1` (all) | Random subset size per survey |
| `--overwrite` | off | Reprocess images already in `results.json` |
| `--pixel-csv` | `pixel_values.csv` | Water-color file name inside `results/` |
| `--model-name` | `mobile_sam` | `mobile_sam` (seed-point SAM) or `sam3` |
| `--sam-checkpoint` | auto | Model weights; downloaded automatically if not given |
| `--downsample-factor` | `1` | Divide image size by this before processing |
| `--clahe` | off | Contrast-equalize images before processing |
| `--slice-size` | `1024` | Tile size (px) |
| `--slice-overlap` | `0.2` | Tile overlap fraction |
| `--padding` | `0` | Border added around each tile (px) |
| `--hierarchical` / `--no-hierarchical` | on | Add a coarse pass and merge it with the fine pass |
| `--hierarchical-slice-size` | `4096` | Coarse-pass tile size (px) |
| `--use-erosion-merge` / `--no-...` | on | Erode the coarse kelp mask before merging |
| `--erosion-kernel-size` | `51` | Erosion kernel (px) |
| `--use-color-validation` / `--no-...` | on | Color-check pixels the two passes disagree on |
| `--merge-color-threshold` | `15` | Min a*b* distance from water to keep as kelp |
| `--merge-lightness-threshold` | `75` | Max L* to keep as kelp |
| `--sunglint-margin` | `20` | L* above the water color treated as foam/glint and set to water; `0` disables |
| `--generate-overlay` | off | Save a kelp overlay (and `_sunglint.png` when glint was removed) |
| `--generate-coarse-slice-viz` | off | Save the coarse-pass tile grid |
| `--generate-erosion-viz` | off | Save the coarse mask before/after erosion |
| `--slice-viz-max-size` | `256` | Thumbnail size in tile grids (px) |
| `--verbose`, `-v` | off | Detailed progress output |

### `debug-slice`

Point-selection figures for seed-point SAM; see [seed_point.md](seed_point.md#debugging-point-selection).

### `heatmap`

Grids the survey area, averages coverage per cell (weighted by area), and saves two maps: `_normalized.png` (color
scale fitted to the data) and `_fixed.png` (0-100%).

<img src="img/heatmap_example.png" width="80%">

Seymour, 2025-06-18, normalized color scale.

| Option | Default | Meaning |
|---|---|---|
| `--coverage-data` | required | `results.json` from `analyze` |
| `--output` | `results/heatmap/<site>_heatmap` | Output path stem |
| `--grid-size` | `30` | Cell size in Web Mercator units (roughly 0.8 m each at 37° N) |
| `--show-grid-values` | off | Print coverage in each cell |
| `--show-points` | off | Mark image locations |
| `--show-point-labels` | off | Label image locations |

## Output

```text
images/<site>/<YYYYMM>/                 downloaded images
results/
  pixel_values.csv                      water color per survey (OpenCV LAB)
  <site>/<YYYYMM>/<run-name>/
    results.json                        command, settings, per-image coverage
    masks/<image>_kelp_mask.png         white = kelp
    visualizations/                     optional figures
    error_log.txt                       images that failed, if any
  heatmap/<site>_heatmap_normalized.png
  heatmap/<site>_heatmap_fixed.png
  debug/                                debug-slice figures
```

Each entry in `results.json`:

```json
{"image_name": "Seymour_202302_DSC00981.JPG", "image_id": 162986,
 "latitude": 36.95, "longitude": -121.94, "coverage_percentage": 12.4}
```

## Python API

```python
from kelp_coverage.core.color import convert_opencv_lab
from kelp_coverage.core.mask import calculate_coverage, reconstruct_mask_gpu
from kelp_coverage.models.loader import load_model
from kelp_coverage.pipeline import configure_model, process_image

model = load_model("mobile_sam", "mobile_sam.pt", "cpu")
# SAM3 instead:
# model = load_model("sam3", "facebook/sam3", "cuda")
# configure_model(model, "text", "giant kelp", 0.2, None)

water_lab = convert_opencv_lab(143, 120, 125, "cpu")      # L, A, B from results/pixel_values.csv
results, slice_info = process_image("image.JPG", model, water_lab, "cpu")
water_mask = reconstruct_mask_gpu(results, slice_info, "cpu", "OR")
print(calculate_coverage(water_mask))
```

`examples/segment_image.py` is a complete version of this.

| Module | Main functions |
|---|---|
| `models.loader` | `load_model(name, checkpoint, device)` |
| `models.sam3` | `SAM3Model` (helpers in `sam3_setup`, `sam3_masks`, `sam3_fss`) |
| `pipeline` | `process_image`, `run_analysis`, `configure_model`, `SliceParams`, `MergeParams`, `OutputParams` |
| `core.color` | `load_image`, `rgb_to_lab_gpu`, `convert_opencv_lab` |
| `core.slicing` | `slice_image` |
| `core.candidates` | `select_prompt_points`, `check_shortcut_condition` |
| `core.mask` | `reconstruct_mask_gpu`, `merge_hierarchical_masks`, `apply_sunglint_mask`, `calculate_coverage` |
| `io.tator_csv` | `prepare_tator_csv`, `prepare_tator_csv_file` |
| `io.tator_download` | `download_images_and_get_pixels` |
| `io.pixel_analysis` | `find_representative_lab_color`, `extract_location` |
| `io.pixel_values` | `load_pixel_values`, `save_pixel_values` |
| `io.heatmap` | `generate_heatmap` |
| `viz.overlay` | `save_overlay`, `save_binary_mask`, `save_erosion_visualization` |
| `viz.slices` | `save_slice_visualization`, `create_threshold_visualization` |
| `viz.debug` | `build_debug_figures`, `save_debug_visualization` |

Defaults for every parameter live in `src/kelp_coverage/config.py`.

## Repository layout

```text
src/kelp_coverage/   the package: cli.py, commands/, pipeline/, core/, models/, io/, viz/
examples/            sample image, Python and command-line examples
scripts/             stitch_image.py (builds FSS canvases)
docs/                these pages and their images
```

## Development

```bash
pip install -e ".[dev]"
ruff check src examples scripts
mypy src/kelp_coverage
python -m build              # sdist and wheel in dist/
```
