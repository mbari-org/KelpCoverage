# kelp-coverage

[![PyPI version](https://img.shields.io/pypi/v/kelp-coverage?label=pypi%20package)](https://pypi.org/project/kelp-coverage/)

Measures kelp canopy coverage in UAV (drone) images of the ocean surface.

Each image is cut into tiles, every tile is segmented into kelp and water with a Segment Anything model, and the
tiles are stitched back together. The result is the percentage of the image covered by kelp, saved per image with its
GPS position, plus a kelp mask, optional overlays, and georeferenced heatmaps of a whole survey. It is a command-line
tool (`kelp-coverage`) with a Python API, built for surveys whose image metadata is exported from Tator.

<img src="https://raw.githubusercontent.com/mbari-org/KelpCoverage/main/docs/img/compare_original.jpg" width="32%"> <img src="https://raw.githubusercontent.com/mbari-org/KelpCoverage/main/docs/img/compare_sam3.jpg" width="32%"> <img src="https://raw.githubusercontent.com/mbari-org/KelpCoverage/main/docs/img/compare_seed_point.jpg" width="32%">

Seymour, 2025-06-18. Left: input. Middle: SAM3 with the prompt `"giant kelp"`, 38.36% kelp. Right: seed-point SAM,
37.80% kelp.

Two segmentation methods are available:

| | SAM3 | Seed-point SAM (default) |
|---|---|---|
| How it finds kelp | Text prompt, e.g. `"giant kelp"` | Water points picked by color, segmented by MobileSAM |
| Hardware | NVIDIA GPU | CPU or GPU |
| Calibration | None needed for segmentation | Water color per survey, measured automatically |
| Extra setup | Hugging Face access to the gated weights | None |
| Select with | `--model-name sam3` | default |

## Install

```bash
pip install kelp-coverage            # seed-point SAM
pip install "kelp-coverage[sam3]"    # also SAM3 (see the SAM3 requirements)
```

From source:

```bash
git clone https://github.com/mbari-org/KelpCoverage.git
cd KelpCoverage
pip install -e ".[dev]"
```

## Quick start

The repository includes a sample image, `examples/data/Seymour_202506_DSC02484.JPG`.

```bash
# Segment one image and save an overlay (Python API)
python examples/segment_image.py examples/data/Seymour_202506_DSC02484.JPG
python examples/segment_image.py examples/data/Seymour_202506_DSC02484.JPG --model sam3 --prompt "giant kelp"

# Run the full command-line pipeline on the sample in ./kelp_demo (SAM3=1 also runs SAM3)
bash examples/cli_quickstart.sh
```

## Running a survey

Run from any working directory; images and results are created there.

```bash
# 1. Convert a raw Tator export into the format the pipeline expects (one site at a time)
kelp-coverage prepare-csv tator_export.csv Seymour            # -> tator_seymour_prepared.csv

# 2. Download the images and measure each survey's water color
kelp-coverage setup --tator-csv tator_seymour_prepared.csv --tator-token <token>

# 3. Segment every image and compute coverage (seed-point SAM; see below for SAM3)
kelp-coverage analyze --tator-csv tator_seymour_prepared.csv --run-name seed-point

# 4. Build heatmaps
kelp-coverage heatmap --coverage-data results/Seymour/202302/seed-point/results.json --show-points
```

- Images you already have can be used without Tator: put them in `images/<site>/<YYYYMM>/`, named
  `<site>_<YYYYMM>_<anything>.JPG`, and run `kelp-coverage analyze --site <site>_<YYYYMM>`. Without a Tator CSV there
  is no GPS, so no heatmap.
- An interrupted `analyze` can be rerun; images already in `results.json` are skipped.
- Out of memory: add `--downsample-factor 2` (half resolution), or lower `--gpu-batch-size` for seed-point SAM.

Results land in `results/<site>/<YYYYMM>/<run-name>/`: `results.json` (coverage, ID and GPS per image), `masks/`
(white = kelp) and `visualizations/` (with `--generate-overlay`). Heatmaps go to `results/heatmap/`.

## SAM3

SAM3 segments every instance of the concept named in a text prompt, so it needs no seed points and no color
calibration. It needs an NVIDIA GPU and access to the gated `facebook/sam3` weights on Hugging Face. Settings used in
our evaluation of a 476-image Seymour survey:

```bash
kelp-coverage analyze --model-name sam3 --text-prompt "giant kelp" --sam3-score-threshold 0.2 \
    --no-hierarchical --sunglint-margin 0 --tator-csv tator_seymour_prepared.csv --run-name sam3
```

The prompt matters: some names find nothing or the wrong objects. See
[docs/sam3.md](https://github.com/mbari-org/KelpCoverage/blob/main/docs/sam3.md) for requirements, choosing a prompt,
the five SAM3 modes, few-shot (FSS) prompting with example images, and all SAM3 options.

## Seed-point SAM

The default method. It measures the water color of each survey, picks points in every tile that match it, and asks
MobileSAM to segment the water from those points; everything that is not water is counted as kelp. A coarse second
pass and a glint filter clean up the result. It runs on a CPU or any GPU.

See [docs/seed_point.md](https://github.com/mbari-org/KelpCoverage/blob/main/docs/seed_point.md) for how each step
works, the tuning options, and debugging point selection with `debug-slice`.

## More documentation

- [docs/sam3.md](https://github.com/mbari-org/KelpCoverage/blob/main/docs/sam3.md): SAM3 setup, prompts, modes, FSS
- [docs/seed_point.md](https://github.com/mbari-org/KelpCoverage/blob/main/docs/seed_point.md): seed-point SAM
  method and tuning
- [docs/reference.md](https://github.com/mbari-org/KelpCoverage/blob/main/docs/reference.md): every command and
  option, output format, Python API, development
- [paper/README.md](https://github.com/mbari-org/KelpCoverage/blob/main/paper/README.md): survey analysis
  scripts: SAM3, seed-point and Habitat-Mapper runs, agreement between methods, accuracy audit, threshold and
  prompt experiments, few-shot segmentation, and figures

## License

MIT. See `LICENSE.txt`.
