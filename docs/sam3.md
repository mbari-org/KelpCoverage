# SAM3

[Back to README](../README.md)

SAM3 segments every instance of a concept named in a short text prompt, such as `"giant kelp"`. It needs no seed
points and no color calibration. In kelp-coverage it replaces the seed-point and segmentation steps of the default
pipeline; tiling, the optional two-pass merge, glint removal, coverage and heatmaps work the same for both methods
(see [reference.md](reference.md)).

<img src="img/compare_original.jpg" width="49%"> <img src="img/compare_sam3.jpg" width="49%">

Seymour, 2025-06-18: input and SAM3 with `"giant kelp"` (38.36% kelp).

## Requirements

- An NVIDIA GPU with CUDA, on Linux or WSL. SAM3's code is GPU-only; on a CPU-only machine use seed-point SAM.
- Access to the gated weights: request access at `huggingface.co/facebook/sam3`, then log in once with
  `hf auth login` (or set `HF_TOKEN`). The weights (about 3.5 GB) download on first use to
  `~/.cache/kelp_coverage/models/facebook--sam3/`; a local `.pt` file can be given with `--sam-checkpoint`.
- Install with `pip install "kelp-coverage[sam3]"`. The first run also downloads SAM3's 1.3 MB tokenizer
  vocabulary, which the `sam3` 0.1.4 package on PyPI does not include.

## Usage

Settings used in our evaluation of a 476-image Seymour survey:

```bash
kelp-coverage analyze --model-name sam3 --text-prompt "giant kelp" --sam3-score-threshold 0.2 \
    --no-hierarchical --sunglint-margin 0 --tator-csv tator_seymour_prepared.csv --run-name sam3
```

This runs one pass of 1024 px tiles with 20% overlap and merges tiles with OR: a pixel is kelp if any tile covering
it detects kelp. On an RTX 3060 Ti this takes about 30 s per 42-megapixel image. The prompt and threshold shown are
also the SAM3 defaults; the threshold is 0.2 because 0.5 suppressed detections entirely for several prompts. Tiles
are segmented at SAM3's native 1008 px.

## Choosing a prompt

The prompt matters. Common names worked most reliably in our tests, generic and scientific names often failed, and
an empty mask or a mask on the wrong objects is not flagged. Check a few images before running a survey.

<img src="img/sam3_prompt_sensitivity.jpg" width="80%">

Each row pairs a failing prompt (left) with a working one (right): sea otter, `"Enhydra lutris"` vs `"otter"` (two
scenes); Velella, `"jellyfish"` vs `"by-the-wind sailor"`; harbor seal, `"pinniped"` vs `"seal"`.

How the prompt is interpreted:

- Water prompts (`water`, `ocean`, `sea`, `ocean water`, `sea water`, `water surface`, `sea surface`, `blue`) and
  prompts starting with `not ` (e.g. `"not kelp"`) mark water. With a water prompt, a tile with no detections counts
  as all water.
- Any other prompt (e.g. `"giant kelp"`) marks kelp.

## Modes

Selected with `--sam3-mode`.

| Mode | What it does |
|---|---|
| `text` (default) | Detects every instance matching `--text-prompt` in each tile and unions them. |
| `point` | Uses the seed points from seed-point SAM, segmented by SAM3. |
| `hierarchical` | Detects instances from text, then refines each detection box with SAM3's point/box head. |
| `combined` | Like `hierarchical`, but also passes the seed points inside each box. Falls back to points only if nothing is detected. |
| `fss` | Few-shot: segments by similarity to annotated example crops (below). |

## Few-shot (FSS) mode

For small or camouflaged targets that text prompts miss, SAM3 can be given annotated examples instead. Example crops
with boxes on the target are stitched into a 1008 x 1008 canvas, and each tile is placed in the empty slot.

<img src="img/fss_canvas.jpg" width="45%"> <img src="img/fss_otter_confidence.jpg" width="45%">

Left: five otter examples (red boxes) and the slot for the tile (gray). Right: confidence for `"otter"` with text
alone (top) and with the examples (bottom). The examples move the highest confidence onto the otters, though some
kelp still scores highly. Treat this mode as experimental.

Build the canvas with `scripts/stitch_image.py` (in the repository; not installed by pip), then point `analyze` at
the JSON it writes:

```bash
python scripts/stitch_image.py --support example.jpg --support-bbox 300 300 700 600 \
    --query tile_example.jpg --name otter                 # or draw boxes interactively; see --help
kelp-coverage analyze --model-name sam3 --sam3-mode fss --fss-stitch-json otter/stitched.jpg.json \
    --text-prompt otter --run-name sam3-fss
```

## Options

| Option | Default | Meaning |
|---|---|---|
| `--model-name` | `mobile_sam` | Set to `sam3` |
| `--sam3-mode` | `text` | One of the modes above |
| `--text-prompt` | `giant kelp` | What to detect |
| `--sam3-score-threshold` | `0.2` | Minimum detection confidence (0-1) |
| `--merge-water-mask` | off | For non-water prompts, remove pixels that a second `"water"` pass detects |
| `--fss-stitch-json` | none | Canvas JSON from `scripts/stitch_image.py` (required for `fss`) |
| `--sam-checkpoint` | `facebook/sam3` | Hugging Face repo ID or local `.pt` path |

All other `analyze` options are in [reference.md](reference.md).
