# Seed-point SAM

[Back to README](../README.md)

The default method. Instead of looking for kelp, it finds the water: it measures the color of the water in each
survey, picks points in every tile that match that color, and asks MobileSAM to segment the region around those points.
Everything that is not water is counted as kelp. It runs on a CPU or any GPU, and the MobileSAM weights (39 MB)
download automatically.

<img src="img/compare_original.jpg" width="49%"> <img src="img/compare_seed_point.jpg" width="49%">

Seymour, 2025-06-18: input and seed-point SAM (37.80% kelp).

## How it works

1. **Water color.** `setup` samples 50,000 pixels from every image in a survey and takes the median CIELAB color,
   stored in `results/pixel_values.csv`. If a survey is missing there, `analyze` measures it. Water color changes a
   lot between surveys of the same site, which is why it is measured per survey:

   <img src="img/trinity-2_20250404T173830_Seymour_DSC02013.JPG" width="49%"> <img src="img/trinity-2_20250618T165438_Seymour_DSC02520.JPG" width="49%">

   Seymour on 2025-04-04 (left) and 2025-06-18 (right).
2. **Tiling.** Each image is cut into overlapping 1024 px tiles (SAHI), the size MobileSAM was trained on.
3. **Seed points.** In each tile, a 64 px grid is checked for cells that are uniform and close to the water color.
   Up to 3 well-spaced points are picked from those cells and given to MobileSAM as "this is water". Tiles that are
   almost entirely uniform water skip the model and are marked all water.

   <img src="img/debug_example.png" width="60%">

   Point selection on one tile (`debug-slice`): green cells are valid water, red cells are not, red crosses are the
   points given to MobileSAM.
4. **Segmentation.** MobileSAM returns a water mask per tile, and the tiles are stitched back into a full-size mask.
5. **Two-pass merge (default).** A fine pass (1024 px tiles) and a coarse pass (4096 px tiles) are combined. Pixels
   both passes call kelp stay kelp; where they disagree, a pixel is kept as kelp only if it is darker than L* 75 and
   its color differs from water by more than 15.

   <img src="img/fine_coarse_example.png" width="80%">

   Fine pass (purple) and coarse pass (yellow) kelp before merging.
6. **Foam and sun glint.** The image is averaged in 128 px blocks; any block brighter than the water color by more
   than 20 L* is forced to water.
7. **Coverage.** `kelp pixels / total pixels * 100` is saved with the image's ID and GPS position.

   <img src="img/overlay_example.png" width="49%"> <img src="img/final_mask_example.png" width="49%">

   Overlay (`--generate-overlay`) and the mask saved to `masks/` (white = kelp).

Steps 5 and 6 also apply to SAM3; their options are in [reference.md](reference.md).

## Options

| Option | Default | Meaning |
|---|---|---|
| `--num-points` | `3` | Seed points per tile |
| `--threshold` | `20` | Max LAB distance to count as water-colored |
| `--grid-size` | `64` | Grid cell size for point selection (px) |
| `--uniformity-std-threshold` | `4.0` | Max L* standard deviation for a uniform cell |
| `--uniform-grid-thresh` | `0.98` | Uniform-cell fraction needed to skip the model |
| `--water-grid-thresh` | `0.98` | Water-cell fraction needed to skip the model |
| `--gpu-batch-size` | `8` | Tiles encoded per batch; lower it if the GPU runs out of memory |
| `--generate-slice-viz` | off | Save the fine-pass tile grid with seed points |
| `--generate-threshold-viz` | off | Save a per-tile water-color distance map |

## Debugging point selection

`debug-slice` saves step-by-step figures for chosen tiles to `results/debug/`. It takes the same tiling options as
`analyze`.

```bash
kelp-coverage debug-slice --site Seymour_202302 \
    --image-path images/Seymour/202302/Seymour_202302_DSC00981.JPG \
    --slice-index 12 42 --visualize-stages --heatmap
```

| Option | Meaning |
|---|---|
| `--site` | Survey (required, for its water color) |
| `--image-path` | One or more images (required) |
| `--slice-index` | One or more tile indices (required) |
| `--visualize-stages` | Also save the grid, candidate and final-point stages |
| `--heatmap` | Overlay the water-color distance map |
| `--override-threshold` | Use a different color threshold |
