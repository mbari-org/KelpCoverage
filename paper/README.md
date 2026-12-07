# OCEANS 2026 paper: reproduction

Scripts and data behind the tables and figures of the paper. They use the
`kelp-coverage` package (installed with the SAM3 extra, `pip install -e ".[sam3]"`)
and are not part of what is published on PyPI. Run every command from the
repository root.

```
paper/
  scripts/   one script per experiment or figure; common.py holds shared helpers
  data/      Tator image lists, hand labels, inset boxes, and per-frame results
             from which the tables are recomputed without the masks
  experiments/  further experiments on the same imagery,
                each explained in experiments/README.md
```

## What needs what

| Step | GPU | Tator token | Habitat-Mapper |
|---|---|---|---|
| Download frames | | yes | |
| Survey masks, threshold maps, prompt sweep | yes | | |
| Habitat-Mapper masks | optional | | yes, in its own environment |
| Tables II-V | | | |
| Figures | | | needs the frames and the masks |

## Data

| File | Contents |
|---|---|
| `tator/survey_frames.csv` | the 476 frames of the Seymour survey (flight `trinity-2_20250319T181643`) |
| `tator/paper_frames.csv` | the other frames used, tagged by purpose: comparison, threshold_map, prompt_species, fss_query, fss_exemplar |
| `pixel_values.csv` | water colour (OpenCV LAB) per flight for the seed-point baseline; the survey flight's colour is measured from its frames |
| `agreement_per_image.csv` | per frame and method pair: IoU, Dice, coverage and pixel counts |
| `point_audit/` | the site-accuracy sample: labelled frames and points with their weights, the sampling settings, and each method's reading at every point and frame (`predictions.csv`) |
| `prompt_families_species.json` | prompt-sweep configuration |
| `prompt_families/` | sweep results and summary, and the by-eye verdicts behind Table V |
| `otter_5shot/` | the FSS exemplar canvas and its box coordinates |
| `fig5_annotations.json` | inset boxes of the Fig. 5 panels |
| `sites.csv` | mean position of each survey site |
| `reference/` | threshold-map areas, to compare a new run against |

Method names: `sam3` is SAM3 with the text prompt "giant kelp" at confidence
0.2, `sahisam` the seed-point (colour-seeded MobileSAM) baseline, `hab`
Habitat-Mapper.

## Frames

```bash
export TATOR_TOKEN=...                                   # MBARI Tator access
python paper/scripts/download_paper_images.py --check   # list what will be fetched
python paper/scripts/download_paper_images.py           # 19 frames
python paper/scripts/download_paper_images.py --survey  # and the 476 survey frames
```

Frames land in `images/<part1>/<part2>/`, e.g. `images/trinity-2/20250319T181643/`.

## Model runs

```bash
# survey masks (SAM3 and seed-point), then Habitat-Mapper
python paper/scripts/run_all_methods.py --image-dir images/trinity-2/20250319T181643 \
    --methods sam3 sahisam --text-prompt "giant kelp" --threshold 0.2 --output-dir results/site_20250319
python paper/scripts/run_habitat_mapper.py --env <hab env> \
    --image-dir images/trinity-2/20250319T181643 --output-dir kom_masks_site

# the comparison frame of Fig. 2 (DSC02484)
python paper/scripts/run_all_methods.py --images <DSC02484.JPG> --methods sam3 sahisam \
    --text-prompt "giant kelp" --threshold 0.2 --output-dir results/all_methods
python paper/scripts/run_habitat_mapper.py --env <hab env> --images <DSC02484.JPG> --output-dir kom_masks

# threshold map behind the 0.2 setting (the threshold_map frames)
python paper/scripts/threshold_heatmap.py --images <frames> --prompts "giant kelp" \
    --floor 0.05 --step 0.05 --output-dir results/threshold_heatmap

# prompt sweep behind Table V and Fig. 5
python paper/scripts/prompt_family_experiment.py --config paper/data/prompt_families_species.json \
    --threshold 0.2 --min-area-pct 0.01 --output-dir results/prompt_families_species

# hardware, versions and per-image time quoted in the paper
python paper/scripts/capture_run_metadata.py --benchmark-image <DSC01961.JPG> \
    --text-prompt "giant kelp" --threshold 0.2
```

## Tables

| Table | Command | Values |
|---|---|---|
| II, agreement | `python paper/scripts/agreement_matrix.py --per-image paper/data/agreement_per_image.csv --output-dir results/agreement_site` | H-M vs SAM3: IoU 0.265 over all frames where either method finds canopy, **0.812** over the 105 where both do; H-M vs seed-point 0.286 / 0.439; seed-point vs SAM3 0.222 / 0.661 |
| III, outcomes | `python paper/scripts/agreement_breakdown.py --per-image paper/data/agreement_per_image.csv --pair sam3 hab` | B both 105; E 217 (H-M only 213, SAM3 only 4); N neither 154 |
| IV, site accuracy | `cp -r paper/data/point_audit results/point_audit && python paper/scripts/point_audit.py compute --out results/point_audit --predictions paper/data/point_audit/predictions.csv` | image level: SAM3 precision **0.958**, recall 1.000 (6/4/0/29), H-M 0.286 / 1.000 (6/15/0/18); point level: SAM3 0.865 / 0.977, H-M 0.933 / 0.919 |
| V, prompt sensitivity | `mkdir -p results/prompt_families_species && cp paper/data/prompt_families/*.csv results/prompt_families_species/ && python paper/scripts/prompt_family_experiment.py --config paper/data/prompt_families_species.json --output-dir results/prompt_families_species --rebuild-table` | the All / Some / None marks |

With the masks, `agreement_matrix.py --method sam3=results/site_20250319/sam3
--method sahisam=results/site_20250319/sahisam --method hab=kom_masks_site`
writes `agreement_per_image.csv` itself, and `point_audit.py compute` without
`--predictions` reads the masks. `point_audit.py sample` and `label` drew and
labelled the sample in `paper/data/point_audit`.

## Figures

`<frames>` is the directory the frames were downloaded to (`images`).

| Figure | Commands |
|---|---|
| 1, sites | `site_map.py --sites-csv paper/data/sites.csv --raw-labels --out results/figures/fig1_sites.png` |
| 2, DSC02484 | `method_strips.py --scenes trinity-2_20250618T165438_Seymour_DSC02484 --method sam3=results/all_methods/sam3 --method hab=kom_masks --method sahisam=results/all_methods/sahisam --label "sam3=SAM3 (zero-shot)" --label hab=Habitat-Mapper --label "sahisam=color-seed MobileSAM" --images-root <frames> --cols 2 --out-dir results/figures` |
| 3 and 4, one-sided frames | `agreement_extremes.py --per-image paper/data/agreement_per_image.csv --pair hab sam3 --select a_only b_only --top 2 --min-coverage 0.05 --write-list results/lists`, then `method_strips.py` with the same labels, `--method sam3=results/site_20250319/sam3 --method hab=kom_masks_site --method sahisam=results/site_20250319/sahisam`, and `--scenes-file results/lists/frames_a_only.txt --prefix fig_a_only` (Fig. 3, DSC01884) or `frames_b_only.txt --prefix fig_b_only` (Fig. 4, DSC02341) |
| 5, naming panels | `clean_overlays.py --masks results/prompt_families_species/masks --images-root <frames> --out results/prompt_families_species/overlays_clean`; `restitch_panels.py --sweep-dir results/prompt_families_species --row otter:scientific:common:DSC05236 --row otter:scientific:common:DSC05385 --row velella:generic:common --row pinniped:generic:common --out results/figures/fig5_panels`; copy `paper/data/fig5_annotations.json` to `results/figures/fig5_panels/annotations.json` and run `figure_annotate.py render --figures results/figures/fig5_panels --image <a/c/e/g panel> --replicate none` once per row |
| 6, FSS canvas | `draw_canvas.py --stitch-json paper/data/otter_5shot/stitched.jpg.json --out results/figures/fig2_fss_canvas_input.jpg` |
| 7, FSS otter | `threshold_heatmap.py --images <DSC02214.JPG> --prompts otter --no-legend --output-dir results/threshold_heatmap_otter`, the same with `--stitch-json paper/data/otter_5shot/stitched.jpg.json`, then `stack_heatmaps.py --dir results/threshold_heatmap_otter --legend results/threshold_heatmap_otter/legend_otter.png --out results/figures/fig5_fss_otter.jpg` |

All scripts are in `paper/scripts/`.

## Run-to-run variation

- The seed-point baseline picks its seed points at random, so coverage varies
  between runs by a few tenths of a percent (DSC02484: 37.80 % in the paper,
  37.3-37.9 % over repeated runs).
- SAM3 results can differ by a few hundred pixels per frame between GPUs and
  library versions (DSC02341: 0.924 %). In the threshold map this can move a
  detection whose score lies right at a step boundary to the neighbouring
  step; the 0.2 operating point is unaffected.
- Fig. 1's basemap was CartoDB Positron, fetched through contextily. CARTO
  now requires an API key for these tiles, so pass `--basemap` a provider you
  can reach or `--basemap none` for the markers alone.
