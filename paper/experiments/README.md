# Experiments

Four experiments on the UAV imagery. Run every command from the repository
root; the scripts here reuse `paper/scripts/common.py`.

| Experiment | What it does | Needs |
|---|---|---|
| Kelp prompt sweep | segments kelp under seven different names and compares the results | GPU |
| FSS ablation | segments otters with a text prompt alone and with visual exemplars | GPU |
| Frame census | sorts every frame of a survey by how two methods agree | an agreement CSV |
| Presence check | scores methods against a person's yes/no call on whether each frame contains canopy | the files in `data/` |

## Kelp prompt sweep

SAM3 segments whatever a text prompt names, so the choice of words is a
parameter. This runs seven prompts for kelp, one per naming family:

| Family | Prompt |
|---|---|
| common | giant kelp |
| generic | kelp |
| scientific | Macrocystis pyrifera |
| morphological | floating brown kelp canopy |
| contextual | kelp floating on ocean water |
| plural | kelp fronds |
| surface | surface kelp canopy |

each on four frames: DSC02484 (dense canopy beside a concrete ship), DSC01961
(sparse canopy), DSC05289 and DSC01657. The last two were chosen as frames
without kelp, so a prompt that marks canopy everywhere shows up as false
detections rather than as a high detection rate.

```bash
python paper/scripts/prompt_family_experiment.py --config paper/experiments/data/prompt_families_kelp.json \
    --threshold 0.2 --min-area-pct 0.01 --output-dir results/prompt_families_kelp
```

For each prompt and frame it records the detected area and whether it exceeds
0.01 % of the frame, and per prompt the detection rate and the mean and spread
of the area. Overlays are written for inspection.

Results (`data/prompt_families_kelp/`): on the kelp frames the common,
morphological, contextual and "surface kelp canopy" prompts give nearly the
same area (DSC02484 37.3-39.3 %), "kelp" slightly less (35.1 %), and the
scientific name and the plural much less (14.1 % and 20.7 %). On DSC01961,
"giant kelp" finds the most canopy (3.26 %). No prompt marks more than 0.02 %
of DSC01657, but every prompt marks 1.8-4.5 % of DSC05289; check its overlays
before reading that as false detections. The areas come from tiles merged as
the intersection of detections, so they compare prompts rather than estimate
coverage.

## FSS ablation

Few-shot segmentation (FSS) gives SAM3 visual examples instead of, or as well
as, a name: crops of the target are stitched into one canvas with the tile
being segmented, and the boxes around the examples are passed as prompts. This
segments the same frame three ways:

- `text_only`: the text prompt alone ("otter")
- `fss_exemplar`: the text prompt plus a five-exemplar otter canvas (`paper/data/otter_5shot`)
- `mismatched_exemplar` (optional, `--mismatch-json`): a canvas of a different
  animal, to tell whether the exemplars carry the concept or only match a dark
  shape on water

```bash
python paper/experiments/fss_text_vs_exemplar.py \
    --image images/trinity-2/20250319T181643/trinity-2_20250319T181643_Seymour_DSC02214.JPG \
    --stitch-json paper/data/otter_5shot/stitched.jpg.json --text-prompt otter \
    --output-dir results/fss_ablation/DSC02214
```

Each variant writes a mask and an overlay; the variants are also placed side by
side, and `ablation_stats.json` holds the detected area of each.

Results at confidence 0.5 (`data/fss_ablation_reference.csv`): on DSC02214 the
text prompt marks 2.92 % of the frame, far more than the otters cover, and
the exemplars bring that down to 0.31 %. On DSC01556 the text prompt finds
nothing and the exemplars find 0.034 %. The mismatched control has not been
run; it needs a canvas of another animal.

## Frame census

Given the per-frame agreement of two methods (`agreement_per_image.csv`, as
written by `paper/scripts/agreement_matrix.py`), this puts every frame in one
class:

| Class | Meaning |
|---|---|
| `agree` | both methods find canopy and their masks overlap (IoU at least `--agree-iou`, default 0.4) |
| `disagree` | both find canopy, in different places |
| `<A>_only` | only the first method finds canopy: a candidate false detection by it |
| `<B>_only` | only the second method finds canopy |
| `both_empty` | neither finds canopy |

A method "finds canopy" when its mask covers at least `--min-coverage` percent
of the frame.

```bash
python paper/experiments/audit_all.py --per-image paper/data/agreement_per_image.csv \
    --pair sam3 hab --min-coverage 0.5 --out-dir results/audit_site
```

It writes the counts (`census.txt`), each frame's class, IoU and coverages
(`audit.csv`), a list of frames per class ordered worst first, the one-sided
and disagreeing frames together (`problem_frames.txt`), and a few frames where
every method pair agrees strongly (`frames_control.txt`), useful as known
canopy when testing a stricter setting. With `--method NAME=DIR` and
`--images-root` it also draws contact sheets, one row per frame with the
original and each method's overlay, for checking the frames by eye.

Results for SAM3 against Habitat-Mapper over the 476-frame Seymour survey: at a
0.5 % cut-off, SAM3 only 6 frames, Habitat-Mapper only 1, disagree 0, agree 77,
neither 392. At 0.02 % the one-sided counts rise to SAM3 7 and Habitat-Mapper
15, as small detections such as birds start to count.

## Presence check

A person looks at each frame of a sample and marks whether it contains any kelp
canopy; each method is then scored on whether its mask flags the same frames.
The person judges the raw frame, never an overlay, so the call is not steered
by what a method drew. The sample mixes frames where some method found canopy
with frames where none did, so that canopy every method missed can still
appear.

```bash
# draw a sample and fill in has_kelp (y / n) by eye
python paper/experiments/presence_audit.py template --per-image paper/data/agreement_per_image.csv \
    --sample 30 --include-empty 10 --out presence_sheet.csv
# score the methods
python paper/experiments/presence_audit.py compute --sheet paper/experiments/data/presence_sheet.csv \
    --coverage paper/experiments/data/survey_coverage.csv \
    --method sam3=x --method sahisam=x --method hab=x --out results/presence_audit
```

`--coverage` reads each frame's coverage from a CSV; with `--method NAME=DIR`
and no `--coverage`, it reads the masks.

Results on the 40 labelled frames in `data/presence_sheet.csv` (30 from frames
where some method found canopy, 10 from frames where none did): SAM3 precision
1.000 and recall 1.000 (7/0/0/33), seed-point 0.259 / 1.000, Habitat-Mapper
0.292 / 1.000. The counts are unweighted, so they describe this sample: frames
where a method fired are over-represented compared with the survey as a whole.
