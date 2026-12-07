#!/usr/bin/env bash
# Runs kelp-coverage on the bundled sample image in a scratch workspace.
# Usage: bash examples/cli_quickstart.sh [workspace]      (SAM3=1 to also run SAM3 on a GPU)
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
WORK="${1:-kelp_demo}"
mkdir -p "$WORK/images/Seymour/202506"
cp "$HERE/data/Seymour_202506_DSC02484.JPG" "$WORK/images/Seymour/202506/"
cd "$WORK"

kelp-coverage analyze --site Seymour_202506 --run-name seed-point --generate-overlay

if [ "${SAM3:-0}" = "1" ]; then
    kelp-coverage analyze --site Seymour_202506 --run-name sam3 --model-name sam3 \
        --text-prompt "giant kelp" --sam3-score-threshold 0.2 --no-hierarchical --sunglint-margin 0 \
        --generate-overlay
fi

echo
echo "Results:"
find results -name results.json -exec sh -c 'echo "  $1"; python3 -c "import json,sys; [print(\"    {image_name}: {coverage_percentage:.2f}%\".format(**r)) for r in json.load(open(sys.argv[1]))[\"results\"]]" "$1"' _ {} \;
echo "Overlays: $(cd .. && pwd)/$WORK/results/Seymour/202506/*/visualizations/"
