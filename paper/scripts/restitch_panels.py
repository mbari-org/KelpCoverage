#!/usr/bin/env python3
"""Lay out the naming-sensitivity panels (paper Fig. 5) as separate files.

Each --row is one scene under a failing prompt (left) and a working prompt
(right): TARGET:LEFT_FAMILY:RIGHT_FAMILY[:FRAME], where FRAME is a filename
substring for a target swept on several frames. The panels are read from the
clean overlays (clean_overlays.py), resized to --panel-width and written as
<letter>_<target>_<family>.jpg, so LaTeX sets the spacing and the captions.

  python paper/scripts/restitch_panels.py \\
      --sweep-dir results/prompt_families_species \\
      --config paper/data/prompt_families_species.json \\
      --row otter:scientific:common:DSC05236 --row otter:scientific:common:DSC05385 \\
      --row velella:generic:common --row pinniped:generic:common \\
      --out results/figures/fig5_panels

Prints the figure_annotate.py command that boxes each row (one shared box per
scene) and the LaTeX table that places the annotated panels.
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from PIL import Image

Image.MAX_IMAGE_PIXELS = None

LETTERS = "abcdefghijklmnopqrstuvwxyz"


def find_panel(sweep_dirs: List[str], target: str, family: str, frame: str, subdir: str) -> Optional[Path]:
    pat = f"{family}_*{frame}*.jpg" if frame else f"{family}_*.jpg"
    for d in sweep_dirs:
        hits = sorted((Path(d) / subdir / target).rglob(pat))
        if hits:
            return hits[0]
    return None


def resolve_rows(args: argparse.Namespace) -> List[Tuple[Path, str, str]]:
    """(panel file, target, family) in reading order."""
    out = []
    for spec in args.row:
        f = spec.split(":")
        if len(f) not in (3, 4):
            sys.exit(f"--row wants TARGET:LEFT:RIGHT[:FRAME], got {spec!r}")
        frame = f[3] if len(f) == 4 else ""
        for fam in f[1:3]:
            hit = find_panel(args.sweep_dir, f[0], fam, frame, args.overlay_subdir)
            if hit is None:
                sys.exit(f"no {args.overlay_subdir}/ panel for {f[0]}/{fam} under {args.sweep_dir}")
            out.append((hit, f[0], fam))
    return out


def latex(rows: List[List[Tuple[Path, str, str]]], out_dir: Path, prompts: Dict[Tuple[str, str], str]) -> List[str]:
    """Two-column table of the _annotated panels, the prompt under each."""
    lines = ["\\begin{figure}[t]", "  \\centering", "  \\setlength{\\tabcolsep}{1pt}",
             "  \\renewcommand{\\arraystretch}{0.9}", "  \\begin{tabular}{@{}cc@{}}"]
    for ri, r in enumerate(rows):
        caps = []
        for i, (_q, t, fam) in enumerate(r):
            pr = prompts.get((t, fam), fam)
            pr = f"``\\textit{{{pr}}}''" if fam == "scientific" else f"``{pr}''"
            caps.append(f"\\footnotesize ({LETTERS[ri * 2 + i]}) {pr}")
        lines.append("    " + " &\n    ".join(f"\\includegraphics[width=0.49\\linewidth]"
                                              f"{{figures/{out_dir.name}/{q.stem}_annotated.jpg}}" for q, _, _ in r)
                     + " \\\\")
        lines.append("    " + " & ".join(caps) + " \\\\" + ("[2pt]" if ri < len(rows) - 1 else ""))
    return lines + ["  \\end{tabular}", "  \\caption{}", "  \\label{fig:naming}", "\\end{figure}"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sweep-dir", action="append", required=True, metavar="DIR",
                    help="repeatable; prompt_family_experiment.py output dirs, searched in order")
    ap.add_argument("--config", default="paper/data/prompt_families_species.json",
                    help="sweep config; supplies the prompt text for the LaTeX captions")
    ap.add_argument("--row", action="append", required=True, metavar="TARGET:LEFT:RIGHT[:FRAME]")
    ap.add_argument("--overlay-subdir", default="overlays_clean", metavar="NAME")
    ap.add_argument("--out", required=True, metavar="DIR")
    ap.add_argument("--panel-width", type=int, default=1100, metavar="PX")
    ap.add_argument("--quality", type=int, default=95)
    args = ap.parse_args()

    prompts: Dict[Tuple[str, str], str] = {}
    if Path(args.config).exists():
        for t, spec in json.loads(Path(args.config).read_text()).get("targets", {}).items():
            prompts.update({(t, fam): p for fam, p in spec.get("prompts", {}).items()})
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for i, (src, target, fam) in enumerate(resolve_rows(args)):
        im = Image.open(src).convert("RGB")
        im = im.resize((args.panel_width, max(1, round(im.height * args.panel_width / im.width))),
                       Image.Resampling.LANCZOS)
        q = out_dir / f"{LETTERS[i]}_{target}_{fam}.jpg"
        im.save(q, quality=args.quality)
        written.append((q, target, fam))
    print(f"wrote {len(written)} panel(s) to {out_dir}")
    rows = [written[i:i + 2] for i in range(0, len(written), 2)]
    print("\nBox them, one shared box per row (each row is one scene):\n")
    print(f"  python paper/scripts/figure_annotate.py panels --figures {out_dir} \\")
    for r in rows:
        print(f"      --group {','.join(q.name for q, _, _ in r)} \\")
    print("      " + " ".join(f"--group-name row{i + 1}" for i in range(len(rows))))
    print("\nThen place the _annotated files:\n\n" + "\n".join(latex(rows, out_dir, prompts)))


if __name__ == "__main__":
    main()
