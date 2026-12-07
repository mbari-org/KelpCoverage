#!/usr/bin/env python3
"""Map of the UAV survey sites (paper Fig. 1).

Sites are named by the last component of the Tator section path
("2025/04/NewBrighton" -> New Brighton), falling back to the third field of
the frame name; a site's marker is the mean position of its frames. MB Academy
is in the export but not one of the surveyed sites, so it is dropped by default.

  # from a full Tator export, keeping the per-site positions for later
  python paper/scripts/site_map.py --tator-csv all_sites_metadata.csv \\
      --write-sites paper/data/sites.csv --out results/figures/fig1_sites.png
  # from the committed positions alone
  python paper/scripts/site_map.py --sites-csv paper/data/sites.csv --out results/figures/fig1_sites.png

The basemap is fetched through contextily (--basemap, a dotted name from
contextily.providers, or "none") and is skipped with a message when it cannot
be fetched. The paper used CartoDB.Positron, credited as (c) OpenStreetMap
contributors, (c) CARTO. Tile servers change their terms: CARTO now answers
keyless requests with an "API KEY REQUIRED" tile and the public OpenStreetMap
servers refuse contextily's requests, so use a provider you have access to, or
"none" for the markers alone. --raw-labels prints the site keys as written
("NewBrighton"), as in the paper's Fig. 1.
"""

import argparse
import re
import sys
from pathlib import Path
from typing import Any, List, Optional, Tuple

import pandas as pd

OFFSETS = [(7, 4), (7, -11), (-7, 4), (-7, -11), (0, 9), (0, -15), (12, 0), (-12, 0)]


def site_of(row: Any) -> Optional[str]:
    sec = row.get("$section_name")
    if isinstance(sec, str) and sec.strip():
        leaf = sec.rstrip("/").split("/")[-1].strip()
        if leaf and not leaf.isdigit():          # "2024/05" names a month, not a place
            return leaf
    parts = str(row.get("$name", "")).split("_")
    if len(parts) >= 4 and not parts[2].upper().startswith("DSC"):
        return parts[2]
    return None


def sites_from_tator(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, low_memory=False)
    if "latitude" not in df or "longitude" not in df:
        sys.exit("CSV lacks latitude/longitude columns.")
    df["site"] = df.apply(site_of, axis=1)
    return df.dropna(subset=["site", "latitude", "longitude"]).groupby("site")[["latitude", "longitude"]].mean()


def pretty(name: str) -> str:
    """Directory-style keys ("NewBrighton") to place names ("New Brighton")."""
    return {"MBAcademy": "MB Academy"}.get(name) or re.sub(r"(?<=[a-z])(?=[A-Z])", " ", name)


def place_labels(fig: Any, ax: Any, sites: pd.DataFrame, raw: bool) -> None:
    """Each label takes the first offset that clears the labels already placed and stays inside the axes."""
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    ax_bb = ax.get_window_extent(rend)
    placed: List[Any] = []

    def label(name: str, row: Any, off: Tuple[int, int]) -> Any:
        dx, dy = off
        return ax.annotate(name, (row["longitude"], row["latitude"]), textcoords="offset points", xytext=(dx, dy),
                           fontsize=7, zorder=4, ha="left" if dx >= 0 else "right", va="bottom" if dy >= 0 else "top",
                           bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.78))

    def fits(bb: Any, require_inside: bool) -> bool:
        inside = bb.x0 >= ax_bb.x0 and bb.x1 <= ax_bb.x1 and bb.y0 >= ax_bb.y0 and bb.y1 <= ax_bb.y1
        return not any(bb.overlaps(p) for p in placed) and (inside or not require_inside)

    for key, row in sites.iterrows():
        name, chosen = (str(key) if raw else pretty(str(key))), None
        for require_inside in (True, False):
            for off in OFFSETS:
                t = label(name, row, off)
                if fits(t.get_window_extent(rend), require_inside):
                    chosen = t.get_window_extent(rend)
                    break
                t.remove()
            if chosen is not None:
                break
        placed.append(chosen if chosen is not None else label(name, row, OFFSETS[0]).get_window_extent(rend))


def add_basemap(ax: Any, provider: str) -> None:
    try:
        import contextily as ctx
        source = ctx.providers
        for part in provider.split("."):
            source = source[part]
        ctx.add_basemap(ax, crs="EPSG:4326", source=source)
    except Exception as e:  # any tile or network failure only means no basemap
        print(f"(basemap skipped: {e})")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--tator-csv", help="full Tator export with $section_name, latitude, longitude")
    src.add_argument("--sites-csv", help="site,latitude,longitude (written by --write-sites)")
    ap.add_argument("--write-sites", default=None, metavar="CSV", help="also save the per-site positions")
    ap.add_argument("--exclude-site", action="append", default=["MBAcademy"], metavar="NAME",
                    help="drop a site from the map; repeatable, case-insensitive")
    ap.add_argument("--basemap", default="CartoDB.Positron", help="contextily provider, or 'none'")
    ap.add_argument("--raw-labels", action="store_true", help="label sites by their keys as written")
    ap.add_argument("--out", default="results/figures/fig1_sites.png")
    args = ap.parse_args()

    sites = sites_from_tator(args.tator_csv) if args.tator_csv else pd.read_csv(args.sites_csv, index_col="site")
    drop = {s.strip().lower() for s in args.exclude_site}
    sites = sites.loc[[s for s in sites.index if str(s).strip().lower() not in drop]]
    sites["longitude"] = -sites["longitude"].abs()     # stored positive in this export; the sites are west
    print(f"sites: {list(sites.index)}")
    if args.write_sites:
        sites.to_csv(args.write_sites, index_label="site")
        print(f"wrote {args.write_sites}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(4.2, 4.6), dpi=200)
    ax.scatter(sites["longitude"], sites["latitude"], s=55, c="#c1440e", edgecolor="black", zorder=3)
    ax.margins(0.18)
    if args.basemap.lower() != "none":
        add_basemap(ax, args.basemap)
    place_labels(fig, ax, sites, args.raw_labels)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title("UAV survey sites, Monterey Bay")
    fig.tight_layout()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out)
    plt.close(fig)
    print(f"wrote {args.out}  ({len(sites)} sites)")


if __name__ == "__main__":
    main()
