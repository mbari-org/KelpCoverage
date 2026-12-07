import json
import os
from dataclasses import dataclass
from typing import Optional, Tuple

import contextily as ctx
import geopandas as gpd
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
import numpy as np
import pandas as pd
from shapely.geometry import Polygon

_POINT_BUFFER_M = 18


@dataclass(frozen=True)
class _Style:
    figsize: tuple
    show_grid_values: bool
    show_points: bool
    show_point_labels: bool
    map_buffer_percentage: float
    colorbar_fontsize: int
    title_fontsize: int


def _create_analysis_grid(gdf: gpd.GeoDataFrame, cell_size: int = 50) -> gpd.GeoDataFrame:
    assert cell_size > 0, "cell_size must be positive"
    assert not gdf.empty, "gdf must be non-empty"
    minx, miny, maxx, maxy = gdf.total_bounds
    cells = [
        Polygon([(x, y), (x + cell_size, y), (x + cell_size, y + cell_size), (x, y + cell_size)])
        for x in np.arange(minx, maxx, cell_size)
        for y in np.arange(miny, maxy, cell_size)
    ]
    return gpd.GeoDataFrame({"geometry": cells}, crs="EPSG:3857")


def _load_points(coverage_json: str) -> Optional[gpd.GeoDataFrame]:
    assert os.path.isfile(coverage_json), f"results file not found: {coverage_json}"
    with open(coverage_json) as f:
        data = json.load(f)
    df = pd.DataFrame(data["results"])
    if df.empty:
        return None
    assert {"latitude", "longitude", "image_name"} <= set(df.columns), "results lack location fields"
    df["longitude"] = df["longitude"].abs() * -1
    df["num_id"] = df["image_name"].str.split("_").str[-1].str.replace(r"DSC|\.JPG", "", regex=True)
    return gpd.GeoDataFrame(df, geometry=gpd.points_from_xy(df.longitude, df.latitude), crs="EPSG:4326")


def _grid_coverage(gdf_pts: gpd.GeoDataFrame, cell_size: int) -> Tuple[gpd.GeoDataFrame, object]:
    assert cell_size > 0, "cell_size must be positive"
    assert "coverage_percentage" in gdf_pts.columns, "points lack coverage values"
    gdf_merc = gdf_pts.to_crs(epsg=3857)
    gdf_merc["geometry"] = gdf_merc.geometry.buffer(_POINT_BUFFER_M)
    grid = _create_analysis_grid(gdf_merc, cell_size=cell_size).reset_index().rename(columns={"index": "grid_id"})

    intersection = gpd.overlay(grid, gdf_merc, how="intersection")
    intersection["area"] = intersection.geometry.area
    intersection["weighted_cov"] = intersection["coverage_percentage"] * intersection["area"]
    grouped = intersection.groupby("grid_id").agg(wc_sum=("weighted_cov", "sum"), area_sum=("area", "sum"))
    weighted_mean = (grouped["wc_sum"] / grouped["area_sum"]).rename("coverage_percentage")
    return grid.join(weighted_mean, on="grid_id").dropna(subset=["coverage_percentage"]), grid.crs


def _annotate(ax: Axes, grid_to_plot: gpd.GeoDataFrame, gdf_proj: gpd.GeoDataFrame, style: _Style) -> None:
    assert not grid_to_plot.empty, "nothing to annotate"
    assert gdf_proj.crs == grid_to_plot.crs, "points and grid must share a CRS"
    if style.show_points:
        gdf_proj.plot(ax=ax, marker="o", color="red", markersize=20)
    if style.show_grid_values:
        for _, row in grid_to_plot.iterrows():
            c = row.geometry.centroid
            ax.text(c.x, c.y, f"{row['coverage_percentage']:.2f}", ha="center", va="center", color="white",
                    fontsize=8, bbox=dict(facecolor="black", alpha=0.4, edgecolor="none"))
    if style.show_point_labels:
        for _, row in gdf_proj.iterrows():
            ax.annotate(text=row["num_id"], xy=(row.geometry.x, row.geometry.y), xytext=(12, 12),
                        textcoords="offset points", fontsize=10, color="white",
                        bbox=dict(facecolor="red", alpha=0.5, edgecolor="none"))


def _render_heatmap(
    grid_to_plot: gpd.GeoDataFrame, gdf_proj: gpd.GeoDataFrame, site_prefix: str, output_path: str,
    style: _Style, vmin: Optional[float] = None, vmax: Optional[float] = None,
) -> None:
    assert output_path.endswith(".png"), "output_path must be a .png file"
    assert (vmin is None) == (vmax is None), "vmin and vmax must be set together"
    scale_label = " (0–100%)" if vmin is not None else " (normalized)"
    fig, ax = plt.subplots(1, 1, figsize=style.figsize)
    grid_to_plot.plot(column="coverage_percentage", cmap="viridis_r", ax=ax, legend=False,
                      edgecolor="black", linewidth=0, vmin=vmin, vmax=vmax)

    cbar = fig.colorbar(ax.collections[0], ax=ax, orientation="horizontal", pad=0.01, shrink=0.9)
    cbar.set_label(f"Area-Weighted Kelp Coverage %{scale_label}", size=style.colorbar_fontsize)
    cbar.ax.tick_params(labelsize=style.colorbar_fontsize)
    _annotate(ax, grid_to_plot, gdf_proj, style)

    minx, miny, maxx, maxy = grid_to_plot.total_bounds
    xb, yb = (maxx - minx) * style.map_buffer_percentage, (maxy - miny) * style.map_buffer_percentage
    ax.set_xlim(minx - xb, maxx + xb)
    ax.set_ylim(miny - yb, maxy + yb)
    ctx.add_basemap(ax, source=ctx.providers.CartoDB.Positron)
    ax.set_axis_off()
    ax.set_title(f"{site_prefix} Heatmap{scale_label}", fontsize=style.title_fontsize)

    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    print(f"Heatmap saved to {output_path}")
    plt.close(fig)


def _output_stem(output_path: Optional[str], site_prefix: str) -> str:
    assert output_path is None or os.path.splitext(output_path)[1] in ("", ".png"), "--output must be a .png path or a stem"
    assert site_prefix, "site_prefix must be non-empty"
    if output_path:
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        return os.path.splitext(output_path)[0]
    default_dir = os.path.join("results", "heatmap")
    os.makedirs(default_dir, exist_ok=True)
    return os.path.join(default_dir, f"{site_prefix}_heatmap")


def generate_heatmap(
    coverage_json: str,
    output_path: Optional[str] = None,
    grid_cell_size: int = 30,
    figsize: tuple = (20, 20),
    show_grid_values: bool = True,
    show_points: bool = True,
    show_point_labels: bool = True,
    map_buffer_percentage: float = 0.1,
    colorbar_fontsize: int = 30,
    title_fontsize: int = 50,
) -> None:
    assert grid_cell_size > 0, "grid_cell_size must be positive"
    assert map_buffer_percentage >= 0, "map_buffer_percentage must be non-negative"
    gdf_pts = _load_points(coverage_json)
    if gdf_pts is None:
        print(f"No results in {coverage_json}. Skipping heatmap.")
        return
    site_prefix = gdf_pts["image_name"].iloc[0].split("_")[0]
    grid_to_plot, crs = _grid_coverage(gdf_pts, grid_cell_size)
    if grid_to_plot.empty:
        print(f"No data to plot for '{site_prefix}'. Skipping.")
        return

    style = _Style(figsize, show_grid_values, show_points, show_point_labels,
                   map_buffer_percentage, colorbar_fontsize, title_fontsize)
    gdf_proj = gdf_pts.to_crs(crs)
    stem = _output_stem(output_path, site_prefix)
    _render_heatmap(grid_to_plot, gdf_proj, site_prefix, f"{stem}_normalized.png", style)
    _render_heatmap(grid_to_plot, gdf_proj, site_prefix, f"{stem}_fixed.png", style, vmin=0.0, vmax=100.0)
