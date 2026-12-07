import os
from typing import Any, Dict, List, Optional, Tuple
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.axes import Axes
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from kelp_coverage import config
from kelp_coverage.core.color import rgb_to_lab_gpu


_LEGEND_KW: Dict[str, Any] = dict(loc="upper center", bbox_to_anchor=(0.5, -0.025),
                                  fancybox=True, shadow=True, ncol=3)


_CANDIDATES_PER_GRID = 10


def _draw_grid_overlay(
    ax: Axes,
    uniform_grids: np.ndarray,
    water_color_grids: np.ndarray,
    img_shape: Tuple[int, int],
    grid_size: int,
    alpha: float = 0.3,
) -> None:
    assert uniform_grids.shape == water_color_grids.shape, "grid maps must match"
    assert grid_size > 0, "grid_size must be positive"
    h, w = img_shape
    gh, gw = (h + grid_size - 1) // grid_size, (w + grid_size - 1) // grid_size
    for gy in range(min(gh, uniform_grids.shape[0])):
        for gx in range(min(gw, uniform_grids.shape[1])):
            is_uniform, is_water = uniform_grids[gy, gx], water_color_grids[gy, gx]
            color = "green" if is_uniform and is_water else "purple" if is_uniform else "red"
            ax.add_patch(Rectangle(
                (gx * grid_size, gy * grid_size),
                min(grid_size, w - gx * grid_size),
                min(grid_size, h - gy * grid_size),
                linewidth=0.5, edgecolor="white", facecolor=color, alpha=alpha,
            ))


def _sample_plot_candidates(diagnostics: Dict, grid_size: int) -> np.ndarray:
    assert grid_size > 0, "grid_size must be positive"
    initial = diagnostics.get("initial_candidates", np.array([]))
    valid = diagnostics.get("valid_water_grids")
    if len(initial) == 0 or valid is None:
        return initial
    assert initial.ndim == 2, "candidates must be (N, 2)"
    grid_iy, grid_ix = initial[:, 0] // grid_size, initial[:, 1] // grid_size
    sampled = []
    for r, c in zip(*np.nonzero(valid)):
        pts = initial[(grid_iy == r) & (grid_ix == c)]
        if len(pts) > 0:
            idx = np.random.choice(len(pts), min(len(pts), _CANDIDATES_PER_GRID), replace=False)
            sampled.append(pts[idx])
    return np.vstack(sampled) if sampled else np.array([])


def _marker(label: str, color: str, marker: str = "o", size: int = 10, alpha: float = 1.0) -> Line2D:
    assert label, "label must be non-empty"
    assert size > 0, "marker size must be positive"
    return Line2D([0], [0], marker=marker, color="w", label=label,
                  markerfacecolor=color, markersize=size, alpha=alpha)


def _grid_legend(compact: bool) -> List[Patch]:
    assert isinstance(compact, bool), "compact must be a bool"
    labels = ("Valid Grid", "Uniform Grid", "Non-Uniform Grid") if compact else (
        "Valid Grid (Uniform & Water Color)", "Uniform Only", "Non-Uniform")
    assert len(labels) == 3
    return [Patch(facecolor=c, alpha=0.3, label=lab) for c, lab in zip(("green", "purple", "red"), labels)]


def _new_debug_axes(slice_img: np.ndarray, size: int) -> Tuple[plt.Figure, Axes]:
    assert slice_img.ndim == 3, "slice must be (H, W, 3)"
    assert size > 0, "figure size must be positive"
    fig, ax = plt.subplots(figsize=(size, size))
    ax.imshow(slice_img)
    return fig, ax


def _finish_debug_axes(ax: Axes, title: str, legend: List[Any]) -> None:
    assert title, "title must be non-empty"
    assert isinstance(legend, list), "legend must be a list"
    ax.set_title(title)
    ax.axis("off")
    ax.margins(0.01)
    if legend:
        ax.legend(handles=legend, **_LEGEND_KW)


def _plot_grid_filtered(ax: Axes, grid_filtered: np.ndarray, faded: bool) -> List[Line2D]:
    assert isinstance(faded, bool), "faded must be a bool"
    assert grid_filtered.ndim in (1, 2), "candidates must be (N, 2) or empty"
    if len(grid_filtered) == 0:
        return []
    if faded:
        ax.scatter(grid_filtered[:, 1], grid_filtered[:, 0], c="orange", s=30, alpha=0.4)
        return [_marker(f"Grid Filtered Pool ({len(grid_filtered)})", "orange", alpha=0.4)]
    ax.scatter(grid_filtered[:, 1], grid_filtered[:, 0], c="orange", s=30, edgecolor="black", lw=0.5)
    return [_marker(f"Grid Filtered ({len(grid_filtered)})", "orange")]


def _plot_final_points(ax: Axes, final_points_xy: Optional[np.ndarray]) -> List[Line2D]:
    assert final_points_xy is None or isinstance(final_points_xy, np.ndarray), "points must be an array"
    if final_points_xy is None or len(final_points_xy) == 0:
        return []
    assert final_points_xy.ndim == 2, "final points must be (N, 2)"
    ax.scatter(final_points_xy[:, 0], final_points_xy[:, 1], c="red", s=60, marker="X", edgecolor="white", lw=1)
    return [_marker(f"Final Prompts ({len(final_points_xy)})", "red", marker="X", size=12)]


def _plot_candidates(ax: Axes, candidates: np.ndarray, label: str, color: str) -> List[Line2D]:
    assert candidates.ndim in (1, 2), "candidates must be (N, 2) or empty"
    assert label, "label must be non-empty"
    if len(candidates) == 0:
        return []
    ax.scatter(candidates[:, 1], candidates[:, 0], c=color, s=15, alpha=0.6)
    return [_marker(label, color)]


def _plot_distance_heatmap(ax: Axes, slice_img: np.ndarray, water_lab: torch.Tensor, threshold: int, device: str) -> Patch:
    assert water_lab.shape == (3,), "water_lab must be (3,)"
    assert threshold > 0, "threshold must be positive"
    dist_map = torch.linalg.norm(rgb_to_lab_gpu(slice_img, device) - water_lab, dim=2).cpu().numpy()
    vmax = threshold * 2
    cmap = plt.get_cmap("viridis_r")
    ax.imshow(np.ma.masked_where(dist_map > vmax, dist_map), alpha=0.5, cmap=cmap,
              norm=mcolors.Normalize(vmin=0, vmax=vmax))
    return Patch(facecolor=cmap(0.5), alpha=0.5, label=f"Color Distance (<= {vmax})")


def _stage_figures(slice_img: np.ndarray, d: Dict, plot_candidates: np.ndarray, idx: int, shortcut: bool,
                   grid_size: int) -> Dict[str, plt.Figure]:
    assert slice_img.ndim == 3, "slice must be (H, W, 3)"
    assert grid_size > 0, "grid_size must be positive"
    uniform, water, shape = d.get("uniform_grids"), d.get("water_color_grids"), slice_img.shape[:2]
    initial = d.get("initial_candidates", np.array([]))
    grid_filtered = d.get("grid_filtered_candidates", np.array([]))
    figures = {}

    grids = (uniform, water) if uniform is not None and water is not None else None
    fig, ax = _new_debug_axes(slice_img, 8)
    if grids is not None:
        _draw_grid_overlay(ax, grids[0], grids[1], shape, grid_size)
    _finish_debug_axes(ax, f"Grid Validation | Slice {idx}" + (" (Shortcut)" if shortcut else ""),
                       _grid_legend(compact=False) if grids is not None else [])
    figures["stage1_grid_validation"] = fig

    fig, ax = _new_debug_axes(slice_img, 8)
    legend: List[Any] = []
    if grids is not None:
        _draw_grid_overlay(ax, grids[0], grids[1], shape, grid_size)
        legend.append(Patch(facecolor="green", alpha=0.3, label="Valid Grid"))
    legend += _plot_candidates(ax, plot_candidates, f"Unselected Points ({len(plot_candidates)} | {len(initial)})", "gray")
    legend += _plot_grid_filtered(ax, grid_filtered, faded=False)
    _finish_debug_axes(ax, f"Point Selection over Grid | Slice {idx}", legend)
    figures["stage2_point_selection"] = fig

    fig, ax = _new_debug_axes(slice_img, 8)
    legend = _plot_grid_filtered(ax, grid_filtered, faded=True) + _plot_final_points(ax, d.get("final_points_xy"))
    _finish_debug_axes(ax, f"Final Point Selection | Slice {idx}", legend)
    figures["stage3_final_selection"] = fig
    return figures


def build_debug_figures(
    slice_img: np.ndarray,
    diagnostics: Dict,
    threshold: int,
    slice_index: int,
    is_shortcut: bool,
    show_stages: bool = True,
    show_heatmap: bool = True,
    water_lab: Optional[torch.Tensor] = None,
    device: str = "cpu",
    grid_size: int = config.GRID_SIZE,
) -> Dict[str, plt.Figure]:
    assert slice_img.ndim == 3, "slice must be (H, W, 3)"
    assert grid_size > 0, "grid_size must be positive"
    plot_candidates = _sample_plot_candidates(diagnostics, grid_size)
    figures = _stage_figures(slice_img, diagnostics, plot_candidates, slice_index, is_shortcut, grid_size) \
        if show_stages else {}

    fig, ax = _new_debug_axes(slice_img, 10)
    legend: List[Any] = []
    if show_heatmap and water_lab is not None:
        legend.append(_plot_distance_heatmap(ax, slice_img, water_lab, threshold, device))
    uniform, water = diagnostics.get("uniform_grids"), diagnostics.get("water_color_grids")
    if uniform is not None and water is not None:
        _draw_grid_overlay(ax, uniform, water, slice_img.shape[:2], grid_size, alpha=0.25)
        legend += _grid_legend(compact=True)
    initial = diagnostics.get("initial_candidates", np.array([]))
    legend += _plot_candidates(ax, plot_candidates, f"Sampled Initial ({len(plot_candidates)} of {len(initial)})", "yellow")
    legend += _plot_grid_filtered(ax, diagnostics.get("grid_filtered_candidates", np.array([])), faded=False)
    legend += _plot_final_points(ax, diagnostics.get("final_points_xy"))
    _finish_debug_axes(ax, f"Final Composite Overlay | Slice {slice_index}" + (" (Shortcut)" if is_shortcut else ""),
                       legend)
    figures["stage4_final_overlay"] = fig
    return figures


def save_debug_visualization(
    figures: Dict[str, plt.Figure],
    output_dir: str,
    image_base: str,
    slice_index: int,
    threshold: int,
) -> None:
    assert figures, "no figures to save"
    assert slice_index >= 0, "slice_index must be non-negative"
    os.makedirs(output_dir, exist_ok=True)
    base = os.path.join(output_dir, f"{image_base}_slice_{slice_index}_thresh{threshold}")
    for stage_name, fig in figures.items():
        fig.savefig(f"{base}_{stage_name}.png", bbox_inches="tight", dpi=200)
        plt.close(fig)
    print(f"Saved debug viz to: {output_dir}")
