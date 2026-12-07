from dataclasses import dataclass, field
from typing import Any, Dict, Optional
from kelp_coverage import config as cfg


@dataclass(frozen=True)
class SliceParams:
    slice_size: int          = cfg.SLICE_SIZE
    slice_overlap: float     = cfg.SLICE_OVERLAP
    padding: int             = cfg.PADDING
    num_points: int          = cfg.NUM_POINTS
    threshold: int           = cfg.THRESHOLD
    grid_size: int           = cfg.GRID_SIZE
    std_threshold: float     = cfg.UNIFORMITY_STD_THRESHOLD
    uniform_thresh: float    = cfg.UNIFORM_GRID_THRESH
    water_thresh: float      = cfg.WATER_GRID_THRESH
    gpu_batch_size: int      = cfg.GPU_BATCH_SIZE
    downsample_factor: float = cfg.DOWNSAMPLE_FACTOR
    clahe: bool              = cfg.CLAHE_ENABLED
    merge_water_mask: bool   = False


@dataclass(frozen=True)
class MergeParams:
    hierarchical: bool           = cfg.HIERARCHICAL
    hierarchical_slice_size: int = cfg.HIERARCHICAL_SLICE_SIZE
    use_erosion: bool            = cfg.USE_EROSION_MERGE
    erosion_kernel: int          = cfg.EROSION_KERNEL_SIZE
    use_color_validation: bool   = cfg.USE_COLOR_VALIDATION
    color_threshold: float       = cfg.MERGE_COLOR_THRESHOLD
    lightness_threshold: float   = cfg.MERGE_LIGHTNESS_THRESHOLD
    sunglint_margin: float       = cfg.SUNGLINT_MARGIN


@dataclass(frozen=True)
class OutputParams:
    run_dir: str
    command_str: str
    run_args: Dict[str, Any] = field(default_factory=dict)
    site_name: str           = "site"
    tator_csv: Optional[str] = None
    verbose: bool            = False
    overwrite: bool          = False
    overlay: bool            = False
    slice_viz: bool          = False
    coarse_slice_viz: bool   = False
    threshold_viz: bool      = False
    erosion_viz: bool        = False
    slice_viz_max_size: int  = cfg.SLICE_VIZ_MAX_SIZE
