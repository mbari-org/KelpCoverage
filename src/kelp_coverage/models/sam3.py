import json
import os
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import torch
from PIL import Image as PILImage
from kelp_coverage import config
from kelp_coverage.models.download import ensure_sam3, ensure_sam3_bpe
from kelp_coverage.models.sam3_fss import fss_confidence_map, fss_norm_boxes, fss_query_region, resolve_canvas_path
from kelp_coverage.models.sam3_masks import (
    NO_BOXES, WATER_PROMPTS, is_background_prompt, or_instance_mask, set_text_prompt_streaming, to_numpy_boxes, union_masks,
)
from kelp_coverage.models.sam3_setup import (
    enable_fast_cuda_math, free_cuda, install_pkg_resources_shim, load_sam3_weights, require_cuda,
)


class SAM3Model:
    def __init__(
        self,
        checkpoint: str,
        device: str,
        text_prompt: Optional[str] = None,
        score_threshold: Optional[float] = None,
        mode: str = config.SAM3_MODE,
        stream_mask_upscale: bool = False,
    ) -> None:
        assert mode in config.SAM3_MODES, f"unknown SAM3 mode '{mode}'"
        assert checkpoint, "checkpoint must be non-empty"
        require_cuda(device)
        install_pkg_resources_shim()
        from sam3.model.sam3_image_processor import Sam3Processor
        from sam3.model_builder import build_sam3_image_model

        self.device = device
        self.mode: str = mode
        self.text_prompt: str = text_prompt if text_prompt is not None else config.SAM3_TEXT_PROMPT
        self.score_threshold: float = (
            score_threshold if score_threshold is not None else config.SAM3_SCORE_THRESHOLD
        )
        self.stream_mask_upscale: bool = stream_mask_upscale
        enable_fast_cuda_math(device)

        print("Loading SAM3...", flush=True)
        with torch.device(device):
            raw_model = build_sam3_image_model(
                device=device, checkpoint_path=None, load_from_HF=False,
                bpe_path=ensure_sam3_bpe(), enable_inst_interactivity=True,
            )
        load_sam3_weights(raw_model, ensure_sam3(checkpoint))
        self.model = raw_model.eval()
        self.processor = Sam3Processor(raw_model, device=device, confidence_threshold=self.score_threshold)
        self._fss_canvas_size: int = config.FSS_CANVAS_SIZE
        self._fss_query_region: Optional[Tuple[int, int, int, int]] = None
        self._fss_support_canvas_full: Optional[PILImage.Image] = None
        self._fss_norm_boxes: List[List[float]] = []

    def _orient(self, detected: torch.Tensor, h: int, w: int) -> torch.Tensor:
        assert detected.shape == (h, w), "detected mask has wrong size"
        assert detected.dtype == torch.bool, "detected must be bool"
        if not detected.any() and self.text_prompt.lower() in WATER_PROMPTS:
            return torch.ones((h, w), dtype=torch.bool, device=self.device)
        return detected if is_background_prompt(self.text_prompt) else ~detected

    def _detect_water(self, state: Dict, h: int, w: int, scale: float) -> torch.Tensor:
        assert h > 0 and w > 0, "mask size must be positive"
        assert "backbone_out" in state, "set_image must be called first"
        self.processor.reset_all_prompts(state)
        state = self.processor.set_text_prompt("water", state)
        return union_masks(state.get("masks"), h, w, self.device, scale)

    def _predict_points(self, state: Dict, points_xy: np.ndarray) -> np.ndarray:
        assert points_xy.ndim == 2 and len(points_xy) > 0, "points_xy must be non-empty (N, 2)"
        masks, scores, _ = self.model.predict_inst(
            state,
            point_coords=points_xy.astype(np.float32),
            point_labels=np.ones(len(points_xy), dtype=np.int32),
            multimask_output=config.SAM3_MULTIMASK_OUTPUT,
        )
        assert len(masks) == len(scores) and len(scores) > 0, "predict_inst returned no masks"
        return masks[int(np.argmax(scores))].astype(bool)

    @torch.inference_mode()
    def segment_text(self, slice_img: np.ndarray, merge_water_mask: bool = False) -> Tuple[torch.Tensor, np.ndarray]:
        assert slice_img.ndim == 3, "slice_img must be (H, W, 3)"
        assert self.text_prompt, "text_prompt must be set"
        mask_cpu, boxes_np = self._segment_text(slice_img, merge_water_mask)
        free_cuda()
        return mask_cpu, boxes_np

    def _segment_text(self, slice_img: np.ndarray, merge_water_mask: bool) -> Tuple[torch.Tensor, np.ndarray]:
        assert slice_img.dtype == np.uint8, "slice_img must be uint8"
        h, w = slice_img.shape[:2]
        assert h > 0 and w > 0, "slice must be non-empty"
        state = self.processor.set_image(PILImage.fromarray(slice_img))
        scale = 1.0
        if self.stream_mask_upscale:
            state = set_text_prompt_streaming(self.processor, self.text_prompt, state)
        else:
            scale = min(1.0, self.processor.resolution / max(h, w))
            if scale < 1.0:
                state["original_height"] = round(h * scale)
                state["original_width"] = round(w * scale)
            state = self.processor.set_text_prompt(self.text_prompt, state)

        detected = union_masks(state.get("masks"), h, w, self.device, scale)
        boxes_np = to_numpy_boxes(state.get("boxes"))
        if scale < 1.0 and len(boxes_np) > 0:
            boxes_np = (boxes_np / scale).astype(np.float32)
        if merge_water_mask and not is_background_prompt(self.text_prompt):
            detected = detected & ~self._detect_water(state, h, w, scale)
        return self._orient(detected, h, w).cpu(), boxes_np

    def segment_points(self, slice_img: np.ndarray, points_xy: np.ndarray) -> torch.Tensor:
        assert slice_img.ndim == 3, "slice_img must be (H, W, 3)"
        assert points_xy.ndim == 2, "points_xy must be (N, 2)"
        h, w = slice_img.shape[:2]
        if len(points_xy) == 0:
            return torch.zeros((h, w), dtype=torch.bool, device=self.device)
        state = self.processor.set_image(PILImage.fromarray(slice_img))
        return torch.from_numpy(self._predict_points(state, points_xy)).to(self.device)

    def _predict_box(self, state: Dict, box: np.ndarray, points_xy: np.ndarray) -> Any:
        assert box.shape == (4,), "box must be (4,)"
        assert points_xy.ndim == 2, "points_xy must be (N, 2)"
        x0, y0, x1, y1 = box
        inside = (
            (points_xy[:, 0] >= x0) & (points_xy[:, 0] <= x1) &
            (points_xy[:, 1] >= y0) & (points_xy[:, 1] <= y1)
        )
        pts_in = points_xy[inside]
        has_pts = len(pts_in) > 0
        masks, _, _ = self.model.predict_inst(
            state,
            point_coords=pts_in.astype(np.float32) if has_pts else None,
            point_labels=np.ones(len(pts_in), dtype=np.int32) if has_pts else None,
            box=box[None, :],
            multimask_output=False,
        )
        return masks[0]

    def segment_combined(self, slice_img: np.ndarray, points_xy: np.ndarray) -> Tuple[torch.Tensor, np.ndarray]:
        assert slice_img.ndim == 3, "slice_img must be (H, W, 3)"
        assert points_xy.ndim == 2, "points_xy must be (N, 2)"
        h, w = slice_img.shape[:2]
        state = self.processor.set_image(PILImage.fromarray(slice_img))
        state = self.processor.set_text_prompt(self.text_prompt, state)
        boxes_np = to_numpy_boxes(state.get("boxes"))
        detected = torch.zeros((h, w), dtype=torch.bool, device=self.device)

        if len(boxes_np) == 0:
            if len(points_xy) == 0:
                return detected, NO_BOXES
            return torch.from_numpy(self._predict_points(state, points_xy)).to(self.device), NO_BOXES

        for box in boxes_np:
            detected = or_instance_mask(detected, self._predict_box(state, box, points_xy), self.device)
        mask = detected if self.text_prompt.lower() in WATER_PROMPTS else ~detected
        return mask, boxes_np

    @torch.inference_mode()
    def segment_hierarchical(
        self, slice_img: np.ndarray, merge_water_mask: bool = False
    ) -> Tuple[torch.Tensor, np.ndarray, np.ndarray]:
        assert slice_img.ndim == 3, "slice_img must be (H, W, 3)"
        assert self.text_prompt, "text_prompt must be set"
        result = self._segment_hierarchical(slice_img, merge_water_mask)
        free_cuda()
        return result

    def _segment_hierarchical(
        self, slice_img: np.ndarray, merge_water_mask: bool
    ) -> Tuple[torch.Tensor, np.ndarray, np.ndarray]:
        assert slice_img.dtype == np.uint8, "slice_img must be uint8"
        h, w = slice_img.shape[:2]
        assert h > 0 and w > 0, "slice must be non-empty"
        state = self.processor.set_image(PILImage.fromarray(slice_img))
        state = self.processor.set_text_prompt(self.text_prompt, state)
        boxes_np = to_numpy_boxes(state.get("boxes"))
        detected = torch.zeros((h, w), dtype=torch.bool, device=self.device)
        box_centers = np.empty((0, 2), dtype=np.float32)

        if len(boxes_np) > 0:
            box_centers = np.stack(
                [(boxes_np[:, 0] + boxes_np[:, 2]) / 2, (boxes_np[:, 1] + boxes_np[:, 3]) / 2], axis=1,
            )
            masks, _, _ = self.model.predict_inst(
                state, point_coords=None, point_labels=None, box=boxes_np, multimask_output=False,
            )
            for i in range(len(masks)):
                detected = or_instance_mask(detected, masks[i], self.device)

        if merge_water_mask and not is_background_prompt(self.text_prompt):
            detected = detected & ~self._detect_water(state, h, w, 1.0)
        return self._orient(detected, h, w).cpu(), box_centers, boxes_np

    def init_fss_support(self, stitch_json_path: str) -> None:
        assert os.path.isfile(stitch_json_path), f"stitch JSON not found: {stitch_json_path}"
        canvas = config.FSS_CANVAS_SIZE
        with open(stitch_json_path) as fh:
            info = json.load(fh)
        assert "stitched_image" in info, "stitch JSON must name 'stitched_image'"

        stitched = PILImage.open(resolve_canvas_path(info["stitched_image"], stitch_json_path)).convert("RGB")
        if stitched.size != (canvas, canvas):
            stitched = stitched.resize((canvas, canvas), PILImage.Resampling.BILINEAR)

        self._fss_canvas_size = canvas
        self._fss_query_region = fss_query_region(info, canvas)
        self._fss_support_canvas_full = stitched
        self._fss_norm_boxes = fss_norm_boxes(info, canvas)
        self.processor.confidence_threshold = self.score_threshold

        qx0, qy0, qx1, qy1 = self._fss_query_region
        print(f"FSS support: layout={info.get('layout_type', '1shot')} "
              f"query=({qx0},{qy0})-({qx1},{qy1}) exemplars={len(self._fss_norm_boxes)} "
              f"confidence={self.score_threshold}")

    def _build_fss_canvas(self, slice_img: np.ndarray) -> Tuple[PILImage.Image, Dict[str, int]]:
        assert slice_img.dtype == np.uint8, "slice_img must be uint8"
        if self._fss_support_canvas_full is None or self._fss_query_region is None:
            raise RuntimeError("Call model.init_fss_support(stitch_json_path) before segment_fss().")
        assert slice_img.ndim == 3, "slice_img must be (H, W, 3)"
        qx0, qy0, qx1, qy1 = self._fss_query_region
        qw, qh = qx1 - qx0, qy1 - qy0
        canvas = self._fss_support_canvas_full.copy()
        canvas.paste(PILImage.fromarray(slice_img).resize((qw, qh), PILImage.Resampling.BILINEAR), (qx0, qy0))
        return canvas, {"qx0": qx0, "qy0": qy0, "qx1": qx1, "qy1": qy1, "qw": qw, "qh": qh}

    def _run_fss(self, canvas: PILImage.Image) -> Dict:
        assert canvas.size == (self._fss_canvas_size, self._fss_canvas_size), "canvas has wrong size"
        assert self._fss_norm_boxes, "no FSS exemplar boxes loaded"
        state = self.processor.set_image(canvas)
        self.processor.reset_all_prompts(state)
        if self.text_prompt and self.text_prompt not in WATER_PROMPTS:
            state = self.processor.set_text_prompt(self.text_prompt, state)
        for norm_box in self._fss_norm_boxes:
            state = self.processor.add_geometric_prompt(box=norm_box, label=True, state=state)
        return state

    @torch.inference_mode()
    def segment_fss(self, slice_img: np.ndarray, return_canvas: bool = False) -> Any:
        assert slice_img.dtype == np.uint8, "slice_img must be uint8"
        assert slice_img.ndim == 3, "slice_img must be (H, W, 3)"
        h, w = slice_img.shape[:2]
        canvas, layout = self._build_fss_canvas(slice_img)
        state = self._run_fss(canvas)

        masks = state.get("masks")
        size = self._fss_canvas_size
        canvas_detected = torch.zeros((size, size), dtype=torch.bool)
        if masks is not None and len(masks) > 0:
            canvas_detected = torch.max(masks[:, 0], dim=0)[0].int().cpu().bool()

        region = (layout["qx0"], layout["qy0"], layout["qx1"], layout["qy1"])
        query_np = canvas_detected[region[1]:region[3], region[0]:region[2]].numpy().astype(np.uint8) * 255
        kelp = np.array(PILImage.fromarray(query_np).resize((w, h), PILImage.Resampling.NEAREST)) > 127
        water_mask = (~torch.from_numpy(kelp)).to(self.device)

        if not return_canvas:
            free_cuda()
            return water_mask
        conf_map = fss_confidence_map(state, region, h, w)
        free_cuda()
        return water_mask, canvas, canvas_detected.numpy(), conf_map
