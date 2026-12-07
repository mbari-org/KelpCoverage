from typing import Any, Dict
import numpy as np
import torch
import torch.nn.functional as F


WATER_PROMPTS = frozenset({
    "water", "ocean", "sea", "ocean water", "sea water", "water surface", "sea surface",
    "blue",
})


NO_BOXES = np.empty((0, 4), dtype=np.float32)


def is_background_prompt(prompt: str) -> bool:
    assert WATER_PROMPTS, "WATER_PROMPTS must be non-empty"
    assert isinstance(prompt, str), "prompt must be a string"
    p = prompt.lower().strip()
    return p in WATER_PROMPTS or p.startswith("not ")


def to_numpy_boxes(boxes: Any) -> np.ndarray:
    assert boxes is None or hasattr(boxes, "__len__"), "boxes must be a sequence"
    if boxes is None or len(boxes) == 0:
        return NO_BOXES
    out = boxes.cpu().numpy() if isinstance(boxes, torch.Tensor) else np.asarray(boxes)
    assert out.ndim == 2 and out.shape[1] == 4, "boxes must be (N, 4)"
    return out


def union_masks(masks: Any, h: int, w: int, device: str, scale: float) -> torch.Tensor:
    assert h > 0 and w > 0, "mask size must be positive"
    assert 0.0 < scale <= 1.0, "scale must be in (0, 1]"
    detected = torch.zeros((h, w), dtype=torch.bool, device=device)
    if masks is None:
        return detected
    for i in range(len(masks)):
        m = masks[i, 0].to(device)
        if scale < 1.0:
            m = F.interpolate(m.float().unsqueeze(0).unsqueeze(0), (h, w), mode="nearest").bool().squeeze()
        detected |= m
    return detected


def or_instance_mask(detected: torch.Tensor, mask: Any, device: str) -> torch.Tensor:
    assert detected.dtype == torch.bool, "detected must be bool"
    assert mask.ndim in (2, 3), "instance mask must be 2D or 3D"
    if mask.ndim == 3:
        mask = mask[0]
    if isinstance(mask, np.ndarray):
        return detected | torch.from_numpy(mask.astype(bool)).to(device)
    return detected | mask.bool().to(device)


@torch.inference_mode()
def _streaming_grounding(proc: Any, state: Dict) -> Dict:
    assert "geometric_prompt" in state, "geometric prompt must be set"
    from sam3.model import box_ops
    from sam3.model.data_misc import interpolate

    assert "backbone_out" in state, "set_image must be called first"
    outputs = proc.model.forward_grounding(
        backbone_out=state["backbone_out"],
        find_input=proc.find_stage,
        geometric_prompt=state["geometric_prompt"],
        find_target=None,
    )
    presence = outputs["presence_logit_dec"].sigmoid().unsqueeze(1)
    probs = (outputs["pred_logits"].sigmoid() * presence).squeeze(-1)
    keep = probs > proc.confidence_threshold
    out_masks = outputs["pred_masks"][keep]

    img_h, img_w = state["original_height"], state["original_width"]
    scale_fct = torch.tensor([img_w, img_h, img_w, img_h], device=proc.device)
    boxes = box_ops.box_cxcywh_to_xyxy(outputs["pred_boxes"][keep]) * scale_fct[None, :]

    # Upscale one mask at a time so peak memory is one H x W float, not N of them.
    union = torch.zeros((img_h, img_w), dtype=torch.bool, device=proc.device)
    for i in range(len(out_masks)):
        up = interpolate(out_masks[i:i + 1].unsqueeze(1), (img_h, img_w), mode="bilinear", align_corners=False)
        union |= up.sigmoid().squeeze() > 0.5

    union_4d = union.unsqueeze(0).unsqueeze(0)
    state.update(masks_logits=union_4d.float(), masks=union_4d, boxes=boxes, scores=probs[keep])
    return state


def set_text_prompt_streaming(proc: Any, prompt: str, state: Dict) -> Dict:
    assert isinstance(state, dict), "state must be a dict"
    assert prompt, "prompt must be non-empty"
    if "backbone_out" not in state:
        raise ValueError("You must call set_image before set_text_prompt")
    state["backbone_out"].update(proc.model.backbone.forward_text([prompt], device=proc.device))
    if "geometric_prompt" not in state:
        state["geometric_prompt"] = proc.model._get_dummy_prompt()
    return _streaming_grounding(proc, state)
