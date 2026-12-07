from typing import List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from segment_anything.utils.transforms import ResizeLongestSide
from ultralytics import SAM as UltralyticsSAM

from kelp_coverage import config
from kelp_coverage.models.download import ensure_mobile_sam


class MobileSAMModel:
    def __init__(self, checkpoint: str, device: str) -> None:
        assert checkpoint, "checkpoint must be non-empty"
        assert device == "cpu" or device.startswith("cuda"), f"unsupported device '{device}'"
        self.device = device
        self.model = UltralyticsSAM(ensure_mobile_sam(checkpoint)).model.to(device).eval()
        self.img_size: int = self.model.image_encoder.img_size
        self.transform = ResizeLongestSide(self.img_size)
        self.pixel_mean = torch.tensor(config.SAM_PIXEL_MEAN, device=device).view(-1, 1, 1)
        self.pixel_std = torch.tensor(config.SAM_PIXEL_STD, device=device).view(-1, 1, 1)

    def preprocess(self, slices: List[np.ndarray]) -> Tuple[torch.Tensor, List[Tuple[int, int]]]:
        assert slices, "at least one slice is required"
        assert all(s.ndim == 3 and s.shape[2] == 3 for s in slices), "slices must be (H, W, 3)"
        resized = [self.transform.apply_image(s) for s in slices]
        input_sizes = [(int(r.shape[0]), int(r.shape[1])) for r in resized]
        tensors = []
        for r in resized:
            t = torch.as_tensor(r, device=self.device, dtype=torch.float32).permute(2, 0, 1)
            t = (t - self.pixel_mean) / self.pixel_std
            tensors.append(F.pad(t, (0, self.img_size - t.shape[2], 0, self.img_size - t.shape[1])))
        return torch.stack(tensors), input_sizes

    def encode(self, batch: torch.Tensor) -> torch.Tensor:
        assert batch.ndim == 4 and batch.shape[1] == 3, "batch must be (B, 3, H, W)"
        assert batch.shape[2] == batch.shape[3] == self.img_size, "batch must be padded to img_size"
        with torch.no_grad():
            return self.model.image_encoder(batch)

    def decode(
        self,
        embedding: torch.Tensor,
        points_xy: np.ndarray,
        original_size: Tuple[int, int],
        input_size: Tuple[int, int],
    ) -> torch.Tensor:
        assert embedding.ndim == 4 and embedding.shape[0] == 1, "embedding must be (1, C, H, W)"
        assert points_xy.ndim == 2 and len(points_xy) > 0, "points_xy must be non-empty (N, 2)"
        input_points = self.transform.apply_coords(points_xy, original_size)
        pts_torch = torch.as_tensor(input_points, device=self.device, dtype=torch.float32).unsqueeze(0)
        labels_torch = torch.ones((1, len(input_points)), device=self.device, dtype=torch.int64)

        with torch.no_grad():
            sparse_emb, dense_emb = self.model.prompt_encoder(
                points=(pts_torch, labels_torch), boxes=None, masks=None,
            )
            low_res_masks, _ = self.model.mask_decoder(
                image_embeddings=embedding,
                image_pe=self.model.prompt_encoder.get_dense_pe(),
                sparse_prompt_embeddings=sparse_emb,
                dense_prompt_embeddings=dense_emb,
                multimask_output=False,
            )
        return self._postprocess(low_res_masks, input_size, original_size)[0, 0] > 0.0

    def _postprocess(
        self,
        masks: torch.Tensor,
        input_size: Tuple[int, int],
        original_size: Tuple[int, int],
    ) -> torch.Tensor:
        assert masks.ndim == 4, "masks must be (B, C, H, W)"
        assert input_size[0] <= self.img_size and input_size[1] <= self.img_size
        masks = F.interpolate(masks, size=(self.img_size, self.img_size), mode="bilinear", align_corners=False)
        masks = masks[..., :input_size[0], :input_size[1]]
        return F.interpolate(masks, size=tuple(original_size), mode="bilinear", align_corners=False)
