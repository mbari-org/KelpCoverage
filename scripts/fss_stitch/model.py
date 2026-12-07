from dataclasses import dataclass, field
from typing import Optional

CANVAS_SIZE = 1008
SUPPORT_RATIO = 0.6
SUPPORT_RATIO_NSHOT = 0.33
LAYOUTS = ("1shot", "l_shape", "horizontal_strip", "vertical_strip")
BACKENDS = ("auto", "web", "cv2", "mpl")


@dataclass
class SupportRegion:
    image_path: str
    crop_xyxy: Optional[list] = None
    bboxes_xyxy: list = field(default_factory=list)
