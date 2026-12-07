import sys
from typing import List, Optional

from PIL import Image

from fss_stitch.model import BACKENDS


def resolve_backend(backend: str) -> str:
    assert backend in BACKENDS, f"unknown backend {backend!r}"
    if backend != "auto":
        return backend
    try:
        from fss_stitch.backend_cv2 import has_cv2_display
    except ImportError:
        return "web"
    resolved = "cv2" if has_cv2_display() else "web"
    assert resolved in BACKENDS
    return resolved


def _require_matplotlib(message: str) -> None:
    assert message, "message must be non-empty"
    try:
        import matplotlib.pyplot  # noqa: F401
    except ImportError:
        print(message)
        sys.exit(1)


def select_region(image: Image.Image, title: str, optional: bool = False) -> Optional[List[int]]:
    assert title, "title must be non-empty"
    assert image.width > 0 and image.height > 0, "image must be non-empty"
    _require_matplotlib("pip install matplotlib")
    from fss_stitch.backend_mpl import select_region_mpl
    return select_region_mpl(image, title, optional)


def select_bboxes(image: Image.Image, label: str = "support", backend: str = "auto") -> List[List[int]]:
    assert label, "label must be non-empty"
    assert image.width > 0 and image.height > 0, "image must be non-empty"
    resolved = resolve_backend(backend)
    if resolved == "cv2":
        from fss_stitch.backend_cv2 import select_bboxes_cv2
        return select_bboxes_cv2(image, label)
    if resolved == "web":
        from fss_stitch.backend_web import web_select_bboxes
        return web_select_bboxes(image, label)
    _require_matplotlib("pip install matplotlib or opencv-python")
    from fss_stitch.backend_mpl import select_bboxes_mpl
    return select_bboxes_mpl(image, label)


def select_center_fixed_crop(image: Image.Image, crop_w: int, crop_h: int, title: str,
                             backend: str = "auto") -> List[int]:
    assert crop_w > 0 and crop_h > 0, "crop size must be positive"
    assert title, "title must be non-empty"
    resolved = resolve_backend(backend)
    if resolved == "cv2":
        from fss_stitch.backend_cv2 import select_center_fixed_crop_cv2
        return select_center_fixed_crop_cv2(image, crop_w, crop_h, title)
    if resolved == "web":
        from fss_stitch.backend_web import web_select_crop
        return web_select_crop(image, crop_w, crop_h, title)
    _require_matplotlib("pip install matplotlib or opencv-python")
    from fss_stitch.backend_mpl import select_center_fixed_crop_mpl
    return select_center_fixed_crop_mpl(image, crop_w, crop_h, title)
