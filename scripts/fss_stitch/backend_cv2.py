import sys
from typing import Any, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

_WAIT_MS = 16
_MAX_FRAMES = 6 * 3600 * 1000 // _WAIT_MS
_ENTER_KEYS = (13, 32)
_ESC = 27
_BOX_COLORS = [(0, 255, 0), (0, 255, 255), (0, 165, 255), (0, 0, 255), (255, 0, 255)]


def cv2_scale(img_pil: Image.Image, max_side: int = 1400) -> Tuple[np.ndarray, float]:
    assert max_side > 0, "max_side must be positive"
    w, h = img_pil.size
    assert w > 0 and h > 0, "image must be non-empty"
    scale = min(1.0, max_side / w, max_side / h)
    dw, dh = max(1, round(w * scale)), max(1, round(h * scale))
    rgb = np.array(img_pil.convert("RGB"))
    return cv2.resize(rgb[:, :, ::-1], (dw, dh)), scale


def has_cv2_display() -> bool:
    assert hasattr(cv2, "namedWindow"), "OpenCV must provide window functions"
    try:
        cv2.namedWindow("_probe_", cv2.WINDOW_NORMAL)
        cv2.destroyWindow("_probe_")
    except Exception:
        return False
    return True


class _CropPicker:
    def __init__(self, disp: np.ndarray, dcw: int, dch: int, crop_w: int, crop_h: int) -> None:
        assert disp.ndim == 3, "display image must be (H, W, 3)"
        assert dcw > 0 and dch > 0, "display crop must be non-empty"
        self.disp, self.dcw, self.dch, self.crop_w, self.crop_h = disp, dcw, dch, crop_w, crop_h
        self.mx, self.my = disp.shape[1] // 2, disp.shape[0] // 2
        self.locked: Optional[Tuple[int, int]] = None

    def frame(self) -> np.ndarray:
        assert self.dcw > 0 and self.dch > 0, "display crop size must be positive"
        assert self.disp.ndim == 3, "display image must be (H, W, 3)"
        dh, dw = self.disp.shape[:2]
        lx, ly = self.locked if self.locked else (self.mx, self.my)
        rx0 = max(0, min(lx - self.dcw // 2, dw - self.dcw))
        ry0 = max(0, min(ly - self.dch // 2, dh - self.dch))
        out = self.disp.copy()
        col = (0, 255, 255) if self.locked else (0, 255, 0)
        cv2.rectangle(out, (rx0, ry0), (rx0 + self.dcw, ry0 + self.dch), col, 2)
        msg = ("Locked — press Enter to confirm, click to reposition"
               if self.locked else
               f"Move mouse. Click to lock. Enter to confirm.  [{self.crop_w}×{self.crop_h} px]")
        cv2.putText(out, msg, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, col, 2)
        assert out.shape == self.disp.shape
        return out

    def mouse(self, ev: int, x: int, y: int, *_: Any) -> None:
        assert isinstance(ev, int), "cv2 passes an integer event code"
        assert x >= -1 and y >= -1, "unexpected mouse position"
        self.mx, self.my = x, y
        if ev == cv2.EVENT_LBUTTONDOWN:
            self.locked = (x, y)


def select_center_fixed_crop_cv2(image: Image.Image, crop_w: int, crop_h: int, title: str) -> List[int]:
    assert crop_w > 0 and crop_h > 0, "crop size must be positive"
    orig_w, orig_h = image.size
    disp, scale = cv2_scale(image)
    picker = _CropPicker(disp, max(1, round(crop_w * scale)), max(1, round(crop_h * scale)), crop_w, crop_h)
    win = title[:60]
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(win, picker.mouse)
    for _ in range(_MAX_FRAMES):
        cv2.imshow(win, picker.frame())
        key = cv2.waitKey(_WAIT_MS) & 0xFF
        if key in _ENTER_KEYS and picker.locked:
            break
        if key == _ESC:
            cv2.destroyWindow(win)
            sys.exit(1)
    else:
        cv2.destroyWindow(win)
        raise SystemExit("Timed out waiting for input.")
    cv2.destroyWindow(win)
    assert picker.locked is not None
    lx, ly = picker.locked
    ox0 = max(0, min(round((lx - picker.dcw / 2) / scale), orig_w - crop_w))
    oy0 = max(0, min(round((ly - picker.dch / 2) / scale), orig_h - crop_h))
    result = [ox0, oy0, ox0 + crop_w, oy0 + crop_h]
    print(f"  Crop: {result}")
    return result


class _BoxPicker:
    def __init__(self, disp: np.ndarray) -> None:
        assert disp.ndim == 3, "display image must be (H, W, 3)"
        self.disp = disp
        self.down = False
        self.x0 = self.y0 = self.x1 = self.y1 = 0
        self.boxes: List[Tuple[int, int, int, int]] = []
        assert not self.boxes

    def frame(self) -> np.ndarray:
        assert self.disp.ndim == 3, "display image must be (H, W, 3)"
        assert all(len(b) == 4 for b in self.boxes), "boxes must be [x0, y0, x1, y1]"
        out = self.disp.copy()
        for i, (bx0, by0, bx1, by1) in enumerate(self.boxes):
            col = _BOX_COLORS[i % len(_BOX_COLORS)]
            cv2.rectangle(out, (bx0, by0), (bx1, by1), col, 2)
            cv2.putText(out, f"#{i+1}", (bx0+3, by0+18), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2)
        if self.down:
            cv2.rectangle(out, (self.x0, self.y0), (self.x1, self.y1), (255, 255, 255), 1)
        msg = f"{len(self.boxes)} box(es). Drag to add more. [U] undo. Enter to finish."
        cv2.putText(out, msg, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (200, 200, 200), 2)
        assert out.shape == self.disp.shape
        return out

    def mouse(self, ev: int, x: int, y: int, *_: Any) -> None:
        assert isinstance(ev, int), "cv2 passes an integer event code"
        assert x >= -1 and y >= -1, "unexpected mouse position"
        if ev == cv2.EVENT_LBUTTONDOWN:
            self.down = True
            self.x0 = self.x1 = x
            self.y0 = self.y1 = y
        elif ev == cv2.EVENT_MOUSEMOVE and self.down:
            self.x1, self.y1 = x, y
        elif ev == cv2.EVENT_LBUTTONUP and self.down:
            self.down = False
            bx0, bx1 = sorted([self.x0, x])
            by0, by1 = sorted([self.y0, y])
            if abs(bx1-bx0) > 4 and abs(by1-by0) > 4:
                self.boxes.append((bx0, by0, bx1, by1))


def _run_box_window(picker: _BoxPicker, win: str) -> None:
    assert win, "window name must be non-empty"
    assert picker.disp.size > 0, "display image must be non-empty"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(win, picker.mouse)
    for _ in range(_MAX_FRAMES):
        cv2.imshow(win, picker.frame())
        key = cv2.waitKey(_WAIT_MS) & 0xFF
        if key in _ENTER_KEYS and picker.boxes:
            break
        if key == ord('u') and picker.boxes:
            picker.boxes.pop()
        elif key == _ESC:
            cv2.destroyWindow(win)
            sys.exit(1)
    else:
        cv2.destroyWindow(win)
        raise SystemExit("Timed out waiting for input.")
    cv2.destroyWindow(win)


def select_bboxes_cv2(image: Image.Image, label: str = "support") -> List[List[int]]:
    assert label, "label must be non-empty"
    disp, scale = cv2_scale(image)
    assert scale > 0, "scale must be positive"
    picker = _BoxPicker(disp)
    _run_box_window(picker, f"Bbox — {label}"[:60])
    if not picker.boxes:
        print("No bounding boxes drawn. Aborting.")
        sys.exit(1)
    bboxes = [[round(bx0/scale), round(by0/scale), round(bx1/scale), round(by1/scale)]
              for bx0, by0, bx1, by1 in picker.boxes]
    print(f"  {label} bboxes: {bboxes}")
    return bboxes
