import sys
from typing import Any, List, Optional

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

_BOX_COLORS = ["lime", "cyan", "yellow", "orange", "magenta", "red"]


class _RectDrawer:
    # Raw press/motion/release events: RectangleSelector is unreliable across
    # matplotlib versions and WSL2 backends.
    def __init__(self, fig: Any, ax: Any) -> None:
        assert fig is not None and ax is not None, "figure and axes are required"
        self.fig, self.ax = fig, ax
        self.down = False
        self.x0: float = 0
        self.y0: float = 0
        self.live_rect: Optional[mpatches.Rectangle] = None
        self.committed: List[List[int]] = []
        for event, handler in (("button_press_event", self.press), ("motion_notify_event", self.motion),
                               ("button_release_event", self.release), ("key_press_event", self.key)):
            fig.canvas.mpl_connect(event, handler)
        assert not self.committed

    def commit(self, box: List[int]) -> None:
        assert len(box) == 4, "box must be [x0, y0, x1, y1]"
        assert len(box) == 4, "box must be [x0, y0, x1, y1]"
        assert box[2] > box[0] and box[3] > box[1], "box must be non-empty"

    def key(self, event: Any) -> None:
        assert event is not None, "event is required"
        assert self.fig is not None
        if event.key in ("enter", "escape"):
            plt.close(self.fig)

    def _clear_live(self) -> None:
        assert self.ax is not None and self.fig is not None
        assert self.live_rect is None or isinstance(self.live_rect, mpatches.Rectangle)
        if self.live_rect:
            self.live_rect.remove()
            self.live_rect = None

    def press(self, event: Any) -> None:
        assert self.ax is not None, "selector needs an axes"
        assert hasattr(event, "inaxes"), "matplotlib mouse event expected"
        assert event is not None, "event is required"
        if event.inaxes is not self.ax or event.button != 1:
            return
        self.down = True
        self.x0, self.y0 = event.xdata, event.ydata
        self._clear_live()
        self.fig.canvas.draw_idle()

    def motion(self, event: Any) -> None:
        assert self.ax is not None, "selector needs an axes"
        assert hasattr(event, "inaxes"), "matplotlib mouse event expected"
        assert event is not None, "event is required"
        if not self.down or event.inaxes is not self.ax:
            return
        x0, y0, x1, y1 = self.x0, self.y0, event.xdata, event.ydata
        if self.live_rect:
            self.live_rect.remove()
        self.live_rect = mpatches.Rectangle(
            (min(x0, x1), min(y0, y1)), abs(x1-x0), abs(y1-y0),
            lw=1.5, edgecolor="white", facecolor=(1, 1, 1, 0.1), linestyle="--",
        )
        self.ax.add_patch(self.live_rect)
        self.fig.canvas.draw_idle()

    def release(self, event: Any) -> None:
        assert self.ax is not None, "selector needs an axes"
        assert hasattr(event, "inaxes"), "matplotlib mouse event expected"
        assert event is not None, "event is required"
        if not self.down or event.button != 1:
            return
        self.down = False
        self._clear_live()
        if event.inaxes is not self.ax or event.xdata is None:
            self.fig.canvas.draw_idle()
            return
        x0, y0 = int(min(self.x0, event.xdata)), int(min(self.y0, event.ydata))
        x1, y1 = int(max(self.x0, event.xdata)), int(max(self.y0, event.ydata))
        if abs(x1-x0) < 5 or abs(y1-y0) < 5:
            self.fig.canvas.draw_idle()
            return
        box = [x0, y0, x1, y1]
        self.committed.append(box)
        self.commit(box)
        self.fig.canvas.draw_idle()


class _RegionDrawer(_RectDrawer):
    def __init__(self, fig: Any, ax: Any, title: str) -> None:
        assert ax is not None, "ax is required"
        super().__init__(fig, ax)
        assert title, "title must be non-empty"
        self.title = title

    def commit(self, box: List[int]) -> None:
        assert len(box) == 4, "box must be [x0, y0, x1, y1]"
        super().commit(box)
        for p in list(self.ax.patches):
            p.remove()
        self.ax.add_patch(mpatches.Rectangle(
            (box[0], box[1]), box[2]-box[0], box[3]-box[1], lw=2, edgecolor="lime", facecolor="none",
        ))
        self.ax.set_title(f"{self.title}\n{box} — close to confirm.", fontsize=10, color="green")
        self.fig.canvas.draw_idle()


class _BoxesDrawer(_RectDrawer):
    def commit(self, box: List[int]) -> None:
        super().commit(box)
        n = len(self.committed)
        assert n > 0, "commit follows an append"
        col = _BOX_COLORS[(n - 1) % len(_BOX_COLORS)]
        x0, y0, x1, y1 = box
        self.ax.add_patch(mpatches.Rectangle((x0, y0), x1-x0, y1-y0, lw=2, edgecolor=col, facecolor="none"))
        self.ax.text(x0+3, y0+14, f"#{n}", color=col, fontsize=9, fontweight="bold")
        self.ax.set_title(
            f"{n} box(es) drawn — draw more or press Enter/close to confirm.\nLast: {box}",
            fontsize=10, color="green",
        )
        self.fig.canvas.draw_idle()


def select_region_mpl(image: Image.Image, title: str, optional: bool = False) -> Optional[List[int]]:
    assert title, "title must be non-empty"
    img_np = np.array(image.convert("RGB"))
    assert img_np.ndim == 3, "image must be RGB"
    skip_hint = "  (close/Enter without drawing = use full image)" if optional else ""
    fig, ax = plt.subplots(figsize=(12, 8))
    ax.imshow(img_np)
    ax.set_title(f"{title}\nClick-drag to select.{skip_hint}", fontsize=10)
    ax.set_xlabel("Press Enter or close window to confirm.")
    drawer = _RegionDrawer(fig, ax, title)
    plt.tight_layout()
    plt.show()

    if not drawer.committed:
        if optional:
            print(f"  {title}: skipped — using full image.")
            return None
        print(f"No region drawn for '{title}'. Aborting.")
        sys.exit(1)
    region = drawer.committed[-1]
    print(f"  {title}: {region}")
    return region


def select_bboxes_mpl(image: Image.Image, label: str = "support") -> List[List[int]]:
    assert label, "label must be non-empty"
    img_np = np.array(image.convert("RGB"))
    assert img_np.ndim == 3, "image must be RGB"
    fig, ax = plt.subplots(figsize=(12, 8))
    ax.imshow(img_np)
    ax.set_title("Click-drag to draw bounding box(es).\nPress Enter or close when done.", fontsize=10)
    drawer = _BoxesDrawer(fig, ax)
    plt.tight_layout()
    plt.show()

    if not drawer.committed:
        print("No bounding boxes drawn. Aborting.")
        sys.exit(1)
    print(f"  {label} bboxes: {drawer.committed}")
    return drawer.committed


class _FixedCropPicker:
    def __init__(self, fig: Any, ax: Any, size: Any, crop_w: int, crop_h: int, title: str) -> None:
        assert crop_w > 0 and crop_h > 0, "crop size must be positive"
        assert title, "title must be non-empty"
        self.fig, self.ax, self.title = fig, ax, title
        self.ih, self.iw = size
        self.crop_w, self.crop_h = crop_w, crop_h
        self.rect: Optional[mpatches.Rectangle] = None
        self.confirmed: Optional[List[int]] = None
        fig.canvas.mpl_connect("motion_notify_event", self.motion)
        fig.canvas.mpl_connect("button_press_event", self.click)
        fig.canvas.mpl_connect("key_press_event", self.key)

    def clamp(self, cx: int, cy: int) -> List[int]:
        assert self.iw > 0 and self.ih > 0, "image must be non-empty"
        x0 = max(0, min(cx - self.crop_w // 2, self.iw - self.crop_w))
        y0 = max(0, min(cy - self.crop_h // 2, self.ih - self.crop_h))
        assert x0 >= 0 and y0 >= 0
        return [x0, y0]

    def draw(self, x0: int, y0: int, locked: bool) -> None:
        assert x0 >= 0 and y0 >= 0, "rectangle origin must be inside the image"
        assert self.ax is not None
        if self.rect:
            self.rect.remove()
        self.rect = mpatches.Rectangle(
            (x0, y0), self.crop_w, self.crop_h, lw=2, edgecolor="cyan" if locked else "lime", facecolor="none",
            linestyle="-" if locked else "--",
        )
        self.ax.add_patch(self.rect)
        self.fig.canvas.draw_idle()

    def motion(self, event: Any) -> None:
        assert self.ax is not None, "selector needs an axes"
        assert hasattr(event, "inaxes"), "matplotlib mouse event expected"
        assert event is not None, "event is required"
        if event.inaxes is not self.ax or self.confirmed:
            return
        x0, y0 = self.clamp(int(event.xdata), int(event.ydata))
        self.draw(x0, y0, locked=False)

    def click(self, event: Any) -> None:
        assert self.ax is not None, "selector needs an axes"
        assert hasattr(event, "inaxes"), "matplotlib mouse event expected"
        assert event is not None, "event is required"
        if event.inaxes is not self.ax or event.button != 1 or event.xdata is None:
            return
        x0, y0 = self.clamp(int(event.xdata), int(event.ydata))
        self.confirmed = [x0, y0, x0 + self.crop_w, y0 + self.crop_h]
        self.draw(x0, y0, locked=True)
        self.ax.set_title(f"{self.title}\nLocked ({x0},{y0}) — Enter to confirm.", fontsize=9, color="cyan")
        self.fig.canvas.draw_idle()

    def key(self, event: Any) -> None:
        assert event is not None, "event is required"
        assert self.fig is not None
        if event.key in ("enter", "escape"):
            plt.close(self.fig)


def select_center_fixed_crop_mpl(image: Image.Image, crop_w: int, crop_h: int, title: str) -> List[int]:
    assert crop_w > 0 and crop_h > 0, "crop size must be positive"
    assert title, "title must be non-empty"
    img_np = np.array(image.convert("RGB"))
    assert img_np.ndim == 3, "image must be RGB"
    fig, ax = plt.subplots(figsize=(12, 8))
    ax.imshow(img_np)
    ax.set_title(
        f"{title}\n"
        f"Move mouse — {crop_w}×{crop_h} box follows. Click to lock. Enter to confirm.",
        fontsize=9,
    )
    picker = _FixedCropPicker(fig, ax, img_np.shape[:2], crop_w, crop_h, title)
    plt.tight_layout()
    plt.show()

    if picker.confirmed is None:
        print(f"No crop placed for '{title}'. Aborting.")
        sys.exit(1)
    print(f"  Crop: {picker.confirmed}")
    return picker.confirmed
