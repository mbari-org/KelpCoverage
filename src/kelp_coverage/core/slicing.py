from typing import List, Tuple

import cv2
import numpy as np
from sahi.slicing import slice_image as _sahi_slice


def slice_image(
    image: np.ndarray,
    slice_size: int,
    overlap: float,
    padding: int = 0,
    padding_color: Tuple[int, int, int] = (0, 0, 0),
) -> dict:
    assert image.ndim == 3 and image.shape[2] == 3, "image must be (H, W, 3)"
    assert 0.0 <= overlap < 1.0, "overlap must be in [0, 1)"
    assert padding >= 0, "padding must be non-negative"
    if slice_size - 2 * padding <= 0:
        raise ValueError("slice_size must be greater than twice the padding.")

    content_size = slice_size - 2 * padding
    sliced = _sahi_slice(
        image=cv2.cvtColor(image, cv2.COLOR_RGB2BGR),
        slice_height=content_size,
        slice_width=content_size,
        overlap_height_ratio=overlap,
        overlap_width_ratio=overlap,
    )

    img_list: List[np.ndarray] = []
    img_starting_pts: List[Tuple[int, int]] = []
    for tile, start in zip(sliced.images, sliced.starting_pixels):
        padded = tile if padding == 0 else cv2.copyMakeBorder(
            tile, padding, padding, padding, padding, cv2.BORDER_CONSTANT, value=padding_color,
        )
        img_list.append(cv2.cvtColor(padded, cv2.COLOR_BGR2RGB))
        img_starting_pts.append((start[0], start[1]))

    assert len(img_list) == len(img_starting_pts) and img_list, "slicing produced no tiles"
    return {
        "img_list": img_list,
        "img_starting_pts": img_starting_pts,
        "original_shape": image.shape,
    }
