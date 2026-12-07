import cv2
import numpy as np
import torch

from kelp_coverage import config


def load_image(
    path: str,
    downsample_factor: float = config.DOWNSAMPLE_FACTOR,
    clahe: bool = config.CLAHE_ENABLED,
) -> np.ndarray:
    assert isinstance(path, str) and path, "path must be a non-empty string"
    assert downsample_factor > 0, "downsample_factor must be positive"
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    if downsample_factor > 1.0:
        h, w = img.shape[:2]
        img = cv2.resize(
            img,
            (int(w / downsample_factor), int(h / downsample_factor)),
            interpolation=cv2.INTER_AREA,
        )

    if clahe:
        img = _apply_clahe(img)

    assert img.ndim == 3 and img.shape[2] == 3, "image must be (H, W, 3)"
    return img


def _apply_clahe(img: np.ndarray) -> np.ndarray:
    assert img.dtype == np.uint8, "CLAHE requires uint8 input"
    assert img.ndim == 3, "CLAHE requires an (H, W, 3) image"
    img_lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    clahe_obj = cv2.createCLAHE(
        clipLimit=config.CLAHE_CLIP_LIMIT,
        tileGridSize=config.CLAHE_TILE_GRID_SIZE,
    )
    img_lab[:, :, 0] = clahe_obj.apply(img_lab[:, :, 0])
    return cv2.cvtColor(img_lab, cv2.COLOR_LAB2RGB)


def _cie_f(t: torch.Tensor) -> torch.Tensor:
    assert torch.is_floating_point(t), "CIE transfer expects a float tensor"
    out = torch.where(
        t > config.CIE_T,
        t ** (1.0 / 3.0),
        config.CIE_F_SLOPE * t + config.CIE_F_SHIFT,
    )
    assert out.shape == t.shape
    return out


def _rgb_to_lab(rgb_u8: torch.Tensor) -> torch.Tensor:
    assert rgb_u8.dtype == torch.uint8, "expected uint8 RGB"
    assert rgb_u8.ndim == 3 and rgb_u8.shape[2] == 3, "expected (H, W, 3)"
    rgb = rgb_u8.to(torch.float32) / 255.0
    linear = torch.where(
        rgb <= config.SRGB_GAMMA_THRESHOLD,
        rgb / config.SRGB_LINEAR_SCALE,
        ((rgb + config.SRGB_GAMMA_OFFSET) / config.SRGB_GAMMA_DIVISOR) ** config.SRGB_GAMMA_EXPONENT,
    )
    r, g, b = linear[..., 0], linear[..., 1], linear[..., 2]
    m = config.RGB_TO_XYZ
    x = (m[0][0] * r + m[0][1] * g + m[0][2] * b) / config.D65_X
    y =  m[1][0] * r + m[1][1] * g + m[1][2] * b
    z = (m[2][0] * r + m[2][1] * g + m[2][2] * b) / config.D65_Z

    fx, fy, fz = _cie_f(x), _cie_f(y), _cie_f(z)
    lightness = torch.where(y > config.CIE_T, 116.0 * fy - 16.0, config.CIE_KAPPA * y)
    return torch.stack([lightness, 500.0 * (fx - fy), 200.0 * (fy - fz)], dim=-1)


def rgb_to_lab_gpu(image: np.ndarray, device: str) -> torch.Tensor:
    assert image.dtype == np.uint8, "image must be uint8"
    assert image.ndim == 3 and image.shape[2] == 3, "image must be (H, W, 3)"
    # Converted in row blocks: the per-pixel math is unchanged, but the
    # temporaries stay small instead of ~6x the size of the output.
    lab = torch.empty(image.shape, dtype=torch.float32, device=device)
    for top in range(0, image.shape[0], config.LAB_BLOCK_ROWS):
        rows = slice(top, top + config.LAB_BLOCK_ROWS)
        lab[rows] = _rgb_to_lab(torch.from_numpy(image[rows]).to(device))
    return lab


def convert_opencv_lab(lightness: int, a: int, b: int, device: str) -> torch.Tensor:
    assert 0 <= lightness <= 255, "OpenCV L must be in [0, 255]"
    assert 0 <= a <= 255 and 0 <= b <= 255, "OpenCV a/b must be in [0, 255]"
    true_l = lightness * config.OPENCV_L_SCALE
    true_a = float(a - config.OPENCV_AB_SHIFT)
    true_b = float(b - config.OPENCV_AB_SHIFT)
    return torch.tensor([true_l, true_a, true_b], device=device, dtype=torch.float32)
