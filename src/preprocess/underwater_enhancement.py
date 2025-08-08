from typing import Optional, Tuple
import numpy as np
import cv2


def simplest_white_balance(img: np.ndarray, p: float = 1.0) -> np.ndarray:
    out = np.zeros_like(img)
    for c in range(3):
        channel = img[:, :, c]
        low_val = np.percentile(channel, p)
        high_val = np.percentile(channel, 100 - p)
        channel = np.clip((channel - low_val) * 255.0 / max(high_val - low_val, 1e-6), 0, 255)
        out[:, :, c] = channel
    return out.astype(np.uint8)


def apply_clahe(img_bgr: np.ndarray, clip: float = 2.0, tile_grid: int = 8) -> np.ndarray:
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=(tile_grid, tile_grid))
    cl = clahe.apply(l)
    limg = cv2.merge((cl, a, b))
    return cv2.cvtColor(limg, cv2.COLOR_LAB2BGR)


def depth_aware_color_compensation(img_bgr: np.ndarray, depth_m: np.ndarray, beta_rgb: Tuple[float, float, float]) -> np.ndarray:
    # I_c' = I_c * exp(beta_c * depth)
    img = img_bgr.astype(np.float32) / 255.0
    d = np.nan_to_num(depth_m, nan=0.0, posinf=0.0, neginf=0.0)
    out = np.empty_like(img)
    for c, beta in enumerate(beta_rgb[::-1]):  # OpenCV BGR -> RGB order reversed
        out[:, :, 2 - c] = np.clip(img[:, :, 2 - c] * np.exp(beta * d), 0.0, 1.0)
    return (out * 255.0).astype(np.uint8)


def enhance_pre_stereo(img_left: np.ndarray, img_right: np.ndarray, enable: bool, clahe_clip: float, clahe_tile_grid: int) -> Tuple[np.ndarray, np.ndarray]:
    if not enable:
        return img_left, img_right
    l = simplest_white_balance(img_left, p=1.0)
    r = simplest_white_balance(img_right, p=1.0)
    l = apply_clahe(l, clip=clahe_clip, tile_grid=clahe_tile_grid)
    r = apply_clahe(r, clip=clahe_clip, tile_grid=clahe_tile_grid)
    return l, r