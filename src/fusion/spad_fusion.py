from typing import Tuple
import numpy as np
import cv2


def spad_range_to_points(range_image: np.ndarray, K_spad: np.ndarray) -> np.ndarray:
    H, W = range_image.shape
    xs, ys = np.meshgrid(np.arange(W), np.arange(H))
    zs = range_image.reshape(-1)
    xs = xs.reshape(-1)
    ys = ys.reshape(-1)
    valid = np.isfinite(zs) & (zs > 0)
    xs = xs[valid]
    ys = ys[valid]
    zs = zs[valid]

    fx, fy = K_spad[0, 0], K_spad[1, 1]
    cx, cy = K_spad[0, 2], K_spad[1, 2]
    X = (xs - cx) / fx * zs
    Y = (ys - cy) / fy * zs
    pts = np.stack([X, Y, zs], axis=1)
    return pts


def transform_points(pts: np.ndarray, T: np.ndarray) -> np.ndarray:
    N = pts.shape[0]
    homog = np.hstack([pts, np.ones((N, 1), dtype=pts.dtype)])
    trans = (T @ homog.T).T
    return trans[:, :3]


def project_points_to_image(pts_cam: np.ndarray, K_cam: np.ndarray, width: int, height: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    x = pts_cam[:, 0]
    y = pts_cam[:, 1]
    z = pts_cam[:, 2]
    valid = z > 0.05
    u = (K_cam[0, 0] * x / z) + K_cam[0, 2]
    v = (K_cam[1, 1] * y / z) + K_cam[1, 2]
    u = u.astype(np.int32)
    v = v.astype(np.int32)
    in_img = (u >= 0) & (u < width) & (v >= 0) & (v < height)
    idx = np.where(valid & in_img)[0]
    return u[idx], v[idx], z[idx]


def spad_to_camera_depth(range_image: np.ndarray, K_spad: np.ndarray, T_spad_to_cam: np.ndarray, K_cam: np.ndarray, width: int, height: int) -> np.ndarray:
    pts_spad = spad_range_to_points(range_image, K_spad)
    pts_cam = transform_points(pts_spad, T_spad_to_cam)
    u, v, z = project_points_to_image(pts_cam, K_cam, width, height)
    depth_cam = np.full((height, width), np.nan, dtype=np.float32)
    # Z-buffer style: keep nearest
    for ui, vi, zi in zip(u, v, z):
        if np.isnan(depth_cam[vi, ui]) or zi < depth_cam[vi, ui]:
            depth_cam[vi, ui] = zi
    return depth_cam


def fuse_depth_maps(depth_stereo: np.ndarray, depth_spad: np.ndarray, sigma_stereo: float = 0.05, sigma_spad: float = 0.02) -> np.ndarray:
    # Simple per-pixel weighted average using inverse-variance weighting
    ds = depth_stereo
    dl = depth_spad
    out = np.full_like(ds, np.nan)

    valid_s = np.isfinite(ds) & (ds > 0)
    valid_l = np.isfinite(dl) & (dl > 0)

    both = valid_s & valid_l
    only_s = valid_s & ~valid_l
    only_l = valid_l & ~valid_s

    var_s = sigma_stereo ** 2
    var_l = sigma_spad ** 2

    out[both] = (ds[both] / var_s + dl[both] / var_l) / (1.0 / var_s + 1.0 / var_l)
    out[only_s] = ds[only_s]
    out[only_l] = dl[only_l]

    return out