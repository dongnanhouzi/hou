from __future__ import annotations
import numpy as np
from typing import Tuple


def project_points_to_image(points_cam: np.ndarray, K: np.ndarray, width: int, height: int) -> Tuple[np.ndarray, np.ndarray]:
    # points_cam: Nx3 (X,Y,Z) in camera frame
    X = points_cam[:, 0]
    Y = points_cam[:, 1]
    Z = points_cam[:, 2]
    valid = Z > 0.05
    Z = Z[valid]
    X = X[valid]
    Y = Y[valid]
    u = (K[0, 0] * X / Z) + K[0, 2]
    v = (K[1, 1] * Y / Z) + K[1, 2]
    u = np.round(u).astype(np.int32)
    v = np.round(v).astype(np.int32)
    inside = (u >= 0) & (u < width) & (v >= 0) & (v < height)
    u = u[inside]
    v = v[inside]
    Z = Z[inside]
    pixels = np.stack([v, u], axis=1)  # row, col indexing
    return pixels, Z


def merge_lidar_depth(
    stereo_depth_m: np.ndarray,
    lidar_points_cam: np.ndarray,
    K: np.ndarray,
    strategy: str = "min",
) -> np.ndarray:
    h, w = stereo_depth_m.shape
    out = stereo_depth_m.copy()
    pixels, z = project_points_to_image(lidar_points_cam, K, width=w, height=h)
    rows = pixels[:, 0]
    cols = pixels[:, 1]
    if rows.size == 0:
        return out
    if strategy == "override":
        out[rows, cols] = z
    else:  # min
        cur = out[rows, cols]
        cur[cur <= 0] = np.inf
        out_vals = np.minimum(cur, z)
        out_vals[np.isinf(out_vals)] = z[np.isinf(out_vals)]
        out[rows, cols] = out_vals
    return out