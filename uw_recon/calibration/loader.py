from __future__ import annotations
import os
import numpy as np
import cv2
import yaml
from dataclasses import dataclass
from typing import Tuple


@dataclass
class CameraIntrinsics:
    K: np.ndarray
    D: np.ndarray
    width: int
    height: int

    @property
    def fx(self) -> float:
        return float(self.K[0, 0])

    @property
    def fy(self) -> float:
        return float(self.K[1, 1])

    @property
    def cx(self) -> float:
        return float(self.K[0, 2])

    @property
    def cy(self) -> float:
        return float(self.K[1, 2])


def load_intrinsics_from_yaml(path: str) -> CameraIntrinsics:
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Intrinsics not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if "camera_matrix" in data:
        K = np.array(data["camera_matrix"], dtype=np.float64)
    else:
        fx = data.get("fx", 700.0)
        fy = data.get("fy", 700.0)
        cx = data.get("cx", 320.0)
        cy = data.get("cy", 240.0)
        K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)
    if "dist_coeffs" in data:
        D = np.array(data["dist_coeffs"], dtype=np.float64).reshape(-1, 1)
    else:
        D = np.zeros((5, 1), dtype=np.float64)
    width = int(data.get("width", 640))
    height = int(data.get("height", 480))
    return CameraIntrinsics(K=K, D=D, width=width, height=height)


def load_stereo_extrinsics_from_yaml(path: str) -> Tuple[np.ndarray, np.ndarray]:
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Stereo extrinsics not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    R = np.array(data.get("R", np.eye(3)), dtype=np.float64)
    T = np.array(data.get("T", [0.1, 0, 0]), dtype=np.float64).reshape(3, 1)
    return R, T


def load_extrinsic_4x4_from_yaml(path: str) -> np.ndarray:
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Extrinsic 4x4 not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if "T" in data and np.array(data["T"]).size == 16:
        T44 = np.array(data["T"], dtype=np.float64).reshape(4, 4)
    else:
        T44 = np.eye(4, dtype=np.float64)
    return T44


def compute_rectification_maps(
    intr_left: CameraIntrinsics,
    intr_right: CameraIntrinsics,
    R: np.ndarray,
    T: np.ndarray,
):
    image_size = (intr_left.width, intr_left.height)
    R1, R2, P1, P2, Q, _, _ = cv2.stereoRectify(
        cameraMatrix1=intr_left.K,
        distCoeffs1=intr_left.D,
        cameraMatrix2=intr_right.K,
        distCoeffs2=intr_right.D,
        imageSize=image_size,
        R=R,
        T=T,
        flags=cv2.CALIB_ZERO_DISPARITY,
        alpha=0,
    )

    left_map1, left_map2 = cv2.initUndistortRectifyMap(
        intr_left.K, intr_left.D, R1, P1, image_size, cv2.CV_16SC2
    )
    right_map1, right_map2 = cv2.initUndistortRectifyMap(
        intr_right.K, intr_right.D, R2, P2, image_size, cv2.CV_16SC2
    )

    # Rectified intrinsics
    rectified_intr_left = P1[0:3, 0:3].copy()
    rectified_intr_right = P2[0:3, 0:3].copy()

    baseline_m = abs(float(T[0, 0]))

    return (
        left_map1,
        left_map2,
        right_map1,
        right_map2,
        Q,
        rectified_intr_left,
        rectified_intr_right,
        baseline_m,
    )