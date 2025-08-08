from __future__ import annotations
import cv2
import numpy as np


class StereoMatcherSGBM:
    def __init__(
        self,
        min_disparity: int = 0,
        num_disparities: int = 96,
        block_size: int = 5,
        speckle_window_size: int = 100,
        speckle_range: int = 2,
        disp12_max_diff: int = 1,
        uniqueness_ratio: int = 10,
        pre_filter_cap: int = 31,
        p1: int = 8,
        p2: int = 32,
    ):
        block_size = max(3, block_size | 1)
        self.matcher = cv2.StereoSGBM_create(
            minDisparity=min_disparity,
            numDisparities=(num_disparities // 16) * 16,
            blockSize=block_size,
            P1=8 * 3 * block_size * block_size * p1,
            P2=32 * 3 * block_size * block_size * p2,
            disp12MaxDiff=disp12_max_diff,
            uniquenessRatio=uniqueness_ratio,
            speckleWindowSize=speckle_window_size,
            speckleRange=speckle_range,
            preFilterCap=pre_filter_cap,
            mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
        )

    def compute(self, left_bgr: np.ndarray, right_bgr: np.ndarray) -> np.ndarray:
        left_gray = cv2.cvtColor(left_bgr, cv2.COLOR_BGR2GRAY)
        right_gray = cv2.cvtColor(right_bgr, cv2.COLOR_BGR2GRAY)
        disp = self.matcher.compute(left_gray, right_gray).astype(np.int16)
        disp = disp.astype(np.float32) / 16.0
        disp[disp <= 0.0] = 0.0
        return disp


def disparity_to_depth(disparity: np.ndarray, fx: float, baseline_m: float) -> np.ndarray:
    with np.errstate(divide='ignore'):
        depth = np.where(disparity > 0.0, (fx * baseline_m) / disparity, 0.0)
    return depth.astype(np.float32)