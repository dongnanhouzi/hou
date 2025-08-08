from dataclasses import dataclass
from typing import Tuple
import numpy as np
import cv2


@dataclass
class StereoParams:
    min_disparity: int
    num_disparities: int
    block_size: int
    p1: int
    p2: int
    disp12_max_diff: int
    uniqueness_ratio: int
    speckle_window_size: int
    speckle_range: int


class StereoMatcher:
    def __init__(self, params: StereoParams, baseline_m: float, fx: float) -> None:
        self.baseline_m = baseline_m
        self.fx = fx
        self.matcher = cv2.StereoSGBM_create(
            minDisparity=params.min_disparity,
            numDisparities=params.num_disparities,
            blockSize=params.block_size,
            P1=params.p1,
            P2=params.p2,
            disp12MaxDiff=params.disp12_max_diff,
            uniquenessRatio=params.uniqueness_ratio,
            speckleWindowSize=params.speckle_window_size,
            speckleRange=params.speckle_range,
            mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY
        )

    def compute_disparity(self, left_gray: np.ndarray, right_gray: np.ndarray) -> np.ndarray:
        disp = self.matcher.compute(left_gray, right_gray).astype(np.float32) / 16.0
        disp[disp <= 0.0] = np.nan
        return disp

    def disparity_to_depth(self, disparity: np.ndarray) -> np.ndarray:
        depth = self.fx * self.baseline_m / disparity
        return depth

    def compute_depth(self, left_bgr: np.ndarray, right_bgr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        left_gray = cv2.cvtColor(left_bgr, cv2.COLOR_BGR2GRAY)
        right_gray = cv2.cvtColor(right_bgr, cv2.COLOR_BGR2GRAY)
        disp = self.compute_disparity(left_gray, right_gray)
        depth = self.disparity_to_depth(disp)
        return disp, depth