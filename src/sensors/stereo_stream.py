from dataclasses import dataclass
from typing import Optional, Tuple
import cv2
import numpy as np
import time


@dataclass
class StereoFrame:
    timestamp_ms: int
    left: np.ndarray
    right: np.ndarray


class StereoStream:
    def __init__(self, left_source: str = "", right_source: str = "") -> None:
        self.cap_left = None
        self.cap_right = None
        if left_source:
            self.cap_left = cv2.VideoCapture(left_source)
        if right_source:
            self.cap_right = cv2.VideoCapture(right_source)

        self.open_ok = (self.cap_left is None or self.cap_left.isOpened()) and \
                        (self.cap_right is None or self.cap_right.isOpened())

    def read(self) -> Optional[StereoFrame]:
        ts = int(time.time() * 1000)
        left = None
        right = None

        if self.cap_left is not None:
            ok, left = self.cap_left.read()
            if not ok:
                return None
        if self.cap_right is not None:
            ok, right = self.cap_right.read()
            if not ok:
                return None

        if left is None or right is None:
            return None
        return StereoFrame(timestamp_ms=ts, left=left, right=right)

    def release(self) -> None:
        if self.cap_left is not None:
            self.cap_left.release()
        if self.cap_right is not None:
            self.cap_right.release()