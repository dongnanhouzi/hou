from __future__ import annotations
import cv2
import numpy as np
from typing import Tuple, Union


class StereoSource:
    def __init__(self, left_source: Union[int, str], right_source: Union[int, str], fps: int = 15):
        self.left_source = left_source
        self.right_source = right_source
        self.fps = fps
        self.cap_left = self._open_capture(left_source)
        self.cap_right = self._open_capture(right_source)

        # Try to match sizes
        w = int(self.cap_left.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
        h = int(self.cap_left.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480
        if isinstance(left_source, int):
            self.cap_left.set(cv2.CAP_PROP_FPS, fps)
        if isinstance(right_source, int):
            self.cap_right.set(cv2.CAP_PROP_FPS, fps)
        self.size = (w, h)

    def _open_capture(self, src: Union[int, str]):
        cap = cv2.VideoCapture(src)
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open video source: {src}")
        return cap

    def read(self) -> Tuple[np.ndarray, np.ndarray]:
        ok_l, frame_l = self.cap_left.read()
        ok_r, frame_r = self.cap_right.read()
        if not ok_l or not ok_r:
            return None, None
        return frame_l, frame_r

    def release(self):
        if self.cap_left is not None:
            self.cap_left.release()
        if self.cap_right is not None:
            self.cap_right.release()