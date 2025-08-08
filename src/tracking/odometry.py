from typing import Optional, Tuple
import numpy as np
import cv2


class VisualOdometry:
    def __init__(self, K: np.ndarray) -> None:
        self.K = K
        self.prev_gray = None
        self.prev_kp = None
        self.prev_desc = None
        self.orb = cv2.ORB_create(2000)
        self.bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        self.T_wc = np.eye(4, dtype=np.float64)

    def process(self, img_bgr: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        kp, desc = self.orb.detectAndCompute(gray, None)
        if self.prev_desc is None or len(kp) < 10:
            self.prev_gray = gray
            self.prev_kp = kp
            self.prev_desc = desc
            return self.T_wc

        matches = self.bf.match(self.prev_desc, desc)
        matches = sorted(matches, key=lambda m: m.distance)[:500]
        if len(matches) < 8:
            self.prev_gray = gray
            self.prev_kp = kp
            self.prev_desc = desc
            return self.T_wc

        pts1 = np.float32([self.prev_kp[m.queryIdx].pt for m in matches])
        pts2 = np.float32([kp[m.trainIdx].pt for m in matches])

        E, mask = cv2.findEssentialMat(pts2, pts1, self.K, method=cv2.RANSAC, prob=0.999, threshold=1.0)
        if E is None:
            self.prev_gray = gray
            self.prev_kp = kp
            self.prev_desc = desc
            return self.T_wc

        _, R, t, _ = cv2.recoverPose(E, pts2, pts1, self.K)
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = R
        T[:3, 3] = t.reshape(3)

        self.T_wc = self.T_wc @ np.linalg.inv(T)  # compose world->cam with relative cam->prev

        self.prev_gray = gray
        self.prev_kp = kp
        self.prev_desc = desc
        return self.T_wc