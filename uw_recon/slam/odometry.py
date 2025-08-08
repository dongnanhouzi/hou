from __future__ import annotations
import numpy as np


class RgbdOdometry:
    def __init__(
        self,
        width: int,
        height: int,
        fx: float,
        fy: float,
        cx: float,
        cy: float,
        pyramid_levels: int = 3,
        max_depth_diff: float = 0.07,
    ):
        self.pose = np.eye(4, dtype=np.float64)
        self.prev_rgbd = None
        self.pyramid_levels = pyramid_levels
        self.max_depth_diff = max_depth_diff
        self._o3d = None
        try:
            import open3d as o3d  # type: ignore
            self._o3d = o3d
            self.intrinsic = o3d.camera.PinholeCameraIntrinsic(width, height, fx, fy, cx, cy)
        except Exception:
            self._o3d = None
            self.intrinsic = None

    def step(self, rgbd):
        if self._o3d is None:
            # No odometry; return current pose (identity accumulation)
            return self.pose
        o3d = self._o3d
        if self.prev_rgbd is None:
            self.prev_rgbd = rgbd
            return self.pose
        option = o3d.pipelines.odometry.OdometryOption(
            max_depth_diff=self.max_depth_diff,
            min_depth=0.1,
            max_depth=8.0,
        )
        success, trans, _ = o3d.pipelines.odometry.compute_rgbd_odometry(
            rgbd,
            self.prev_rgbd,
            self.intrinsic,
            np.eye(4),
            o3d.pipelines.odometry.RGBDOdometryJacobianFromHybridTerm(),
            option,
        )
        if success:
            self.pose = self.pose @ np.linalg.inv(trans)
            self.prev_rgbd = rgbd
        else:
            self.prev_rgbd = rgbd
        return self.pose