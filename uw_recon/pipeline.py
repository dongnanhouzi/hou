from __future__ import annotations
import time
import numpy as np
import cv2
from typing import Dict, Any, Optional

from .sensors.stereo_camera import StereoSource
from .sensors.spad_lidar import SpadLidarSource
from .calibration.loader import (
    load_intrinsics_from_yaml,
    load_stereo_extrinsics_from_yaml,
    load_extrinsic_4x4_from_yaml,
    compute_rectification_maps,
)
from .processing.enhance import enhance_underwater
from .processing.stereo_depth import StereoMatcherSGBM, disparity_to_depth
from .fusion.merge import merge_lidar_depth
from .slam.odometry import RgbdOdometry
from .mapping.tsdf import TsdfMapper
from .rendering.visualize import Visualizer3D


class ReconstructionPipeline:
    def __init__(self, cfg: Dict[str, Any]):
        self.cfg = cfg
        self.prev_ts = None

        # Inputs
        stereo_cfg = cfg.get("inputs", {}).get("stereo", {})
        self.stereo = StereoSource(
            left_source=stereo_cfg.get("left_source", 0),
            right_source=stereo_cfg.get("right_source", 1),
            fps=stereo_cfg.get("fps", 15),
        )
        self.enable_enhance = bool(stereo_cfg.get("enhance", True))

        spad_cfg = cfg.get("inputs", {}).get("spad_lidar", {})
        self.spad_enabled = bool(spad_cfg.get("enabled", False))
        self.spad = None
        if self.spad_enabled:
            self.spad = SpadLidarSource(spad_cfg)

        # Calibration
        calib_cfg = cfg.get("calibration", {})
        self.left_intr = load_intrinsics_from_yaml(calib_cfg.get("left_intrinsics_yaml"))
        self.right_intr = load_intrinsics_from_yaml(calib_cfg.get("right_intrinsics_yaml"))
        R, T = load_stereo_extrinsics_from_yaml(calib_cfg.get("stereo_extrinsics_yaml"))
        self.lidar_to_left = load_extrinsic_4x4_from_yaml(calib_cfg.get("lidar_to_left_yaml"))

        (
            self.left_map1,
            self.left_map2,
            self.right_map1,
            self.right_map2,
            self.Q,
            self.rectified_intr_left,
            self.rectified_intr_right,
            self.baseline_m,
        ) = compute_rectification_maps(self.left_intr, self.right_intr, R, T)

        # Stereo matcher
        s_cfg = cfg.get("stereo_depth", {})
        self.matcher = StereoMatcherSGBM(
            min_disparity=s_cfg.get("min_disparity", 0),
            num_disparities=s_cfg.get("num_disparities", 96),
            block_size=s_cfg.get("block_size", 5),
            speckle_window_size=s_cfg.get("speckle_window_size", 100),
            speckle_range=s_cfg.get("speckle_range", 2),
            disp12_max_diff=s_cfg.get("disp12_max_diff", 1),
            uniqueness_ratio=s_cfg.get("uniqueness_ratio", 10),
            pre_filter_cap=s_cfg.get("pre_filter_cap", 31),
            p1=s_cfg.get("p1", 8),
            p2=s_cfg.get("p2", 32),
        )

        # Odometry and Mapping
        odom_cfg = cfg.get("odometry", {})
        self.odom = RgbdOdometry(
            width=self.left_intr.width,
            height=self.left_intr.height,
            fx=self.rectified_intr_left[0, 0],
            fy=self.rectified_intr_left[1, 1],
            cx=self.rectified_intr_left[0, 2],
            cy=self.rectified_intr_left[1, 2],
            pyramid_levels=odom_cfg.get("pyramid_levels", 3),
            max_depth_diff=odom_cfg.get("max_depth_diff", 0.07),
        )

        map_cfg = cfg.get("mapping", {})
        self.mapper = TsdfMapper(
            voxel_length=map_cfg.get("voxel_length", 0.01),
            sdf_trunc=map_cfg.get("sdf_trunc", 0.04),
            color_type=map_cfg.get("color_type", "rgb8"),
            integrate_color=map_cfg.get("integrate_color", True),
            extract_mesh_every_n=map_cfg.get("extract_mesh_every_n", 30),
        )

        vis_cfg = cfg.get("visualization", {})
        self.show_rgb = bool(vis_cfg.get("show_rgb", True))
        self.show_depth = bool(vis_cfg.get("show_depth", True))
        self.show_3d = bool(vis_cfg.get("show_3d", True))
        self.max_depth_m = float(vis_cfg.get("max_depth_m", 8.0))
        self.viz3d: Optional[Visualizer3D] = None
        if self.show_3d:
            self.viz3d = Visualizer3D(window_name="Reconstruction 3D")

        self.fusion_cfg = cfg.get("fusion", {})

    def run(self):
        try:
            while True:
                ts = time.time()
                left_bgr, right_bgr = self.stereo.read()
                if left_bgr is None or right_bgr is None:
                    print("End of stream or camera read failed.")
                    break

                # Rectify
                left_rect = cv2.remap(left_bgr, self.left_map1, self.left_map2, interpolation=cv2.INTER_LINEAR)
                right_rect = cv2.remap(right_bgr, self.right_map1, self.right_map2, interpolation=cv2.INTER_LINEAR)

                # Enhance
                if self.enable_enhance:
                    left_rect = enhance_underwater(left_rect)
                    right_rect = enhance_underwater(right_rect)

                # Disparity and depth
                disparity = self.matcher.compute(left_rect, right_rect)
                depth_m = disparity_to_depth(
                    disparity,
                    fx=self.rectified_intr_left[0, 0],
                    baseline_m=self.baseline_m,
                )

                # Merge SPAD LiDAR points
                if self.spad_enabled and self.spad is not None:
                    lidar_pts_world_ts = self.spad.get_points(ts)
                    if lidar_pts_world_ts is not None and lidar_pts_world_ts.size > 0:
                        # Transform LiDAR to left camera frame
                        pts_h = np.hstack([lidar_pts_world_ts, np.ones((lidar_pts_world_ts.shape[0], 1))])
                        pts_left = (self.lidar_to_left @ pts_h.T).T[:, :3]
                        depth_m = merge_lidar_depth(
                            stereo_depth_m=depth_m,
                            lidar_points_cam=pts_left,
                            K=self.rectified_intr_left,
                            strategy=self.fusion_cfg.get("lidar_depth_merge", "min"),
                        )

                # Visualization 2D
                if self.show_rgb:
                    cv2.imshow("Left Rectified", left_rect)
                if self.show_depth:
                    depth_vis = (np.clip(depth_m, 0, self.max_depth_m) / self.max_depth_m * 255.0).astype(np.uint8)
                    depth_vis = cv2.applyColorMap(depth_vis, cv2.COLORMAP_PLASMA)
                    cv2.imshow("Depth (m)", depth_vis)

                # Optional: downstream odometry+mapping only if Open3D available
                try:
                    import open3d as o3d  # noqa: F401
                    open3d_available = True
                except Exception:
                    open3d_available = False

                if open3d_available:
                    import open3d as o3d
                    rgb_o3d = o3d.geometry.Image(cv2.cvtColor(left_rect, cv2.COLOR_BGR2RGB))
                    depth_o3d = o3d.geometry.Image(depth_m.astype(np.float32))
                    rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
                        rgb_o3d,
                        depth_o3d,
                        depth_scale=1.0,
                        depth_trunc=self.max_depth_m,
                        convert_rgb_to_intensity=False,
                    )

                    pose_44 = self.odom.step(rgbd)
                    self.mapper.integrate(rgbd, self.odom.intrinsic, pose_44)

                    mesh_update = self.mapper.maybe_extract_mesh()
                    if self.show_3d and self.viz3d is not None and mesh_update is not None:
                        self.viz3d.update(mesh_update)

                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
        finally:
            self.shutdown()

    def shutdown(self):
        self.stereo.release()
        if self.spad is not None:
            self.spad.close()
        cv2.destroyAllWindows()
        if self.viz3d is not None:
            self.viz3d.close()