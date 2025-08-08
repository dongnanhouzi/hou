from dataclasses import dataclass
from typing import Optional, Tuple
import numpy as np

try:
    import open3d as o3d  # type: ignore
    _HAS_O3D = True
except Exception:
    o3d = None  # type: ignore
    _HAS_O3D = False


@dataclass
class TSDFConfig:
    voxel_length: float
    sdf_trunc: float
    volume_unit_length: float
    depth_scale: float
    depth_trunc: float
    integrate_color: bool


def _backproject_depth_to_points(depth_m: np.ndarray, K: np.ndarray) -> np.ndarray:
    h, w = depth_m.shape
    i_coords, j_coords = np.meshgrid(np.arange(w), np.arange(h))
    z = depth_m.reshape(-1)
    valid = np.isfinite(z) & (z > 0)
    u = i_coords.reshape(-1)[valid]
    v = j_coords.reshape(-1)[valid]
    z = z[valid]
    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]
    x = (u - cx) / fx * z
    y = (v - cy) / fy * z
    pts = np.stack([x, y, z], axis=1)
    return pts


class TSDFMapper:
    def __init__(self, cfg: TSDFConfig) -> None:
        self.cfg = cfg
        self.use_o3d = _HAS_O3D
        if self.use_o3d:
            self.volume = o3d.pipelines.integration.ScalableTSDFVolume(
                voxel_length=cfg.voxel_length,
                sdf_trunc=cfg.sdf_trunc,
                color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8 if cfg.integrate_color else o3d.pipelines.integration.TSDFVolumeColorType.NoneColor
            )
        else:
            self.last_pointcloud_w: Optional[np.ndarray] = None

    def integrate(self, rgb: np.ndarray, depth_m: np.ndarray, K: np.ndarray, T_wc: np.ndarray) -> None:
        if self.use_o3d:
            rgb_o3d = o3d.geometry.Image(rgb.astype(np.uint8))
            depth_scaled = (np.clip(depth_m, 0, self.cfg.depth_trunc) * self.cfg.depth_scale).astype(np.uint16)
            depth_o3d = o3d.geometry.Image(depth_scaled)
            rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
                color=rgb_o3d,
                depth=depth_o3d,
                depth_scale=self.cfg.depth_scale,
                depth_trunc=self.cfg.depth_trunc,
                convert_rgb_to_intensity=False
            )
            intrinsic = o3d.camera.PinholeCameraIntrinsic(
                width=rgb.shape[1], height=rgb.shape[0],
                fx=K[0, 0], fy=K[1, 1], cx=K[0, 2], cy=K[1, 2]
            )
            extrinsic = np.linalg.inv(T_wc)
            self.volume.integrate(rgbd, intrinsic, extrinsic)
        else:
            # Fallback: compute current frame point cloud in world
            pts_c = _backproject_depth_to_points(np.clip(depth_m, 0, self.cfg.depth_trunc), K)
            if pts_c.size == 0:
                self.last_pointcloud_w = None
                return
            # Transform to world frame: X_w = T_wc * X_c
            N = pts_c.shape[0]
            homog = np.hstack([pts_c, np.ones((N, 1), dtype=pts_c.dtype)])
            pts_w = (T_wc @ homog.T).T[:, :3]
            self.last_pointcloud_w = pts_w

    def extract_mesh(self):
        if self.use_o3d:
            mesh = self.volume.extract_triangle_mesh()
            mesh.compute_vertex_normals()
            return mesh
        else:
            return None

    def extract_pointcloud(self):
        if self.use_o3d:
            return self.volume.extract_point_cloud()
        else:
            return self.last_pointcloud_w