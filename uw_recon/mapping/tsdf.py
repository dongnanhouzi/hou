from __future__ import annotations
import numpy as np
from typing import Optional


class TsdfMapper:
    def __init__(
        self,
        voxel_length: float = 0.01,
        sdf_trunc: float = 0.04,
        color_type: str = "rgb8",
        integrate_color: bool = True,
        extract_mesh_every_n: int = 30,
    ):
        self._o3d = None
        try:
            import open3d as o3d  # type: ignore
            self._o3d = o3d
        except Exception:
            self._o3d = None
        self.available = self._o3d is not None

        self.integrate_color = integrate_color
        self.extract_every = max(1, int(extract_mesh_every_n))
        self.frame_count = 0

        if self.available:
            o3d = self._o3d
            color_type_enum = o3d.pipelines.integration.TSDFVolumeColorType.RGB8
            if color_type.lower() != "rgb8":
                color_type_enum = o3d.pipelines.integration.TSDFVolumeColorType.Gray32
            self.volume = o3d.pipelines.integration.ScalableTSDFVolume(
                voxel_length=voxel_length,
                sdf_trunc=sdf_trunc,
                color_type=color_type_enum,
            )
        else:
            self.volume = None

    def integrate(self, rgbd, intrinsic, pose_44: np.ndarray):
        if not self.available:
            return
        o3d = self._o3d
        self.volume.integrate(
            rgbd,
            intrinsic,
            np.linalg.inv(pose_44),
        )
        self.frame_count += 1

    def maybe_extract_mesh(self):
        if not self.available:
            return None
        if self.frame_count % self.extract_every == 0:
            mesh = self.volume.extract_triangle_mesh()
            mesh.compute_vertex_normals()
            return mesh
        return None