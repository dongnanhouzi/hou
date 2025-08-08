from typing import Optional
import numpy as np

try:
    import open3d as o3d  # type: ignore
    _HAS_O3D = True
except Exception:
    o3d = None  # type: ignore
    _HAS_O3D = False


class LiveViewer:
    def __init__(self, enabled: bool = True) -> None:
        self.enabled = enabled and _HAS_O3D
        self.vis = None
        self.mesh = None
        self.added = False

    def start(self):
        if not self.enabled:
            return
        self.vis = o3d.visualization.Visualizer()
        self.vis.create_window(window_name='Underwater 3D Reconstruction', width=1280, height=720)

    def update_mesh(self, mesh):
        if not self.enabled or mesh is None:
            return
        if not self.added:
            self.mesh = mesh
            self.vis.add_geometry(self.mesh)
            self.added = True
        else:
            self.mesh.vertices = mesh.vertices
            self.mesh.triangles = mesh.triangles
            self.mesh.vertex_normals = mesh.vertex_normals
            self.mesh.vertex_colors = mesh.vertex_colors if mesh.has_vertex_colors() else self.mesh.vertex_colors
            self.vis.update_geometry(self.mesh)
        self.vis.poll_events()
        self.vis.update_renderer()

    def stop(self):
        if not self.enabled:
            return
        self.vis.destroy_window()