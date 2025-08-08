from __future__ import annotations


class Visualizer3D:
    def __init__(self, window_name: str = "3D Viewer"):
        self._o3d = None
        try:
            import open3d as o3d  # type: ignore
            self._o3d = o3d
        except Exception:
            self._o3d = None
        self.available = self._o3d is not None
        if self.available:
            self.vis = self._o3d.visualization.Visualizer()
            self.vis.create_window(window_name)
            self.geom_added = False
        else:
            self.vis = None
            self.geom_added = False

    def update(self, mesh):
        if not self.available:
            return
        if not self.geom_added:
            self.vis.add_geometry(mesh)
            self.geom_added = True
        else:
            self.vis.update_geometry(mesh)
        self.vis.poll_events()
        self.vis.update_renderer()

    def close(self):
        if not self.available:
            return
        try:
            self.vis.destroy_window()
        except Exception:
            pass