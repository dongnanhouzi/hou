from __future__ import annotations
import os
import socket
import numpy as np
from typing import Dict, Any, Optional


class SpadLidarSource:
    def __init__(self, cfg: Dict[str, Any]):
        self.cfg = cfg
        self.mode = cfg.get("mode", "file")
        self.enabled = bool(cfg.get("enabled", False))
        self.sock: Optional[socket.socket] = None
        self.points_ts: Optional[np.ndarray] = None
        self.points_list: Optional[list[np.ndarray]] = None
        self.idx = 0

        if not self.enabled:
            return

        if self.mode == "file":
            path = cfg.get("file", {}).get("path")
            if path is None or not os.path.isfile(path):
                print(f"[SpadLidar] File path not found: {path}. Disabling SPAD.")
                self.enabled = False
                return
            data = np.load(path, allow_pickle=True)
            self.points_ts = data.get("timestamps", None)
            self.points_list = data.get("points_list", None)
            if self.points_ts is None or self.points_list is None:
                print("[SpadLidar] Invalid NPZ format. Expected 'timestamps' and 'points_list'. Disabling.")
                self.enabled = False
                return
        elif self.mode == "udp":
            host = cfg.get("udp", {}).get("host", "0.0.0.0")
            port = int(cfg.get("udp", {}).get("port", 2368))
            self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            self.sock.bind((host, port))
            self.sock.setblocking(False)
            print(f"[SpadLidar] Listening UDP on {host}:{port}")
        else:
            print(f"[SpadLidar] Unknown mode: {self.mode}. Disabling.")
            self.enabled = False

    def get_points(self, timestamp_s: float) -> Optional[np.ndarray]:
        if not self.enabled:
            return None
        if self.mode == "file":
            if self.idx >= len(self.points_list):
                return None
            pts = self.points_list[self.idx]
            self.idx += 1
            # Ensure Nx3 float array
            pts = np.asarray(pts, dtype=np.float32)
            if pts.ndim != 2 or pts.shape[1] != 3:
                return None
            return pts
        elif self.mode == "udp":
            # Minimal placeholder: accumulate one packet of ascii xyz triples per frame
            try:
                data, _ = self.sock.recvfrom(65535)
                # Expect ASCII lines: x y z\n
                try:
                    text = data.decode("utf-8", errors="ignore")
                    rows = [r.strip() for r in text.strip().splitlines() if r.strip()]
                    pts = []
                    for r in rows:
                        parts = r.split()
                        if len(parts) >= 3:
                            x, y, z = float(parts[0]), float(parts[1]), float(parts[2])
                            pts.append([x, y, z])
                    if len(pts) == 0:
                        return None
                    return np.asarray(pts, dtype=np.float32)
                except Exception:
                    return None
            except BlockingIOError:
                return None
        return None

    def close(self):
        if self.sock is not None:
            try:
                self.sock.close()
            except Exception:
                pass