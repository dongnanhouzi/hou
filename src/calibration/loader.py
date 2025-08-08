from dataclasses import dataclass
from typing import Tuple
import numpy as np
import yaml


@dataclass
class CameraIntrinsics:
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    distortion: np.ndarray

    def K(self) -> np.ndarray:
        return np.array([[self.fx, 0.0, self.cx],
                         [0.0, self.fy, self.cy],
                         [0.0, 0.0, 1.0]], dtype=np.float64)


@dataclass
class Extrinsics:
    R: np.ndarray  # 3x3
    t: np.ndarray  # 3x1

    def T(self) -> np.ndarray:
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = self.R
        T[:3, 3] = self.t.reshape(3)
        return T


@dataclass
class Config:
    cam_left: CameraIntrinsics
    cam_right: CameraIntrinsics
    stereo_extr: Extrinsics
    spad_intr: CameraIntrinsics
    spad_extr: Extrinsics
    underwater: dict
    stereo_matcher: dict
    mapping: dict
    viewer: dict
    io: dict


def _arr_R(vec9):
    return np.array(vec9, dtype=np.float64).reshape(3, 3)


def _arr_t(vec3):
    return np.array(vec3, dtype=np.float64).reshape(3)


def load_config(path: str) -> Config:
    with open(path, 'r') as f:
        cfg = yaml.safe_load(f)

    cam_l = cfg['camera']['left']
    cam_r = cfg['camera']['right']
    left = CameraIntrinsics(
        width=int(cam_l['width']), height=int(cam_l['height']),
        fx=float(cam_l['fx']), fy=float(cam_l['fy']), cx=float(cam_l['cx']), cy=float(cam_l['cy']),
        distortion=np.array(cam_l.get('distortion', [0, 0, 0, 0, 0]), dtype=np.float64)
    )
    right = CameraIntrinsics(
        width=int(cam_r['width']), height=int(cam_r['height']),
        fx=float(cam_r['fx']), fy=float(cam_r['fy']), cx=float(cam_r['cx']), cy=float(cam_r['cy']),
        distortion=np.array(cam_r.get('distortion', [0, 0, 0, 0, 0]), dtype=np.float64)
    )

    stereo = cfg['stereo']
    stereo_extr = Extrinsics(R=_arr_R(stereo['R']), t=_arr_t(stereo['t']))

    spad = cfg['spad']
    spad_intr = CameraIntrinsics(
        width=int(spad['width']), height=int(spad['height']),
        fx=float(spad['fx']), fy=float(spad['fy']), cx=float(spad['cx']), cy=float(spad['cy']),
        distortion=np.zeros(5, dtype=np.float64)
    )
    spad_extr = Extrinsics(R=_arr_R(spad['R']), t=_arr_t(spad['t']))

    return Config(
        cam_left=left,
        cam_right=right,
        stereo_extr=stereo_extr,
        spad_intr=spad_intr,
        spad_extr=spad_extr,
        underwater=cfg['underwater'],
        stereo_matcher=cfg['stereo_matcher'],
        mapping=cfg['mapping'],
        viewer=cfg['viewer'],
        io=cfg['io']
    )