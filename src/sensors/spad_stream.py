from dataclasses import dataclass
from typing import Optional, Tuple
import numpy as np
import time
import h5py


@dataclass
class SpadFrame:
    timestamp_ms: int
    # One of these will be used depending on model
    range_image: Optional[np.ndarray] = None  # (H, W) meters
    points_spad: Optional[np.ndarray] = None  # (N, 3) in SPAD frame (meters)


class SpadStream:
    def __init__(self, spad_file: str = "", model: str = "range_image") -> None:
        self.model = model
        self.h5 = None
        self.npz = None
        self.idx = 0
        self.dataset_len = 0

        if spad_file.endswith('.h5') or spad_file.endswith('.hdf5'):
            self.h5 = h5py.File(spad_file, 'r')
            if model == 'range_image':
                self.ds = self.h5['range_images']  # (T, H, W)
            else:
                self.ds = self.h5['points']  # (T, N, 3)
            self.dataset_len = self.ds.shape[0]
        elif spad_file.endswith('.npz'):
            self.npz = np.load(spad_file)
            if model == 'range_image':
                self.ds = self.npz['range_images']
            else:
                self.ds = self.npz['points']
            self.dataset_len = self.ds.shape[0]
        else:
            self.ds = None
            self.dataset_len = 0

    def read(self) -> Optional[SpadFrame]:
        ts = int(time.time() * 1000)
        if self.ds is None:
            return None
        if self.idx >= self.dataset_len:
            return None
        item = self.ds[self.idx]
        self.idx += 1
        if self.model == 'range_image':
            return SpadFrame(timestamp_ms=ts, range_image=np.array(item))
        else:
            return SpadFrame(timestamp_ms=ts, points_spad=np.array(item))

    def release(self) -> None:
        if self.h5 is not None:
            self.h5.close()
        if self.npz is not None:
            # npz is a NpzFile; no explicit close needed, but keep for symmetry
            pass