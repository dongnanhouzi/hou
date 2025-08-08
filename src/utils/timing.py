import time
from dataclasses import dataclass


def now_ms() -> int:
    return int(time.time() * 1000)


@dataclass
class Frame:
    timestamp_ms: int
    data: dict