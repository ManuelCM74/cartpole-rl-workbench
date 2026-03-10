from __future__ import annotations

import numpy as np


def moving_average(values: np.ndarray | list[float], window: int) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float32)
    if window <= 1 or arr.size == 0 or arr.size < window:
        return arr

    kernel = np.ones(window, dtype=np.float32) / float(window)
    return np.convolve(arr, kernel, mode="valid")
