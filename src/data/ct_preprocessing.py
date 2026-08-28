# -*- coding: utf-8 -*-
"""
CT intensity preprocessing (Methods section of the accompanying manuscript).
Pipeline: raw HU -> window clipping -> linear normalization to [0, 1].
Parameters live in configs/preprocessing.yaml; this module has no hard-coded
tunables of its own.
"""
import numpy as np
from src.utils.helpers import load_config

_cfg = load_config("preprocessing")["ct_window"]


def apply_window(volume_hu: np.ndarray) -> np.ndarray:
    """
    HU clipping + normalization (in-place to save memory).

    Input:  array of raw HU values of any shape (as read by SimpleITK).
    Output: float32 array with value range [0, 1].
    """
    hu_min, hu_max = _cfg["hu_min"], _cfg["hu_max"]
    v = volume_hu.astype(np.float32)      # one copy; the int16 source is freed
    np.clip(v, hu_min, hu_max, out=v)     # in-place clipping, no extra array
    v -= hu_min
    v /= (hu_max - hu_min)
    return v
