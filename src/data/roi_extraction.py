# -*- coding: utf-8 -*-
"""
2D ROI extraction helpers (data flow of the Methods section).

Single-slice 2D ROI: axial slice with the largest tumor cross-section ->
2D mask bounding box + margin -> resize to 1 x 224 x 224. All cropping is
driven by the mask so the tumor stays centered; the input volume must already
be window-normalized to [0, 1].
"""
import numpy as np
from skimage.transform import resize
from src.utils.helpers import load_config

_cfg = load_config("preprocessing")["roi"]
SIZE_2D = tuple(_cfg["size_2d"])      # (224, 224)


# ---------------- internal utilities ----------------

def _bbox_2d(mask_slice, margin_ratio=0.2, img_shape=None):
    """Bounding box of the mask on a single slice plus a relative margin.

    Returns (y0, y1, x0, x1); clipped to the image bounds when ``img_shape``
    is given.
    """
    ys, xs = np.where(mask_slice > 0)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    h, w = y1 - y0, x1 - x0
    my, mx = int(h * margin_ratio), int(w * margin_ratio)
    y0, y1 = y0 - my, y1 + my
    x0, x1 = x0 - mx, x1 + mx
    if img_shape is not None:      # clip to bounds
        H, W = img_shape
        y0, y1 = max(0, y0), min(H, y1)
        x0, x1 = max(0, x0), min(W, x1)
    return y0, y1, x0, x1


def _max_area_slice(mask):
    """Index of the axial slice with the largest mask area."""
    areas = (mask > 0).sum(axis=(1, 2))     # mask shape: (z, y, x)
    return int(np.argmax(areas))


# ---------------- public interface ----------------

def extract_2d(vol, mask):
    """Return the 2D ROI as (1, 224, 224) float32 plus provenance info."""
    z = _max_area_slice(mask)
    y0, y1, x0, x1 = _bbox_2d(mask[z], img_shape=vol[z].shape)
    crop = vol[z, y0:y1, x0:x1]
    out = resize(crop, SIZE_2D, order=1, anti_aliasing=True,
                 preserve_range=True).astype(np.float32)
    return out[None, :, :], {"slice": z, "bbox": [y0, y1, x0, x1]}
