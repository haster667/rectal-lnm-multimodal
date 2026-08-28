# -*- coding: utf-8 -*-
"""
ROI datasets for the three image branches of the rectal cancer lymph-node
metastasis models.

Datasets provided:
- ``Roi3DZSDataset``     : 3D whole-volume z-scored ROI, (1, 96, 96, 96) float32.
- ``Roi3DZSNpyDataset``  : same ROI stored as ``{id}.npy`` (release layout);
                           the augmentation recipe is inherited unchanged.
- ``RoiTriplanarDataset``: triplanar ROI, (3, 224, 224) float16 in [0, 1];
                           channels = axial / coronal / sagittal planes.
- ``Roi2DDataset``       : single-slice 2D ROI, (1, 224, 224) float16 in [0, 1];
                           the channel is repeated 3x to match the ImageNet
                           layout of the 2D ResNet backbone.

Common conventions:
- ``np.load(mmap_mode="r").copy()``: lazy on-disk reads; ``copy()`` detaches
  the read-only memory map so augmentation / tensor conversion never warns.
- Augmentation (augment=True, training only) uses numpy + scipy.ndimage only.
- Geometric mirroring is implemented with negative-stride slicing
  (``_reverse_axis``), which is value-identical to NumPy's axis-reversal
  utility; downstream ``ascontiguousarray`` calls normalize the layout.
"""
import os
import numpy as np
import torch
from torch.utils.data import Dataset
from scipy.ndimage import (shift as _ndi_shift,
                           gaussian_filter as _ndi_gaussian,
                           map_coordinates as _ndi_map_coords,
                           rotate as _ndi_rotate, zoom as _ndi_zoom)


def _reverse_axis(x, axis):
    """Reverse array ``x`` along ``axis`` via negative-stride slicing.

    Returns the same values as NumPy's axis-reversal view (element order along
    ``axis`` is inverted); the result is a view, so callers that feed torch
    must pass it through ``np.ascontiguousarray`` first.
    """
    idx = [slice(None)] * x.ndim
    idx[axis] = slice(None, None, -1)
    return x[tuple(idx)]


# ---------------------------------------------------------------------------
# 3D whole-volume z-scored ROI
# ---------------------------------------------------------------------------
class Roi3DZSDataset(Dataset):
    """3D ROI binary dataset (whole-volume z-scored volumes).

    Input on disk: ``{id}.npy`` with shape (1, 96, 96, 96) float32 (a small
    number of historical arrays are stored as (96, 96, 96) without the channel
    axis; both layouts are accepted). Preprocessing chain that produced the
    arrays: 1 mm isotropic resampling -> whole-volume z-score ->
    tumor bounding box + 5-voxel margin, center crop/zero-pad to 96^3.

    Returns (x, y):
      x: torch.float32 tensor (1, 96, 96, 96); clipped to [-10, 10] after
         augmentation.
      y: torch.float32 scalar (0/1).

    Augmentation (augment=True, training only), applied in this exact order:
      1) random rotation (always): angle U(-15, +15) degrees in a randomly
         chosen two-axis plane, ndimage.rotate(reshape=False, order=1);
      2) random translation (always): U(-10%, +10%) of the axis length per
         axis, ndimage.shift(order=1);
      3) random scaling (always): U(0.9, 1.1), ndimage.zoom(order=1) followed
         by center crop/zero-pad back to 96^3;
      4) mirroring p=0.5 along the W axis / p=0.5 along the D axis;
      5) elastic deformation p=0.3: smoothed random displacement field
         (alpha=10, sigma=3) + map_coordinates(order=1);
      6) gamma correction p=0.3: min-max normalize -> **U(0.8, 1.2) -> un-normalize;
      7) brightness p=0.3: + U(-0.1, +0.1);
      8) contrast p=0.3: (x - mean) * U(0.9, 1.1) + mean;
      finally: clip to [-10, 10] + nan_to_num(nan=0, posinf=1, neginf=-1).

    Boundary fill mode for geometric transforms is 'constant' with cval=0
    (the whole-volume mean of z-scored data, a natural fill value).
    Only numpy + scipy.ndimage are required.
    """

    def __init__(self, pids, labels, data_dir, augment=False):
        assert len(pids) == len(labels), "pids and labels length mismatch"
        self.pids = [str(p) for p in pids]
        self.labels = np.asarray(labels, dtype=np.float32)
        self.data_dir = data_dir
        self.augment = augment

    def __len__(self):
        return len(self.pids)

    @staticmethod
    def _resize_to_shape(image, target_shape):
        """Resize to ``target_shape`` by zooming, then center crop/zero-pad."""
        factors = [target / current for target, current in zip(target_shape, image.shape)]
        resized = _ndi_zoom(image, factors, order=1)
        result = np.zeros(target_shape, dtype=image.dtype)
        slices = tuple(slice(0, min(resized.shape[i], target_shape[i]))
                       for i in range(len(target_shape)))
        result[slices] = resized[slices]
        return result

    @staticmethod
    def _elastic_deform_3d(image, alpha=10.0, sigma=3.0):
        """3D elastic deformation of the image (order=1 interpolation)."""
        shape = image.shape
        dx = _ndi_gaussian(np.random.rand(*shape) * 2 - 1, sigma) * alpha
        dy = _ndi_gaussian(np.random.rand(*shape) * 2 - 1, sigma) * alpha
        dz = _ndi_gaussian(np.random.rand(*shape) * 2 - 1, sigma) * alpha
        x, y, z = np.meshgrid(np.arange(shape[0]), np.arange(shape[1]),
                              np.arange(shape[2]), indexing='ij')
        indices = (np.reshape(x + dx, (-1, 1)),
                   np.reshape(y + dy, (-1, 1)),
                   np.reshape(z + dz, (-1, 1)))
        distorted = _ndi_map_coords(image, indices, order=1, mode='constant')
        return distorted.reshape(shape)

    @staticmethod
    def _gamma_correction(image, gamma):
        """Gamma correction: min-max normalize -> power -> un-normalize."""
        image = np.nan_to_num(image, nan=0.0, posinf=1.0, neginf=-1.0)
        min_val = np.min(image)
        max_val = np.max(image)
        if max_val > min_val:
            normalized = (image - min_val) / (max_val - min_val)
            corrected = np.power(normalized, gamma)
            return corrected * (max_val - min_val) + min_val
        return image

    def _augment(self, vol):
        """Main 3D augmentation flow, (96, 96, 96) -> (96, 96, 96)."""
        aug = vol.copy()

        # 1) random rotation (always): +/-15 deg, random two-axis plane
        angle = np.random.uniform(-15.0, 15.0)
        axes = np.random.choice([0, 1, 2], size=2, replace=False)
        aug = _ndi_rotate(aug, angle, axes=axes, reshape=False, order=1)

        # 2) random translation (always): +/-10% of axis length per axis
        shift = [np.random.uniform(-0.1, 0.1) * vol.shape[0],
                 np.random.uniform(-0.1, 0.1) * vol.shape[1],
                 np.random.uniform(-0.1, 0.1) * vol.shape[2]]
        aug = _ndi_shift(aug, shift, order=1)

        # 3) random scaling (always): U(0.9, 1.1), then crop/zero-pad back to 96^3
        zoom_factor = np.random.uniform(0.9, 1.1)
        aug = _ndi_zoom(aug, zoom_factor, order=1)
        aug = self._resize_to_shape(aug, vol.shape)

        # 4) mirroring p=0.5 along the W axis / p=0.5 along the D axis
        if np.random.random() > 0.5:
            aug = _reverse_axis(aug, axis=2)
        if np.random.random() > 0.5:
            aug = _reverse_axis(aug, axis=0)

        # 5) elastic deformation p=0.3 (alpha=10, sigma=3)
        if np.random.random() > 0.7:
            aug = self._elastic_deform_3d(aug, alpha=10.0, sigma=3.0)

        # 6) gamma correction p=0.3, gamma ~ U(0.8, 1.2)
        if np.random.random() > 0.7:
            aug = self._gamma_correction(aug, np.random.uniform(0.8, 1.2))

        # 7) brightness p=0.3: + U(-0.1, +0.1)
        if np.random.random() > 0.7:
            aug = aug + np.random.uniform(-0.1, 0.1)

        # 8) contrast p=0.3: (x - mean) * U(0.9, 1.1) + mean
        if np.random.random() > 0.7:
            contrast = np.random.uniform(0.9, 1.1)
            mean = np.mean(aug)
            aug = (aug - mean) * contrast + mean

        # final: clip [-10, 10] + nan_to_num fallback + float32 + contiguous
        aug = np.clip(aug, -10.0, 10.0)
        aug = np.nan_to_num(aug, nan=0.0, posinf=1.0, neginf=-1.0)
        return np.ascontiguousarray(aug.astype(np.float32, copy=False))

    def __getitem__(self, idx):
        pid = self.pids[idx]
        path = os.path.join(self.data_dir, f"{pid}.npy")
        arr = np.load(path, mmap_mode="r").copy().astype(np.float32)
        vol = arr[0] if arr.ndim == 4 else arr   # accept (D,H,W) or (1,D,H,W)
        if self.augment:
            vol = self._augment(vol)
        # mirroring may produce negative-stride views; make contiguous and add
        # the channel axis
        x = torch.from_numpy(np.ascontiguousarray(vol[np.newaxis, ...]))  # (1,96,96,96)
        y = torch.tensor(self.labels[idx], dtype=torch.float32)   # scalar
        return x, y


class Roi3DZSNpyDataset(Roi3DZSDataset):
    """Alias kept for naming symmetry with the release ROI layout.

    The release 3D ROI arrays are stored as one ``{id}.npy`` per case with the
    channel axis included, which is exactly what ``Roi3DZSDataset`` reads, so
    no behaviour is overridden here.
    """


# ---------------------------------------------------------------------------
# Triplanar and single-slice 2D ROI
# ---------------------------------------------------------------------------
class RoiTriplanarDataset(Dataset):
    """Triplanar ROI binary dataset.

    Input on disk: ``{id}.npy`` with shape (3, 224, 224), float16, range
    [0, 1]. The 3 channels are the axial / coronal / sagittal planes through
    the tumor (largest tumor cross-section per axis), which match the
    ImageNet RGB layout and can feed a torchvision 2D backbone directly.

    Returns (x, y):
      x: torch.float32 tensor (3, 224, 224)
      y: torch.float32 scalar (0/1)

    Augmentation (augment=True, training only), numpy + scipy.ndimage only:
      1) mirroring p=0.5 along the W axis / p=0.5 along the H axis;
      2) in-plane rotation p=0.5: angle U(-10, +10) degrees shared by all 3
         channels (a single rotate call over axes=(1, 2)), order=1 bilinear,
         reshape=False, mode='nearest';
      3) gamma correction p=0.3: x ** U(0.8, 1.2);
      4) Gaussian noise p=0.3: sigma ~ U(0, 0.03), x += N(0, sigma);
      finally clip to [0, 1]. Order: geometry first, then intensity.
    """

    def __init__(self, pids, labels, data_dir, augment=False):
        assert len(pids) == len(labels), "pids and labels length mismatch"
        self.pids = [str(p) for p in pids]
        self.labels = np.asarray(labels, dtype=np.float32)
        self.data_dir = data_dir
        self.augment = augment

    def __len__(self):
        return len(self.pids)

    def _augment(self, x):
        """2D augmentation, x: (3, 224, 224) float32 numpy -> same shape."""
        # 1) mirroring p=0.5 along the W axis (left-right) / H axis (up-down)
        if np.random.rand() < 0.5:
            x = _reverse_axis(x, axis=2)
        if np.random.rand() < 0.5:
            x = _reverse_axis(x, axis=1)
        # 2) in-plane rotation p=0.5: +/-10 deg, one shared angle for all
        #    channels so inter-channel geometry stays consistent
        if np.random.rand() < 0.5:
            angle = np.random.uniform(-10.0, 10.0)
            x = _ndi_rotate(x, angle, axes=(1, 2), reshape=False,
                            order=1, mode="nearest")
            x = x.astype(np.float32, copy=False)
        # 3) gamma correction p=0.3: float32 scalar exponent, in-place power
        if np.random.rand() < 0.3:
            x = np.ascontiguousarray(x)
            x = np.power(x, np.float32(np.random.uniform(0.8, 1.2)), out=x)
        # 4) Gaussian noise p=0.3: sigma ~ U(0, 0.03), in-place accumulation
        if np.random.rand() < 0.3:
            sigma = np.float32(np.random.uniform(0.0, 0.03))
            noise = np.random.default_rng().standard_normal(
                x.shape, dtype=np.float32)
            noise *= sigma
            x = np.ascontiguousarray(x)
            x += noise
        # final: clip + float32 + contiguous (mirroring gives negative strides)
        x = np.clip(x, 0.0, 1.0).astype(np.float32, copy=False)
        return np.ascontiguousarray(x)

    def __getitem__(self, idx):
        pid = self.pids[idx]
        path = os.path.join(self.data_dir, f"{pid}.npy")
        # lazy mmap read then copy to memory (~0.3 MB per file)
        x = np.load(path, mmap_mode="r").copy().astype(np.float32)
        if self.augment:
            x = self._augment(x)
        x = torch.from_numpy(x)                             # (3,224,224) float32
        y = torch.tensor(self.labels[idx], dtype=torch.float32)  # scalar
        return x, y


class Roi2DDataset(RoiTriplanarDataset):
    """Single-slice 2D ROI binary dataset (channel repeated x3 for ImageNet).

    Input on disk: ``{id}.npy`` with shape (1, 224, 224), float16, range
    [0, 1]; the single channel is the axial slice with the largest tumor
    cross-section.

    Returns (x, y):
      x: torch.float32 tensor (3, 224, 224) -- the channel is repeated 3
         times along the channel axis to match the ImageNet RGB layout, so
         the pretrained conv1 of the 2D backbone transfers in full.
      y: torch.float32 scalar (0/1)

    Notes:
    - The augmentation recipe is inherited unchanged from
      ``RoiTriplanarDataset``; only ``__getitem__`` adds the channel-repeat
      step. The repeat happens BEFORE augmentation so that the in-plane
      rotation acts on the whole (3, H, W) array in a single call and all
      three channels share the same random angle.
    """
    def __getitem__(self, idx):
        pid = self.pids[idx]
        path = os.path.join(self.data_dir, f"{pid}.npy")
        x = np.load(path, mmap_mode="r").copy().astype(np.float32)  # (1,224,224)
        # channel repeat: (1,H,W) -> (3,H,W), identical channel contents;
        # must happen before augmentation (see class docstring)
        x = x.repeat(3, axis=0)                                     # (3,224,224)
        if self.augment:
            x = self._augment(x)
        x = torch.from_numpy(x)                             # (3,224,224) float32
        y = torch.tensor(self.labels[idx], dtype=torch.float32)  # scalar
        return x, y
