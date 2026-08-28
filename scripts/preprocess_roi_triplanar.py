# -*- coding: utf-8 -*-
"""
Triplanar ROI preprocessing (axial / coronal / sagittal planes)
================================================================
Reproduces the exact chain that generated the released ``roi_triplanar``
arrays (958 cases), for users who want to process their own CT data.
Output: ``{id}.npy``, shape (3, 224, 224) float16 in [0, 1] -- the same
layout as the single-slice 2D ROI, so ``RoiTriplanarDataset`` and
``ResNet2D(in_channels=3)`` consume it directly.

Per-case chain:
  1) read image/mask with SimpleITK (4D volumes: first frame; vector images:
     first component);
  2) resample to 1.0 x 1.0 x 1.0 mm isotropic (image: linear; mask:
     nearest-neighbour). Isotropic resampling is mandatory for the triplanar
     branch, otherwise coronal/sagittal planes from 2-5 mm slices are
     severely distorted;
  3) intensity normalization to [0, 1] -- identical to the 2D branch:
     - legacy 8-bit offset grayscale batch (integer values within
       [-1024, -769] and at most 256 unique values): rescale by
       (v + 1024) / 255, no HU windowing;
     - all other scans: clip HU to [-125, 75] then linear map to [0, 1]
       (src.data.ct_preprocessing.apply_window);
     the detection runs on the raw integer volume before resampling;
  4) plane extraction (mask-driven; any label value > 0 counts as tumor):
     - axial:    slice with the largest mask area along z
     - coronal:  largest-area slice along y
     - sagittal: largest-area slice along x
     each plane is cropped to the mask 2D bounding box + 20% margin (clipped
     to bounds) and resized to 224 x 224 (order=1, anti_aliasing=True,
     preserve_range=True);
  5) fixed channel order: axial, coronal, sagittal; stack -> (3, 224, 224)
     float32, range/non-zero assertions, save as float16.

Usage (run from the repository root):
  python scripts/preprocess_roi_triplanar.py --images-dir data/raw/images \
      --masks-dir data/raw/masks --cohort-csv data/splits.csv \
      --out-dir roi_arrays/roi_triplanar --workers 6
"""
import os
import sys
import argparse

import numpy as np
import pandas as pd
import SimpleITK as sitk
from concurrent.futures import ProcessPoolExecutor, as_completed

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)
from src.utils.logger import get_logger  # noqa: E402

logger = get_logger("preprocess_roi_triplanar")

TARGET_SPACING = (1.0, 1.0, 1.0)
SIZE_2D = (224, 224)


# ---------------- 1 mm resampling (identical to preprocess_roi_3d.py) ----------------
def resample_image_1mm(image: sitk.Image) -> sitk.Image:
    """Linear interpolation to 1 mm isotropic spacing."""
    original_spacing = image.GetSpacing()
    original_size = image.GetSize()
    new_size = [
        int(round(original_size[i] * original_spacing[i] / TARGET_SPACING[i]))
        for i in range(3)
    ]
    resampler = sitk.ResampleImageFilter()
    resampler.SetOutputSpacing(TARGET_SPACING)
    resampler.SetSize(new_size)
    resampler.SetOutputDirection(image.GetDirection())
    resampler.SetOutputOrigin(image.GetOrigin())
    resampler.SetTransform(sitk.Transform(3, sitk.sitkIdentity))
    resampler.SetDefaultPixelValue(image.GetPixelIDValue())
    resampler.SetInterpolator(sitk.sitkLinear)
    return resampler.Execute(image)


def resample_mask_to(mask: sitk.Image, reference: sitk.Image) -> sitk.Image:
    """Nearest-neighbour resampling aligned to the resampled image."""
    resampler = sitk.ResampleImageFilter()
    resampler.SetOutputSpacing(reference.GetSpacing())
    resampler.SetSize(reference.GetSize())
    resampler.SetOutputDirection(reference.GetDirection())
    resampler.SetOutputOrigin(reference.GetOrigin())
    resampler.SetTransform(sitk.Transform(3, sitk.sitkIdentity))
    resampler.SetDefaultPixelValue(0)
    resampler.SetInterpolator(sitk.sitkNearestNeighbor)
    return resampler.Execute(mask)


def read_3d(path):
    """Read as a 3D sitk.Image; 4D volumes: first frame; vector images: first
    component."""
    img = sitk.ReadImage(path)
    if img.GetDimension() == 4:
        img = img[:, :, :, 0]
    elif img.GetNumberOfComponentsPerPixel() > 1:
        img = sitk.VectorIndexSelectionCast(img, 0)
    return img


def is_legacy_8bit(vol):
    """Detect the legacy 8-bit offset grayscale batch: integer dtype, values
    within [-1024, -769] and at most 256 unique values."""
    if not np.issubdtype(vol.dtype, np.integer):
        return False
    return int(vol.min()) >= -1024 and int(vol.max()) <= -769 \
        and len(np.unique(vol)) <= 256


def _max_area_slice_along(mask, axis):
    """Index of the slice with the largest mask area along ``axis``.
    mask (z,y,x); axis=0 -> axial (along z), axis=1 -> coronal (along y),
    axis=2 -> sagittal (along x)."""
    reduce_axes = tuple(i for i in range(3) if i != axis)
    areas = (mask > 0).sum(axis=reduce_axes)
    return int(np.argmax(areas))


def extract_plane(vol, mask, axis, idx):
    """Take slice ``idx`` along ``axis`` from vol + mask, crop to the mask 2D
    bbox (20% margin), resize to 224 x 224."""
    from skimage.transform import resize
    from src.data.roi_extraction import _bbox_2d
    img_sl = np.take(vol, idx, axis=axis)
    msk_sl = np.take(mask, idx, axis=axis)
    y0, y1, x0, x1 = _bbox_2d(msk_sl, margin_ratio=0.2, img_shape=img_sl.shape)
    crop = img_sl[y0:y1, x0:x1]
    return resize(crop, SIZE_2D, order=1, anti_aliasing=True,
                  preserve_range=True).astype(np.float32)


def process_one(task):
    """Worker: process one case -> save a (3, 224, 224) float16 npy."""
    pid, img_path, msk_path, out_dir = task
    try:
        from src.data.ct_preprocessing import apply_window

        img = read_3d(img_path)
        msk = read_3d(msk_path)

        # legacy 8-bit detection must run on the raw integer volume
        raw = sitk.GetArrayFromImage(img)
        legacy8 = is_legacy_8bit(raw)

        # 1 mm isotropic resampling (image linear / mask nearest-neighbour)
        img1 = resample_image_1mm(img)
        msk1 = resample_mask_to(msk, img1)
        vol = sitk.GetArrayFromImage(img1).astype(np.float32)   # (z,y,x)
        mk = (sitk.GetArrayFromImage(msk1) > 0).astype(np.uint8)
        if mk.sum() == 0:
            # geometry-mismatch special case: when the raw image and mask
            # voxel grids have identical shapes, force the mask onto the image
            # geometry and resample again
            raw_m = sitk.GetArrayFromImage(msk)
            if raw.shape == raw_m.shape:
                msk_fix = sitk.GetImageFromArray(raw_m.astype(np.uint16))
                msk_fix.CopyInformation(img)
                msk1 = resample_mask_to(msk_fix, img1)
                mk = (sitk.GetArrayFromImage(msk1) > 0).astype(np.uint8)
        del img, msk, img1, msk1, raw
        assert vol.shape == mk.shape, f"shape mismatch vol{vol.shape} vs mask{mk.shape}"
        assert mk.sum() > 0, "mask empty after resampling"
        n_voxels = int(mk.sum())
        resampled_shape = "x".join(map(str, vol.shape))

        # intensity normalization to [0, 1] (same rule as the 2D branch)
        if legacy8:
            vol = (vol + 1024.0) / 255.0
            np.clip(vol, 0.0, 1.0, out=vol)
        else:
            vol = apply_window(vol)

        # plane extraction (mask-driven; channel order: axial, coronal, sagittal)
        z_ax = _max_area_slice_along(mk, 0)
        y_cor = _max_area_slice_along(mk, 1)
        x_sag = _max_area_slice_along(mk, 2)
        planes = [extract_plane(vol, mk, 0, z_ax),
                  extract_plane(vol, mk, 1, y_cor),
                  extract_plane(vol, mk, 2, x_sag)]
        del vol, mk
        out = np.stack(planes, axis=0)                        # (3,224,224) float32

        # sanity checks
        mn, mx = float(out.min()), float(out.max())
        assert 0.0 <= mn and mx <= 1.0, f"range abnormal [{mn},{mx}]"
        assert mx > 0.0, "all-zero ROI"

        np.save(os.path.join(out_dir, f"{pid}.npy"), out.astype(np.float16))
        return {"case_id": pid, "status": "ok",
                "special": "legacy_8bit" if legacy8 else "",
                "resampled_shape": resampled_shape,
                "mask_voxels": n_voxels,
                "z_axial": z_ax, "y_coronal": y_cor, "x_sagittal": x_sag,
                "error": ""}
    except Exception as e:
        return {"case_id": pid, "status": "FAIL", "special": "",
                "resampled_shape": "", "mask_voxels": "",
                "z_axial": "", "y_coronal": "", "x_sagittal": "",
                "error": f"{type(e).__name__}: {e}"}


def main():
    ap = argparse.ArgumentParser(description="Triplanar ROI preprocessing")
    ap.add_argument("--images-dir", default=os.path.join("data", "raw", "images"))
    ap.add_argument("--masks-dir", default=os.path.join("data", "raw", "masks"))
    ap.add_argument("--cohort-csv", default=os.path.join("data", "splits.csv"))
    ap.add_argument("--id-column", default="anon_id")
    ap.add_argument("--out-dir", default=os.path.join("roi_arrays", "roi_triplanar"))
    ap.add_argument("--manifest", default=os.path.join("results", "roi_triplanar_preprocess_manifest.csv"))
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=None)
    ap.add_argument("--workers", type=int, default=6,
                    help="parallel processes (peak ~1-2 GB RAM each)")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    df = pd.read_csv(args.cohort_csv, dtype={args.id_column: str})
    ids = df[args.id_column].astype(str).str.strip().tolist()

    subset = ids[args.start: args.end] if args.end is not None else ids[args.start:]
    todo = [t for t in
            [(pid,
              os.path.join(args.images_dir, f"{pid}.nii.gz"),
              os.path.join(args.masks_dir, f"{pid}_mask.nii.gz"),
              args.out_dir) for pid in subset]
            if not os.path.exists(os.path.join(args.out_dir, f"{t[0]}.npy"))]
    logger.info(f"cohort {len(ids)} cases | chunk {len(subset)} | to process {len(todo)} "
                f"(skipping {len(subset) - len(todo)} existing)")

    results = []
    if todo:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = {ex.submit(process_one, t): t[0] for t in todo}
            done = 0
            for fut in as_completed(futs):
                r = fut.result()
                results.append(r)
                done += 1
                if r["status"] != "ok":
                    logger.error(f"{r['case_id']} failed: {r['error']}")
                if done % 25 == 0 or done == len(todo):
                    logger.info(f"progress {done}/{len(todo)}")

        new = pd.DataFrame(results)
        if os.path.exists(args.manifest):
            old = pd.read_csv(args.manifest, dtype={"case_id": str})
            old = old[~old.case_id.isin(new.case_id)]
            new = pd.concat([old, new], ignore_index=True)
        os.makedirs(os.path.dirname(args.manifest), exist_ok=True)
        new.to_csv(args.manifest, index=False, encoding="utf-8-sig")

        fails = new[new.status != "ok"]
        if len(fails):
            logger.error(f"{len(fails)} failures; see manifest {args.manifest}")

    if os.path.exists(args.manifest):
        manifest = pd.read_csv(args.manifest, dtype={"case_id": str})
        n_ok = int((manifest.status == "ok").sum())
        n_fail = int((manifest.status != "ok").sum())
        logger.info(f"manifest total {len(manifest)} cases | ok {n_ok} | failed {n_fail}")
        if n_fail:
            print(manifest[manifest.status != "ok"]
                  [["case_id", "error"]].to_string(index=False))


if __name__ == "__main__":
    main()
