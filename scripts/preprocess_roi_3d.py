# -*- coding: utf-8 -*-
"""
3D ROI preprocessing (z-score recipe, background-preserving)
=============================================================
Reproduces the exact 3D preprocessing chain that generated the released
``roi_3d`` arrays, for users who want to process their own CT data:

  1) read image/mask nii.gz with SimpleITK (HU);
  2) resample to 1.0 x 1.0 x 1.0 mm (linear interpolation for the image,
     nearest-neighbour for the mask; default pixel value: the image pixel
     ID value for the image, 0 for the mask);
  3) NO HU window clipping (empirically validated recipe: the reference
     caches this pipeline reproduces were verified to be linearly related to
     the unclipped HU values, i.e. window clipping was not in effect when
     they were generated);
  4) whole-volume z-score normalization of the resampled image
     ((x - mean) / std, float64 intermediate -> float32);
  5) tumor mask bounding box + 5-voxel margin, then center crop / zero-pad
     to 96 x 96 x 96 (no zooming, no deformation; background tissue inside
     the bounding box is preserved);
  6) save as float32 ``{id}.npy`` with a leading channel axis -> (1, 96, 96, 96).

Inputs:
  --images-dir   directory of CT volumes named ``{id}.nii.gz``
  --masks-dir    directory of masks named ``{id}_mask.nii.gz``
  --cohort-csv   CSV with a column of case identifiers (default column
                 ``anon_id``; use --id-column for another name)
Outputs:
  --out-dir      one (1, 96, 96, 96) float32 .npy per case
  a manifest CSV (per-case status / shapes / bbox / mask voxels / error)

Supports resumable, chunked, parallel execution; per-case failures are
recorded in the manifest without aborting the run.

Usage (run from the repository root):
  python scripts/preprocess_roi_3d.py --images-dir data/raw/images \
      --masks-dir data/raw/masks --cohort-csv data/splits.csv \
      --out-dir roi_arrays/roi_3d --workers 4
  python scripts/preprocess_roi_3d.py --start 0 --end 100   # chunk
"""
import os
import sys
import argparse
import logging
import numpy as np
import pandas as pd
import SimpleITK as sitk
from concurrent.futures import ProcessPoolExecutor, as_completed

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)

# ---------------- recipe constants (do not change) ----------------
TARGET_SPACING = (1.0, 1.0, 1.0)
ROI_SIZE = (96, 96, 96)
MARGIN = 5


def get_logger(log_path):
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    logger = logging.getLogger("preprocess_roi_3d")
    if logger.handlers:
        return logger
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("[%(asctime)s] %(levelname)s %(message)s",
                            datefmt="%Y-%m-%d %H:%M:%S")
    ch = logging.StreamHandler()
    ch.setFormatter(fmt)
    logger.addHandler(ch)
    fh = logging.FileHandler(log_path, encoding="utf-8", mode="a")
    fh.setFormatter(fmt)
    logger.addHandler(fh)
    return logger


# ================= core recipe (values must not change) =================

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


def get_bounding_box(mask: np.ndarray, margin: int = MARGIN):
    """Mask bounding box + margin, clipped to the volume bounds."""
    nonzero = np.nonzero(mask)
    if len(nonzero[0]) == 0:
        raise ValueError("empty mask")
    z_min, z_max = nonzero[0].min(), nonzero[0].max()
    y_min, y_max = nonzero[1].min(), nonzero[1].max()
    x_min, x_max = nonzero[2].min(), nonzero[2].max()
    z_min = max(0, z_min - margin)
    z_max = min(mask.shape[0], z_max + margin + 1)
    y_min = max(0, y_min - margin)
    y_max = min(mask.shape[1], y_max + margin + 1)
    x_min = max(0, x_min - margin)
    x_max = min(mask.shape[2], x_max + margin + 1)
    return slice(z_min, z_max), slice(y_min, y_max), slice(x_min, x_max)


def crop_to_size(image: np.ndarray, target_size) -> np.ndarray:
    """Center crop / zero-pad to the target size, one axis at a time."""
    center = tuple(s // 2 for s in image.shape)
    result = image
    for i, (target, curr_size, c) in enumerate(zip(target_size, image.shape, center)):
        if curr_size >= target:
            start = max(0, c - target // 2)
            end = start + target
            if end > curr_size:
                start = curr_size - target
                end = curr_size
            result = np.take(result, range(start, end), axis=i)
        else:
            pad_before = (target - curr_size) // 2
            pad_after = target - curr_size - pad_before
            pad_width = [(0, 0)] * i + [(pad_before, pad_after)] + \
                        [(0, 0)] * (len(image.shape) - i - 1)
            result = np.pad(result, pad_width, mode="constant", constant_values=0.0)
    return result


def recipe_3d_zs(img_path: str, msk_path: str):
    """Full recipe: returns (roi (96,96,96) float32, meta dict)."""
    image = sitk.ReadImage(img_path)
    orig_shape = sitk.GetArrayFromImage(image).shape  # (z,y,x)

    # steps 1-2: resample to 1 mm
    image = resample_image_1mm(image)
    vol = sitk.GetArrayFromImage(image)
    resampled_shape = vol.shape

    # step 3: no window clipping (see module docstring)

    # step 4: whole-volume z-score (float64 intermediate, float32 at the end)
    mean = np.mean(vol)
    std = np.std(vol)
    if std > 0:
        vol = (vol - mean) / std
    else:
        vol = vol - mean
    vol = vol.astype(np.float32)

    # mask resampled to the same geometry
    mask = sitk.ReadImage(msk_path)
    mask = resample_mask_to(mask, image)
    mk = (sitk.GetArrayFromImage(mask) > 0).astype(np.uint8)
    del image, mask

    # step 5: bbox + margin=5 -> crop/zero-pad to 96^3
    bbox = get_bounding_box(mk)
    roi = vol[bbox]
    roi = crop_to_size(roi, ROI_SIZE)
    assert roi.shape == ROI_SIZE, f"unexpected ROI shape {roi.shape}"

    meta = {
        "orig_shape": "x".join(map(str, orig_shape)),
        "resampled_shape": "x".join(map(str, resampled_shape)),
        "bbox": f"{bbox[0].start}:{bbox[0].stop},{bbox[1].start}:{bbox[1].stop},{bbox[2].start}:{bbox[2].stop}",
        "mask_voxels": int((mk > 0).sum()),
    }
    return roi.astype(np.float32), meta


# ================= batch driver =================

def process_one(task):
    """Worker: process one case, return a manifest row."""
    pid, img_path, msk_path, out_dir = task
    try:
        roi, meta = recipe_3d_zs(img_path, msk_path)
        out = roi[np.newaxis].astype(np.float32)          # (1,96,96,96)
        np.save(os.path.join(out_dir, f"{pid}.npy"), out)
        return {"case_id": pid, "status": "ok", "error": "", **meta}
    except Exception as e:
        return {"case_id": pid, "status": "FAIL",
                "orig_shape": "", "resampled_shape": "", "bbox": "",
                "mask_voxels": "", "error": f"{type(e).__name__}: {e}"}


def main():
    ap = argparse.ArgumentParser(description="3D ROI preprocessing (z-score recipe)")
    ap.add_argument("--images-dir", default=os.path.join("data", "raw", "images"))
    ap.add_argument("--masks-dir", default=os.path.join("data", "raw", "masks"))
    ap.add_argument("--cohort-csv", default=os.path.join("data", "splits.csv"),
                    help="CSV with the case identifiers to process")
    ap.add_argument("--id-column", default="anon_id")
    ap.add_argument("--out-dir", default=os.path.join("roi_arrays", "roi_3d"))
    ap.add_argument("--manifest", default=os.path.join("results", "roi_3d_preprocess_manifest.csv"))
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=None)
    ap.add_argument("--workers", type=int, default=4,
                    help="parallel processes (peak ~1.5-2 GB RAM each)")
    args = ap.parse_args()

    logger = get_logger(os.path.join("results", "logs", "preprocess_roi_3d.log"))
    os.makedirs(args.out_dir, exist_ok=True)

    df = pd.read_csv(args.cohort_csv, dtype={args.id_column: str})
    ids = df[args.id_column].astype(str).str.strip().tolist()

    subset = ids[args.start: args.end] if args.end is not None else ids[args.start:]
    todo = []
    for pid in subset:
        if os.path.exists(os.path.join(args.out_dir, f"{pid}.npy")):
            continue  # resume support
        todo.append((pid,
                     os.path.join(args.images_dir, f"{pid}.nii.gz"),
                     os.path.join(args.masks_dir, f"{pid}_mask.nii.gz"),
                     args.out_dir))
    logger.info(f"cohort {len(ids)} cases | chunk [{args.start}:{args.end}] = {len(subset)} | "
                f"to process {len(todo)} (skipping {len(subset) - len(todo)} existing)")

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
                if done % 20 == 0 or done == len(todo):
                    logger.info(f"progress {done}/{len(todo)}")

        new = pd.DataFrame(results)
        if os.path.exists(args.manifest):
            old = pd.read_csv(args.manifest, dtype={"case_id": str})
            old = old[~old.case_id.isin(new.case_id)]
            new = pd.concat([old, new], ignore_index=True)
        os.makedirs(os.path.dirname(args.manifest), exist_ok=True)
        new.to_csv(args.manifest, index=False, encoding="utf-8-sig")

    if os.path.exists(args.manifest):
        manifest = pd.read_csv(args.manifest, dtype={"case_id": str})
        n_fail = int((manifest.status != "ok").sum())
        logger.info(f"manifest total {len(manifest)} cases | failed {n_fail} | "
                    f"log results/logs/preprocess_roi_3d.log")
        if n_fail:
            print(manifest[manifest.status != "ok"][["case_id", "error"]].to_string(index=False))


if __name__ == "__main__":
    main()
