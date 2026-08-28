# -*- coding: utf-8 -*-
"""
2D ROI preprocessing (single axial slice)
==========================================
Reproduces the exact chain that generated the released ``roi_2d`` arrays,
for users who want to process their own CT data:

  1) read image/mask nii.gz with SimpleITK (4D volumes: first frame; vector
     images: first component);
  2) intensity normalization to [0, 1]:
     - integer-encoded grayscale scans (integer values within
       [-1024, -769] and at most 256 unique values, i.e. 8-bit gray
       levels stored with a -1024 offset): rescale by (v + 1024) / 255,
       no HU windowing;
     - all other scans: clip HU to [-125, 75] (window width 200 / level -25)
       and map linearly to [0, 1] (src.data.ct_preprocessing.apply_window);
     the detection runs on the raw integer volume, before any transform;
  3) axial slice with the largest tumor cross-section, mask 2D bounding box
     + 20% margin, resize to 224 x 224 (order=1, anti_aliasing=True,
     preserve_range=True) -- see src.data.roi_extraction.extract_2d;
     NOTE: no spatial resampling is applied for the 2D branch (native
     in-plane resolution);
  4) save as float16 ``{id}.npy`` with a leading channel axis -> (1, 224, 224).

Inputs / outputs and resumable chunked parallel execution are identical in
spirit to preprocess_roi_3d.py; per-case failures are recorded in the
manifest without aborting the run.

Usage (run from the repository root):
  python scripts/preprocess_roi_2d.py --images-dir data/raw/images \
      --masks-dir data/raw/masks --cohort-csv data/splits.csv \
      --out-dir roi_arrays/roi_2d --workers 6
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

logger = get_logger("preprocess_roi_2d")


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
    within [-1024, -769] (width 255) and at most 256 unique values."""
    if not np.issubdtype(vol.dtype, np.integer):
        return False
    return int(vol.min()) >= -1024 and int(vol.max()) <= -769 \
        and len(np.unique(vol)) <= 256


def process_one(task):
    """Worker: process one case -> save a (1, 224, 224) float16 npy."""
    pid, img_path, msk_path, out_dir = task
    try:
        from src.data.ct_preprocessing import apply_window
        from src.data.roi_extraction import extract_2d

        img = read_3d(img_path)
        msk = read_3d(msk_path)
        vol = sitk.GetArrayFromImage(img)          # (z, y, x)
        mk = sitk.GetArrayFromImage(msk)
        del img, msk
        assert vol.shape == mk.shape, f"shape mismatch vol{vol.shape} vs mask{mk.shape}"
        assert mk.max() > 0, "empty mask"
        n_voxels = int((mk > 0).sum())
        vol_shape = str(vol.shape)

        if is_legacy_8bit(vol):
            # data is already windowed 8-bit grayscale (0..255 stored as
            # -1024..-769); undo the offset and normalize, no HU windowing
            vol = (vol.astype(np.float32) + 1024.0) / 255.0
            special = "legacy_8bit"
        else:
            vol = apply_window(vol)                 # HU clip + normalize [0,1]
            special = ""

        r2d, info2d = extract_2d(vol, mk)
        del vol, mk

        # sanity: windowed output must lie in [0, 1] and be non-empty
        mn, mx = float(r2d.min()), float(r2d.max())
        assert 0.0 <= mn and mx <= 1.0, f"2d range abnormal [{mn},{mx}]"
        assert mx > 0.0, "all-zero ROI"

        np.save(os.path.join(out_dir, f"{pid}.npy"), r2d.astype(np.float16))
        return {"case_id": pid, "status": "ok", "special": special,
                "vol_shape": vol_shape, "mask_voxels": n_voxels,
                "max_slice": info2d["slice"], "error": ""}
    except Exception as e:
        return {"case_id": pid, "status": "FAIL", "special": "",
                "vol_shape": "", "mask_voxels": "", "max_slice": "",
                "error": f"{type(e).__name__}: {e}"}


def main():
    ap = argparse.ArgumentParser(description="2D ROI preprocessing (single axial slice)")
    ap.add_argument("--images-dir", default=os.path.join("data", "raw", "images"))
    ap.add_argument("--masks-dir", default=os.path.join("data", "raw", "masks"))
    ap.add_argument("--cohort-csv", default=os.path.join("data", "splits.csv"))
    ap.add_argument("--id-column", default="anon_id")
    ap.add_argument("--out-dir", default=os.path.join("roi_arrays", "roi_2d"))
    ap.add_argument("--manifest", default=os.path.join("results", "roi_2d_preprocess_manifest.csv"))
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=None)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    df = pd.read_csv(args.cohort_csv, dtype={args.id_column: str})
    ids = df[args.id_column].astype(str).str.strip().tolist()

    subset = ids[args.start: args.end] if args.end is not None else ids[args.start:]
    todo = []
    for pid in subset:
        if os.path.exists(os.path.join(args.out_dir, f"{pid}.npy")):
            continue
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
                if done % 50 == 0 or done == len(todo):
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
        logger.info(f"manifest total {len(manifest)} cases | failed {n_fail}")
        if n_fail:
            print(manifest[manifest.status != "ok"][["case_id", "error"]].to_string(index=False))


if __name__ == "__main__":
    main()
