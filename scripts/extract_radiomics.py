# -*- coding: utf-8 -*-
"""
Radiomics feature extraction (PyRadiomics + IBSI configuration)
================================================================
Extracts the 107 IBSI-compliant features (original image only: shape 14 +
firstorder 18 + glcm 24 + glrlm 16 + glszm 16 + gldm 14 + ngtdm 5) from each
CT volume + tumor mask, using configs/radiomics_ibsi.yaml. This is the exact
configuration that produced the released data/radiomics_features.csv; you only
need this script to process your own data (the released table already covers
the study cohort).

Speed/memory note: image and mask are first cropped to the mask bounding box
+ 10 voxels, which reduces memory from GB to MB and gives a ~10x speedup.
This is scientifically equivalent because the features depend only on the
masked region (voxels outside it do not enter the computation).

Inputs:
  --images-dir   directory of CT volumes named ``{id}.nii.gz``
  --masks-dir    directory of masks named ``{id}_mask.nii.gz``
  --cohort-csv   CSV with the case identifiers (default column ``anon_id``)
Output:
  --out-csv      one row per case: 107 ``original_*`` feature columns + id

Supports resumable chunked parallel execution (every 50 cases the table is
saved incrementally).

Usage (run from the repository root):
  python scripts/extract_radiomics.py --workers 8
  python scripts/extract_radiomics.py --start 0 --end 150 --workers 8
"""
import os
import sys
import argparse
import numpy as np
import pandas as pd
from concurrent.futures import ProcessPoolExecutor, as_completed

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.utils.logger import get_logger

logger = get_logger("extract_radiomics")
PARAMS = os.path.abspath(os.path.join(os.path.dirname(__file__), "..",
                                      "configs", "radiomics_ibsi.yaml"))

# diagnostic fields produced by pyradiomics (not features; dropped on output)
DIAG_PREFIX = "diagnostics_"


def extract_one(args):
    pid, img_path, msk_path = args
    try:
        import SimpleITK as sitk
        from radiomics import featureextractor

        # crop to mask bbox + 10 voxels first: memory drops from GB to MB,
        # ~10x faster; equivalent because features only depend on the mask region
        img = sitk.ReadImage(img_path)
        msk = sitk.ReadImage(msk_path)
        # in some cases the mask physical header differs from the image while
        # the voxel arrays are aligned -> force identical geometry
        msk.CopyInformation(img)
        arr = sitk.GetArrayFromImage(msk)
        coords = np.where(arr > 0)
        pad = 10  # voxels
        lo = [max(0, int(c.min()) - pad) for c in coords]
        hi = [min(arr.shape[i], int(c.max()) + 1 + pad) for i, c in enumerate(coords)]
        # SimpleITK index order is (x,y,z); numpy is (z,y,x)
        roi_filter = sitk.RegionOfInterestImageFilter()
        size = [hi[2] - lo[2], hi[1] - lo[1], hi[0] - lo[0]]
        idx = [lo[2], lo[1], lo[0]]
        roi_filter.SetSize(size)
        roi_filter.SetIndex(idx)
        img_c = roi_filter.Execute(img)
        msk_c = roi_filter.Execute(msk)

        ext = featureextractor.RadiomicsFeatureExtractor(PARAMS)
        ext.disableAllFeatures()
        for cls in ["firstorder", "shape", "glcm", "glrlm", "glszm", "gldm", "ngtdm"]:
            ext.enableFeatureClassByName(cls)
        result = ext.execute(img_c, msk_c)
        feats = {k: float(v) for k, v in result.items()
                 if not k.startswith(DIAG_PREFIX)}
        feats["case_id"] = pid
        return feats
    except Exception as e:
        import traceback
        return {"case_id": pid, "error": f"{type(e).__name__}: {e}",
                "trace": traceback.format_exc()[-500:]}


def main():
    ap = argparse.ArgumentParser(description="Radiomics feature extraction (PyRadiomics, IBSI config)")
    ap.add_argument("--images-dir", default=os.path.join("data", "raw", "images"))
    ap.add_argument("--masks-dir", default=os.path.join("data", "raw", "masks"))
    ap.add_argument("--cohort-csv", default=os.path.join("data", "splits.csv"))
    ap.add_argument("--id-column", default="anon_id")
    ap.add_argument("--out-csv", default=os.path.join("data", "radiomics_features.csv"))
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=None)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    df = pd.read_csv(args.cohort_csv, dtype={args.id_column: str})
    ids = df[args.id_column].astype(str).str.strip().tolist()

    done_ids = set()
    if os.path.exists(args.out_csv):
        old = pd.read_csv(args.out_csv, dtype={"case_id": str})
        done_ids = set(old["case_id"])
        rows = old.to_dict("records")
    else:
        rows = []

    jobs = [(pid,
             os.path.join(args.images_dir, f"{pid}.nii.gz"),
             os.path.join(args.masks_dir, f"{pid}_mask.nii.gz"))
            for pid in ids if pid not in done_ids]
    jobs = jobs[args.start: args.end] if args.end else jobs[args.start:]
    logger.info(f"to extract {len(jobs)} cases ({len(done_ids)} already done) | params: {PARAMS}")

    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(extract_one, j): j[0] for j in jobs}
        done = 0
        for fut in as_completed(futs):
            rows.append(fut.result())
            done += 1
            if done % 50 == 0:
                logger.info(f"progress {done}/{len(jobs)}")
                pd.DataFrame(rows).to_csv(args.out_csv, index=False, encoding="utf-8-sig")

    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(os.path.abspath(args.out_csv)), exist_ok=True)
    df.to_csv(args.out_csv, index=False, encoding="utf-8-sig")

    n_err = df["error"].notna().sum() if "error" in df.columns else 0
    feat_cols = [c for c in df.columns if c.startswith("original_")]
    logger.info(f"total {len(df)} cases | {len(feat_cols)} features | failed {n_err}")
    if n_err:
        print(df[df["error"].notna()][["case_id", "error"]].head(10).to_string(index=False))


if __name__ == "__main__":
    main()
