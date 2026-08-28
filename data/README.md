# Data description

This directory contains the de-identified tabular data of the study cohort.
All files use anonymized case identifiers (`anon_id`, `RLNM-0001` ...
`RLNM-0958`) assigned by a seeded random permutation; no mapping to the
original identifiers is distributed.

## `splits.csv` — cohort skeleton (958 rows)

| column | meaning |
|---|---|
| `anon_id` | anonymized case identifier |
| `group` | `train` (489, development cohort with 5-fold CV) / `int_test` (203, internal test) / `ext_test` (266, pooled external test) |
| `cohort` | `internal` (692) / `external1` (100) / `external2` (71) / `external3` (95) |
| `fold` | CV fold 0-4 for `train` rows (the fold in which the case served as cv_val); empty for test rows |
| `label` | pathologic lymph-node metastasis (pLNM): 1 = positive, 0 = negative |

Positive counts: train 263/489, int_test 108/203, external1 57/100,
external2 30/71, external3 46/95 (pooled external 133/266).
Fold sizes: 98 / 98 / 98 / 98 / 97.

## `clinical_features.csv` — 13 prespecified preoperative fields (958 rows x 14 columns)

All 13 fields are complete (0 missing) and entered as numeric codes exactly
as recorded; no one-hot encoding is applied.

| column | meaning | unit / coding |
|---|---|---|
| `age` | age at diagnosis | years |
| `gender` | sex | 1 = male, 0 = female |
| `height` | body height | cm |
| `weight` | body weight | kg |
| `bmi` | body-mass index | kg/m^2 |
| `afp` | serum alpha-fetoprotein | ng/mL |
| `cea` | serum carcinoembryonic antigen | ng/mL |
| `ca125` | serum cancer antigen 125 | U/mL |
| `ct_stage` | clinical T stage on CT | 1 / 2 / 3 / 4 |
| `tumor_length` | tumor longitudinal length on imaging | cm |
| `differentiation` | histologic differentiation | 1 = well, 2 = moderately, 3 = poorly differentiated |
| `distance_from_anal_verge` | tumor distance from the anal verge | cm |
| `gross_type` | gross (macroscopic) tumor type | 1 / 2 / 3, coded as recorded in the source |

The nodal stage field is **not** part of this table: it encodes the label
itself and including it in any model would be label leakage.

## `radiomics_features.csv` — IBSI radiomics (958 rows x 108 columns)

`anon_id` + 107 PyRadiomics `original_*` features (0 missing), extracted
from the tumor segmentation on the portal-venous phase CT per the IBSI
reference manual (extraction configuration: `../configs/radiomics_ibsi.yaml`):

| class | count |
|---|---|
| shape | 14 |
| firstorder | 18 |
| glcm | 24 |
| glrlm | 16 |
| glszm | 16 |
| gldm | 14 |
| ngtdm | 5 |

## `roi_manifest.csv` — ROI array inventory (958 rows)

One row per case: for each of the three ROI bundles (`roi_3d`, `roi_2d`,
`roi_triplanar`) the manifest records whether the array file exists and its
verified shape and dtype (columns `roi_<bundle>_exists / _shape / _dtype`).
The arrays themselves are stored in the separate `roi_arrays/` bundle (one
`{anon_id}.npy` per case per bundle), not in this repository:

| ROI | file | shape | dtype | preprocessing summary |
|---|---|---|---|---|
| 3D | `roi_3d/{anon_id}.npy` | (1, 96, 96, 96) | float32 | 1 mm isotropic resampling; whole-volume z-score (no HU windowing); tumor bounding box + 5-voxel margin, center crop/zero-pad to 96^3 |
| 2D | `roi_2d/{anon_id}.npy` | (1, 224, 224) | float16 | axial slice with the largest tumor cross-section; HU window [-125, 75] mapped to [0, 1]; tumor bounding box + 20% margin resized to 224^2; no resampling |
| triplanar | `roi_triplanar/{anon_id}.npy` | (3, 224, 224) | float16 | 1 mm isotropic resampling; same HU window; largest-cross-section slice along each of the axial/coronal/sagittal axes as the 3 channels |

All released arrays are float16/float32 in the conventions above. The
preprocessing scripts additionally accept integer-encoded grayscale inputs
and normalize them transparently (see `scripts/preprocess_roi_2d.py`), so
the pipeline can also be applied to non-DICOM-derived CT data.

## De-identification statement

All direct identifiers were removed. Case identifiers were replaced by
random codes (`RLNM-0001` ... `RLNM-0958`) using a seeded random
permutation (`numpy.random.RandomState(seed)` permutation); the mapping
table is retained only by the study team under data-use agreement control
and is **not** part of this release. No dates, names, site identifiers or
free-text fields are included. Raw CT imaging cannot be redistributed
because of patient-privacy regulations; the derived ROI arrays are shared
through the channel described in the top-level `README.md` (Data
availability).
