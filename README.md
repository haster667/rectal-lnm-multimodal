# Multimodal prediction of lymph-node metastasis in rectal cancer

Code and de-identified data for the study:

> **Preoperative prediction of pathologic lymph-node metastasis in rectal
> cancer with multimodal deep learning: 3D / 2D / triplanar CNNs, IBSI
> radiomics, and clinical variables with systematic late / early /
> intermediate fusion** *(manuscript; citation to be added on publication)*

The repository reproduces the complete modeling pipeline on the released
958-case cohort: five unimodal branches trained with leakage-free five-fold
cross-validation, a systematic fusion matrix (31 branch combinations x 5
fusion methods = 155 fusion models), train-cohort-only champion selection,
and the statistical evaluation (DeLong CIs, threshold metrics).

---

## Study overview

- **Task**: preoperative binary prediction of pathologic lymph-node
  metastasis (pLNM) in rectal cancer.
- **Inputs**: tumor ROI from portal-venous phase CT (three representations:
  3D whole volume, single axial slice, triplanar), 107 IBSI radiomics
  features, and 13 prespecified preoperative clinical fields.
- **Design**: the internal cohort (692 cases) is split into a 489-case
  development set (5-fold CV; every train probability is an out-of-fold
  prediction) and a 203-case internal test set; three external cohorts
  (266 cases pooled) are evaluation-only. Model selection uses the
  training-cohort OOF AUC exclusively.
- **Branches**: 3D ResNet-50 (trained from scratch), 2D ResNet-18 and
  triplanar ResNet-18 (ImageNet-pretrained torchvision backbones),
  radiomics MLP and clinical MLP (LASSO pre-selection per fold).
- **Fusion**: late averaging, AUC-weighted late fusion, logistic stacking,
  early (feature-level) fusion and intermediate (representation-level)
  fusion, enumerated over all 31 non-empty branch combinations.

## Cohorts

| cohort | group | n | pLNM+ |
|---|---|---|---|
| internal | train (5-fold CV) | 489 | 263 |
| internal | int_test | 203 | 108 |
| external1 | ext_test | 100 | 57 |
| external2 | ext_test | 71 | 30 |
| external3 | ext_test | 95 | 46 |
| **external pooled** | ext_test | **266** | **133** |
| **total** | | **958** | |

## Results (ROC AUC)

Single branches (recomputed from the released predictions and verified
against the manuscript statistics):

| branch | train (OOF) | int_test | ext pooled | ext1 | ext2 | ext3 |
|---|---|---|---|---|---|---|
| 3D CNN | 0.8337 | 0.8074 | 0.8068 | 0.7960 | 0.8252 | 0.8341 |
| 2D CNN | 0.8094 | 0.7660 | 0.6658 | 0.7642 | 0.6081 | 0.7036 |
| Triplanar CNN | 0.7589 | 0.7372 | 0.7221 | 0.7797 | 0.6033 | 0.7249 |
| Radiomics MLP | 0.8008 | 0.8146 | 0.7832 | 0.8344 | 0.7618 | 0.7782 |
| Clinical MLP | 0.7780 | 0.8087 | 0.7416 | 0.6911 | 0.7829 | 0.7804 |

Fusion champions (one per fusion method, selected by train OOF AUC only;
the test cohorts never participated in selection):

| method | branches | train (OOF) | int_test | ext pooled | ext1 | ext2 | ext3 |
|---|---|---|---|---|---|---|---|
| late_mean | 3d+2d+clinpath | 0.8599 | 0.8233 | 0.8065 | 0.8168 | 0.7610 | 0.8168 |
| late_wauc | 3d+2d+clinpath | 0.8596 | 0.8208 | 0.8052 | 0.8160 | 0.7553 | 0.8154 |
| late_stack | 3d+2d+clinpath | 0.8561 | 0.8282 | 0.8175 | 0.8209 | 0.7821 | 0.8305 |
| early | triplanar+radmlp+clinpath | 0.8237 | 0.8237 | 0.8125 | 0.8388 | 0.8073 | 0.7906 |
| inter | 2d+clinpath | 0.8271 | 0.8103 | 0.7580 | 0.7719 | 0.7675 | 0.7826 |
| best single branch | 3d | 0.8337 | 0.8074 | 0.8068 | 0.7960 | 0.8252 | 0.8341 |

## Repository layout

```
rectal-lnm-multimodal/
  README.md                     this file
  requirements.txt
  LICENSE                       (to be added before publication)
  configs/
    preprocessing.yaml          ROI preprocessing recipe
    radiomics_ibsi.yaml         PyRadiomics IBSI extraction settings
    training.yaml               shared training defaults
    paths.template.yaml         template for local path overrides
  data/
    README.md                   data dictionary (READ THIS FIRST)
    splits.csv                  958-case skeleton (group/cohort/fold/label)
    clinical_features.csv       13 prespecified clinical fields
    radiomics_features.csv      107 IBSI features
    roi_manifest.csv            ROI array inventory (shapes/dtypes)
  predictions/
    branch_predictions.csv          5 branch probabilities, 958 cases
                                    (train rows = out-of-fold, test rows =
                                    five-fold ensemble mean)
    fusion_champion_predictions.csv the 5 fusion champions, long format
  src/
    models/cnn3d.py             LegacyResNet3D50 (3D branch)
    models/resnet2d.py          ResNet2D (2D + triplanar branches)
    models/mlp.py               RadMLP (radiomics / clinical / fusion MLPs)
    data/dataset.py             ROI datasets (3D / 2D / triplanar)
    data/ct_preprocessing.py    CT windowing / resampling helpers
    data/roi_extraction.py      2D ROI extraction helpers
    utils/helpers.py            config / seed / device / checkpoints
    utils/logger.py             logging
  scripts/
    preprocess_roi_3d.py        CT series -> roi_3d arrays
    preprocess_roi_2d.py        CT series -> roi_2d arrays
    preprocess_roi_triplanar.py CT series -> roi_triplanar arrays
    extract_radiomics.py        segmentations -> radiomics_features.csv
    train_3d.py                 3D branch, 5-fold CV
    train_2d.py                 2D branch, 5-fold CV
    train_triplanar.py          triplanar branch, 5-fold CV
    train_radiomics_mlp.py      radiomics MLP, 5-fold CV (CPU)
    train_clinical_mlp.py       clinical MLP, 5-fold CV (CPU)
    predict_per_fold.py         unified per-fold prediction (5 branches)
    extract_embeddings.py       per-fold CNN embeddings for fusion
    fusion_matrix.py            31 combinations x 5 methods = 155 models
    fusion_champions.py         champion selection + Excel + ROC figure
    evaluate_stats.py           DeLong AUC CIs + threshold metrics
```

## Installation

```bash
python -m venv .venv && source .venv/bin/activate    # Python 3.10+
pip install -r requirements.txt
```

PyTorch is pinned as `torch>=2.0` / `torchvision>=0.15`; install the CUDA
build matching your driver from https://pytorch.org if you want GPU
training (the MLP branches and the fusion matrix run on CPU regardless).

## Data availability

- **Tabular data** (`data/splits.csv`, `clinical_features.csv`,
  `radiomics_features.csv`, `roi_manifest.csv`): included in this
  repository, fully de-identified (see `data/README.md`).
- **Predictions** (`predictions/`): per-case probabilities of the five
  branches and the five fusion champions; every AUC reported in this
  README (and in the manuscript) is exactly reproducible from these
  files together with `data/splits.csv`.
- **ROI arrays** (`roi_arrays/roi_{3d,2d,triplanar}/RLNM-XXXX.npy`,
  958 cases x 3 representations): distributed as a separate bundle via
  Zenodo: *(DOI to be added on publication)*. Download and place the
  `roi_arrays/` directory at the repository root.
- **Raw CT imaging** cannot be redistributed because of patient-privacy
  regulations and the institutional ethics approvals; the preprocessing
  scripts are provided so the pipeline can be run on new data with the same
  conventions (plus your own `splits.csv`-style metadata).
- **Pretrained weights**: the 2D and triplanar branches use the torchvision
  ResNet-18 `ImageNet1K_V1` weights, downloaded automatically by
  torchvision on first use (with a graceful fallback to random init when
  offline). The 3D branch is trained from scratch and needs **no** external
  weights. No other external assets are required.

## Quickstart

With the repository root as the working directory and the ROI bundle in
place:

```bash
# 0) (optional, on your own DICOM/NIfTI data) regenerate the ROI arrays
python scripts/preprocess_roi_3d.py         --help
python scripts/preprocess_roi_2d.py         --help
python scripts/preprocess_roi_triplanar.py  --help
python scripts/extract_radiomics.py         --help

# 1) train the five branches (CNNs on GPU; MLPs on CPU)
python scripts/train_3d.py
python scripts/train_2d.py
python scripts/train_triplanar.py
python scripts/train_radiomics_mlp.py
python scripts/train_clinical_mlp.py

# 2) per-fold predictions (958 cases each; CNNs use multi-view inference
#    over axis-reversed views by default)
python scripts/predict_per_fold.py --branch 3d
python scripts/predict_per_fold.py --branch 2d
python scripts/predict_per_fold.py --branch triplanar
python scripts/predict_per_fold.py --branch radiomics
python scripts/predict_per_fold.py --branch clinical

# 3) per-fold CNN embeddings (needed by the early/inter fusion methods)
python scripts/extract_embeddings.py

# 4) fusion matrix (155 models; incremental and resume-safe)
python scripts/fusion_matrix.py

# 5) champion selection (train OOF AUC only) + Excel + ROC figure
python scripts/fusion_champions.py

# 6) statistical evaluation (DeLong 95% CI + train-Youden threshold metrics)
python scripts/evaluate_stats.py --preds results/fusion/fusion_probs_long_155.csv
```

Every long-running script supports `--max-seconds N` with checkpointing and
`--resume`, so the pipeline can be executed in time-boxed chunks.

## Leakage-free conventions (important)

- Train-cohort probabilities are always **out-of-fold**: a case is scored by
  the fold model that never saw it in training. Test rows use the
  five-fold ensemble mean. `predict_per_fold.py` stores both, and the
  fusion code assembles them with the same rule.
- All scalers, PCA and LASSO selectors are fitted on the current cv_train
  split only.
- CNN inference averages probabilities over axis-reversed views (8 views
  for 3D, 4 for 2D/triplanar; disable with `--no-multi-view`).
- Fusion champions are selected by the train OOF AUC only.

## Release ↔ original script map

For the study team's traceability, the release files correspond to the
original internal experiment scripts as follows (the originals are not part
of the release):

| release | original internal script/module |
|---|---|
| `scripts/train_3d.py` | `scripts/step05p_train_3d_zs2_cv_v4.py` |
| `scripts/train_2d.py` | `scripts/step05q_train_2d_cv_v4.py` |
| `scripts/train_triplanar.py` | `scripts/step05t_train_triplanar_cv_v4.py` |
| `scripts/train_radiomics_mlp.py` | `scripts/step05s_train_rad_mlp_cv_v4.py` |
| `scripts/train_clinical_mlp.py` | `scripts/step05x_train_clinical_path_np_mlp_cv_v4.py` |
| `scripts/predict_per_fold.py --branch 3d` | `scripts/step06p_predict_3d_zs2_cv_v4.py` |
| `scripts/predict_per_fold.py --branch 2d/triplanar` | the step06x per-fold 2D/triplanar prediction script (v4) |
| `scripts/predict_per_fold.py --branch radiomics` | `scripts/step06zb_predict_rad_mlp_v4.py` |
| `scripts/predict_per_fold.py --branch clinical` | `scripts/step06zm_predict_clinical_path_np_v4.py` |
| `scripts/extract_embeddings.py` | `scripts/step09a_extract_fusion_embeddings.py` |
| `scripts/fusion_matrix.py` | `scripts/step09g_fusion_matrix_v3.py` |
| `scripts/fusion_champions.py` | `scripts/step09h_train_selected_champions_v3.py` |
| `scripts/evaluate_stats.py` | the DeLong / threshold-metric core of `scripts/step10b_stats_tests.py` |
| `scripts/preprocess_roi_3d.py` | `scripts/step03c_preprocess_3d_zs.py` (+ new-batch variant) |
| `scripts/preprocess_roi_2d.py` | `scripts/step03_preprocess.py` (2D ROI path) |
| `scripts/preprocess_roi_triplanar.py` | `scripts/step03e_preprocess_triplanar.py` |
| `scripts/extract_radiomics.py` | `scripts/step03b_radiomics.py` |
| `src/models/cnn3d.py` | `src/models/cnn3d_legacy.py` (`LegacyResNet3D50`, unchanged) |
| `src/models/resnet2d.py` | the legacy ResNet module shared by the 2D and triplanar branches (renamed, logic unchanged) |

**Renaming note.** A small number of legacy identifiers were renamed for
clarity and consistency in the release; no algorithmic change is implied:
the clinical branch `clinpath` (internal tag: 13-field "no-postoperative-
fields" clinical MLP), the 2D/triplanar model class `ResNet2D`, the
triplanar dataset `RoiTriplanarDataset`, and the "multi-view inference"
wording for axis-reversed view averaging. Training recipes, hyperparameters,
seeds and data flow are line-for-line identical to the experiments behind
the manuscript.

## Ethics and de-identification

The study was conducted under institutional ethics approvals with a waiver
of informed consent for retrospective analysis. All released data are
de-identified: original identifiers were replaced by random codes
(`RLNM-0001` ... `RLNM-0958`) via a seeded random permutation; the mapping
is retained only by the study team under data-use control and is not part
of this release. No dates, names, or site identifiers are included. Do not
attempt to re-identify any case.

## Citation

*(to be added on publication)*

## License

*(to be added before public release)*
