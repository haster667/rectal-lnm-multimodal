# -*- coding: utf-8 -*-
"""
Unified per-fold prediction for all five branches
==================================================
Each of the 5 fold checkpoints scores every case in splits.csv (958 cases,
row order preserved), producing results/preds/{branch}_per_fold_preds.csv
with columns:

    anon_id, prob_fold0, ..., prob_fold4, prob_ensemble_mean

(prob_ensemble_mean = simple mean over the available fold columns).
These per-fold tables are the input of scripts/fusion_matrix.py and of the
OOF/ensemble assembly: for train rows the probability of the case's own
cv fold is the leakage-free out-of-fold (OOF) prediction; for all other
rows prob_ensemble_mean is the test-time prediction.

Branches:
  3d         LegacyResNet3D50 on roi_3d arrays (1, 96, 96, 96) float32;
             batch size 4; checkpoints results/checkpoints/cnn3d/foldK/best.pth
             (bare EMA state_dict; wrapped dicts are unwrapped tolerantly)
  2d         ResNet2D on roi_2d arrays (1, 224, 224) float16 (channel repeated
             x3 by the dataset); batch size 32; .../cnn2d/foldK/best.pth
  triplanar  ResNet2D on roi_triplanar arrays (3, 224, 224) float16;
             batch size 32; .../triplanar/foldK/best.pth
  radiomics  RadMLP + per-fold StandardScaler/LASSO selection stored in the
             checkpoint (results/checkpoints/radmlp/foldK/best.pth); CPU
  clinical   RadMLP, same convention; results/checkpoints/clinical_mlp/foldK/best.pth

Multi-view inference (CNN branches, ON by default; --no-multi-view disables):
  - 3d: 8 views = all combinations of spatial-axis reversal over the
    (D, H, W) axes (tensor dims 2, 3, 4), probabilities averaged.
  - 2d / triplanar: 4 views = original, width-axis mirror, height-axis
    mirror, both-axis mirror (tensor dims 2, 3), probabilities averaged.
  Axis reversal is implemented with negative-step slicing (_mirror), which
  returns values identical to the standard axis-reversal utility.

MLP inference convention (from the checkpoint, leakage-free):
  take the feature columns in all_feature_cols order -> (X - scaler_mean) /
  scaler_scale over the full column set -> keep feature_cols -> RadMLP.

Usage:
  python scripts/predict_per_fold.py --branch 3d
  python scripts/predict_per_fold.py --branch 2d --folds 0 1   # chunk, cached
  python scripts/predict_per_fold.py --branch radiomics
  python scripts/predict_per_fold.py --branch 3d --no-multi-view
  python scripts/predict_per_fold.py --branch 2d --merge-only  # re-merge only
"""
import argparse
import itertools
import os
import sys

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.utils.helpers import (load_config, project_path, set_seed, get_device,
                               load_checkpoint)
from src.utils.logger import get_logger

N_FOLDS = 5

BRANCH_CFG = {
    "3d": {
        "kind": "cnn", "ckpt": "cnn3d", "roi": "roi_3d",
        "dataset": "Roi3DZSNpyDataset", "views": "3d", "bs": 4,
    },
    "2d": {
        "kind": "cnn", "ckpt": "cnn2d", "roi": "roi_2d",
        "dataset": "Roi2DDataset", "views": "2d", "bs": 32,
    },
    "triplanar": {
        "kind": "cnn", "ckpt": "triplanar", "roi": "roi_triplanar",
        "dataset": "RoiTriplanarDataset", "views": "2d", "bs": 32,
    },
    "radiomics": {
        "kind": "mlp", "ckpt": "radmlp", "features": "radiomics_features.csv",
    },
    "clinical": {
        "kind": "mlp", "ckpt": "clinical_mlp", "features": "clinical_features.csv",
    },
}


# ------------------------------------------------------------------ axis reversal
def _mirror(x, dims):
    """Reverse tensor ``x`` along each dim in ``dims`` via negative-step
    slicing. Returns values identical to the standard axis-reversal utility;
    the result is made contiguous so any downstream op accepts it."""
    idx = [slice(None)] * x.ndim
    for d in dims:
        idx[d] = slice(None, None, -1)
    return x[tuple(idx)].contiguous()


def multiview_3d(x):
    """8 views: all spatial-axis reversal combinations over dims (2, 3, 4)."""
    views = []
    spatial = (2, 3, 4)                        # (D, H, W)
    for flags in itertools.product((False, True), repeat=3):
        dims = [d for d, f in zip(spatial, flags) if f]
        views.append(_mirror(x, dims) if dims else x)
    return views


def multiview_2d(x):
    """4 views: original / width mirror / height mirror / both (dims 2, 3)."""
    return [x, _mirror(x, [3]), _mirror(x, [2]), _mirror(x, [2, 3])]


# ------------------------------------------------------------------ CNN inference
@torch.no_grad()
def predict_cnn_probs(model, loader, device, use_amp, views_fn):
    """Batch inference (eval + no_grad + optional AMP); per-view sigmoid
    probabilities are averaged. ``views_fn`` maps a batch tensor to a list of
    views (identity list when multi-view is disabled)."""
    model.eval()
    probs = []
    for x, _ in loader:
        x = x.to(device, non_blocking=True)
        views = views_fn(x)
        acc = torch.zeros(x.size(0), dtype=torch.float32, device=device)
        for v in views:
            with torch.cuda.amp.autocast(enabled=use_amp):
                logits = model(v).squeeze(1)        # (B,)
            acc += torch.sigmoid(logits.float())
        probs.append((acc / len(views)).cpu().numpy())
    return np.concatenate(probs) if probs else np.empty(0, dtype=np.float64)


def load_cnn_fold_model(branch, fold, ckpt_root, device):
    """Instantiate the branch model and load foldK/best.pth. Returns
    (model, ckpt_path); (None, ckpt_path) when the checkpoint is missing."""
    if branch == "3d":
        from src.models.cnn3d import LegacyResNet3D50
        model = LegacyResNet3D50(num_classes=1, in_channels=1, dropout=0.5)
    else:
        from src.models.resnet2d import ResNet2D
        model = ResNet2D(num_classes=1, in_channels=3, dropout=0.5,
                         pretrained=False)
    ckpt_path = os.path.join(ckpt_root, f"fold{fold}", "best.pth")
    if not os.path.isfile(ckpt_path):
        return None, ckpt_path
    state = load_checkpoint(ckpt_path, map_location=device)
    if isinstance(state, dict):
        for key in ("state_dict", "model_state_dict", "model"):
            if key in state and isinstance(state[key], dict):
                state = state[key]
                break
    model.load_state_dict(state)
    model = model.to(device)
    model.eval()
    return model, ckpt_path


# ------------------------------------------------------------------ MLP inference
@torch.no_grad()
def predict_mlp_probs(model, X):
    """Single-model forward (CPU, eval + no_grad); sigmoid probabilities in
    the row order of X."""
    model.eval()
    logits = model(torch.from_numpy(X)).squeeze(1)
    return torch.sigmoid(logits).cpu().numpy().astype(np.float64)


def load_mlp_fold_model(fold, ckpt_root):
    """Load foldK/best.pth of an MLP branch. Returns
    (model, scaler_mean, scaler_scale, all_feature_cols, selected_cols, path)."""
    from src.models.mlp import RadMLP
    ckpt_path = os.path.join(ckpt_root, f"fold{fold}", "best.pth")
    if not os.path.isfile(ckpt_path):
        raise RuntimeError(f"fold {fold} checkpoint missing: {ckpt_path} "
                           f"(train the branch first)")
    c = load_checkpoint(ckpt_path, map_location="cpu")
    selected_cols = list(c["feature_cols"])
    all_feature_cols = list(c["all_feature_cols"])
    model = RadMLP(in_dim=len(selected_cols), hidden=(64, 32), dropout=0.3,
                   num_classes=1)
    model.load_state_dict(c["model"])
    model.eval()
    mean = np.asarray(c["scaler_mean"], dtype=np.float64)
    scale = np.asarray(c["scaler_scale"], dtype=np.float64)
    assert len(all_feature_cols) == len(mean) == len(scale), \
        f"fold {fold} checkpoint scaler/feature-column dimensions disagree"
    return model, mean, scale, all_feature_cols, selected_cols, ckpt_path


# ------------------------------------------------------------------ shared
def partial_path(branch, fold, multi_view):
    tag = "mv" if multi_view else "single"
    return os.path.join(project_path("results", "preds", "_per_fold"),
                        f"{branch}_fold{fold}_{tag}.csv")


def merge_per_fold(branch, df, multi_view, logger):
    """Merge the per-fold partial CSVs into results/preds/{branch}_per_fold_preds.csv."""
    out = df[["anon_id"]].copy()
    prob_cols = []
    for fold in range(N_FOLDS):
        col = f"prob_fold{fold}"
        fp = partial_path(branch, fold, multi_view)
        if not os.path.isfile(fp):
            logger.warning(f"fold {fold} partial result missing, {col} = NaN: {fp}")
            out[col] = np.nan
            continue
        sub = pd.read_csv(fp, dtype={"anon_id": str})
        m = dict(zip(sub["anon_id"], sub[col]))
        out[col] = out["anon_id"].map(m)
        prob_cols.append(col)
    out["prob_ensemble_mean"] = out[prob_cols].mean(axis=1) if prob_cols else np.nan

    out_path = project_path("results", "preds", f"{branch}_per_fold_preds.csv")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    out.to_csv(out_path, index=False)
    logger.info(f"per-fold prediction table saved: {out_path}")

    n_nan = int(out[prob_cols + ["prob_ensemble_mean"]].isna().sum().sum())
    n_dup = int(out["anon_id"].duplicated().sum())
    print(f"\n===== {branch} per-fold prediction summary ({len(out)} cases) =====")
    print(f"output: {out_path}")
    for col in prob_cols + ["prob_ensemble_mean"]:
        print(f"  {col}: valid {int(out[col].notna().sum())}/{len(out)}")
    print(f"check: rows={len(out)} | NaN cells={n_nan} | duplicated anon_id={n_dup}")
    print("===========================================================\n")
    return out_path, n_nan


def parse_args():
    ap = argparse.ArgumentParser(
        description="Unified per-fold prediction for all five branches "
                    "(958 cases; multi-view inference on CNN branches)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--branch", required=True,
                    choices=list(BRANCH_CFG.keys()),
                    help="which branch to run")
    ap.add_argument("--splits", default=project_path("data", "splits.csv"),
                    help="splits CSV (anon_id, group, cohort, fold, label)")
    ap.add_argument("--roi-dir", default=None,
                    help="ROI array directory (CNN branches; default "
                         "roi_arrays/<branch-specific>)")
    ap.add_argument("--features", default=None,
                    help="feature CSV (MLP branches; default data/<branch-specific>)")
    ap.add_argument("--ckpt-root", default=None,
                    help="checkpoint root (default results/checkpoints/<branch>)")
    ap.add_argument("--batch-size", type=int, default=None,
                    help="inference batch size (default 4 for 3d, 32 for 2d/triplanar)")
    ap.add_argument("--no-multi-view", action="store_true",
                    help="disable multi-view inference (default: ON; 8 views for "
                         "3d, 4 views for 2d/triplanar, probabilities averaged)")
    ap.add_argument("--num-workers", type=int, default=None,
                    help="DataLoader workers (default from configs/training.yaml)")
    ap.add_argument("--folds", type=int, nargs="+", default=None,
                    choices=range(N_FOLDS),
                    help="run only these folds (partials are cached; finished "
                         "folds are skipped)")
    ap.add_argument("--merge-only", action="store_true",
                    help="no inference; only re-merge the cached per-fold partials")
    return ap.parse_args()


def main():
    args = parse_args()
    cfg = BRANCH_CFG[args.branch]
    logger = get_logger(f"predict_per_fold_{args.branch}")
    set_seed(42)

    df = pd.read_csv(args.splits, dtype={"anon_id": str})
    assert df["anon_id"].is_unique, "splits.csv anon_id is not unique"
    df["label"] = df["label"].astype(int)
    logger.info(f"cohort: {len(df)} cases | "
                + " | ".join(f"{g}={int((df['group'] == g).sum())}"
                             for g in ["train", "int_test", "ext_test"]))

    multi_view = not args.no_multi_view
    ckpt_root = args.ckpt_root or project_path("results", "checkpoints",
                                               cfg["ckpt"])
    os.makedirs(os.path.dirname(partial_path(args.branch, 0, multi_view)),
                exist_ok=True)

    if cfg["kind"] == "cnn":
        device = get_device()
        tcfg = load_config("training")
        num_workers = args.num_workers if args.num_workers is not None \
            else int(tcfg["common"].get("num_workers", 4))
        use_amp = bool(tcfg["common"].get("amp", True)) and device.type == "cuda"
        batch_size = args.batch_size or cfg["bs"]
        data_dir = args.roi_dir or project_path("roi_arrays", cfg["roi"])
        views_fn = None
        if multi_view:
            views_fn = multiview_3d if cfg["views"] == "3d" else multiview_2d
        logger.info(f"config: branch={args.branch} | ckpt={ckpt_root} | "
                    f"data={data_dir} | bs={batch_size} | "
                    f"multi-view={'on' if multi_view else 'off'} | amp={use_amp}")

        if not args.merge_only:
            from src.data import dataset as _ds_mod
            DatasetCls = getattr(_ds_mod, cfg["dataset"])
            loader = None
            want = args.folds if args.folds else list(range(N_FOLDS))
            for fold in want:
                fp = partial_path(args.branch, fold, multi_view)
                if os.path.isfile(fp):
                    logger.info(f"fold {fold} partial exists, skipped: {fp}")
                    continue
                model, ckpt_path = load_cnn_fold_model(args.branch, fold,
                                                       ckpt_root, device)
                if model is None:
                    logger.warning(f"fold {fold} checkpoint missing, skipped: "
                                   f"{ckpt_path}")
                    continue
                if loader is None:
                    ds = DatasetCls(df["anon_id"].tolist(), df["label"].tolist(),
                                    data_dir, augment=False)
                    loader = DataLoader(ds, batch_size=batch_size, shuffle=False,
                                        num_workers=num_workers,
                                        pin_memory=(device.type == "cuda"))
                vf = views_fn or (lambda x: [x])
                logger.info(f"fold {fold}: inference over {len(df)} cases "
                            f"(multi-view={'on' if multi_view else 'off'}): "
                            f"{ckpt_path}")
                probs = predict_cnn_probs(model, loader, device, use_amp, vf)
                pd.DataFrame({"anon_id": df["anon_id"],
                              f"prob_fold{fold}": probs}).to_csv(fp, index=False)
                logger.info(f"fold {fold} partial saved: {fp}")
                del model
                if device.type == "cuda":
                    torch.cuda.empty_cache()

    else:  # MLP branches (CPU)
        feat_path = args.features or project_path("data", cfg["features"])
        feat = pd.read_csv(feat_path, dtype={"anon_id": str}).set_index("anon_id")
        missing = [p for p in df["anon_id"] if p not in feat.index]
        assert not missing, f"anon_id missing from {feat_path}: {missing[:5]}"
        logger.info(f"config: branch={args.branch} | ckpt={ckpt_root} | "
                    f"features={feat_path} | device=cpu")

        if not args.merge_only:
            want = args.folds if args.folds else list(range(N_FOLDS))
            for fold in want:
                fp = partial_path(args.branch, fold, multi_view)
                if os.path.isfile(fp):
                    logger.info(f"fold {fold} partial exists, skipped: {fp}")
                    continue
                (model, mean, scale, all_cols, sel_cols,
                 ckpt_path) = load_mlp_fold_model(fold, ckpt_root)
                # leakage-free transform: full column set -> standardize -> selection
                X_full = feat.loc[df["anon_id"], all_cols].to_numpy(
                    dtype=np.float64)
                X_std = (X_full - mean) / scale
                sel_idx = [all_cols.index(c) for c in sel_cols]
                X = X_std[:, sel_idx].astype(np.float32)
                logger.info(f"fold {fold}: inference over {len(df)} cases "
                            f"(in_dim={len(sel_cols)}): {ckpt_path}")
                probs = predict_mlp_probs(model, X)
                pd.DataFrame({"anon_id": df["anon_id"],
                              f"prob_fold{fold}": probs}).to_csv(fp, index=False)
                logger.info(f"fold {fold} partial saved: {fp}")

    _, n_nan = merge_per_fold(args.branch, df, multi_view, logger)
    if n_nan:
        print("note: some folds are missing; rerun without --folds after all "
              "checkpoints are available")


if __name__ == "__main__":
    main()
