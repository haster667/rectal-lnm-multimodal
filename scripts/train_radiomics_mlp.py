# -*- coding: utf-8 -*-
"""
Radiomics MLP five-fold cross-validation training (CPU)
========================================================
Trains the radiomics branch on the 489-case training cohort with the exact
recipe used for the manuscript:

  set_seed(42) | Adam(lr=1e-3, weight_decay=1e-4) | batch_size=32 |
  BCEWithLogitsLoss | epochs<=300 | early stopping patience=30 (monitored on
  cv_val AUC) | StandardScaler fitted on cv_train only |
  RadMLP(hidden=(64,32), dropout=0.3, num_classes=1) | CPU only.

LASSO feature pre-selection (per fold, on the scaled cv_train matrix only):
  LogisticRegressionCV(penalty='l1', solver='saga', Cs=np.logspace(-3, 1, 25),
  cv=5, scoring='roc_auc', max_iter=20000, random_state=42, n_jobs=-1)
  Features with a non-zero coefficient at the best C are kept; if none
  survive, the 10 features with the largest |coef| are used as a fallback
  (a warning is logged). The per-fold selection is written to
  results/logs/radmlp_foldK_selected_features.json and reused on --resume.

Checkpoint convention (consumed by scripts/predict_per_fold.py):
  feature_cols      = selected input columns of the fold (list[str])
  all_feature_cols  = full 107-column order of the feature table (list[str])
  scaler_mean/scale = StandardScaler parameters (107-dim, aligned with
                      all_feature_cols; fitted on the full 107-column cv_train)
  Inference: take the 107 columns in all_feature_cols order ->
  (X - mean) / scale -> keep feature_cols -> RadMLP(in_dim=len(feature_cols)).
  best.pth additionally stores lasso_C for traceability.

Data:
  --splits    data/splits.csv (fold=K -> the case is in the cv_val of fold K)
  --features  data/radiomics_features.csv (anon_id + 107 IBSI features)

Usage:
  python scripts/train_radiomics_mlp.py --dry-run   # wiring check + fold-0 LASSO smoke
  python scripts/train_radiomics_mlp.py             # train all 5 folds in order
  python scripts/train_radiomics_mlp.py --fold 2    # train only fold 2
  python scripts/train_radiomics_mlp.py --resume    # resume each fold from last.pth
  python scripts/train_radiomics_mlp.py --max-seconds 280 --resume
"""
import argparse
import csv
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegressionCV
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.utils.helpers import project_path, set_seed, save_checkpoint, load_checkpoint
from src.utils.logger import get_logger

logger = get_logger("train_radiomics_mlp")

# ------------------------------------------------------------------ locked recipe constants
N_FOLDS = 5
EPOCHS = 300              # upper bound; early stopping usually fires much earlier
BATCH_SIZE = 32
LR = 1e-3
WEIGHT_DECAY = 1e-4
PATIENCE = 30             # early stopping (epochs without cv_val AUC improvement)
IN_DIM_FULL = 107         # full feature dimension (before LASSO)
HIDDEN = (64, 32)
DROPOUT = 0.3
DEVICE = torch.device("cpu")   # this branch is CPU-only by design

# LASSO selection recipe (fixed)
LASSO_CS = np.logspace(-3, 1, 25)
LASSO_CV = 5
LASSO_MAX_ITER = 20000
LASSO_FALLBACK_TOPK = 10  # fallback: top-10 by |coef| when no feature survives


# ------------------------------------------------------------------ data
def load_fold_split(fold, splits_path):
    """
    Read splits.csv (anon_id, group, cohort, fold, label) and derive the
    cv_train / cv_val case ids of fold ``fold``. Labels come from the same file.
    Returns (tr_pids, tr_labels, va_pids, va_labels).
    """
    df = pd.read_csv(splits_path, dtype={"anon_id": str})
    tr_df = df[df["group"] == "train"].copy()
    tr_df["fold"] = tr_df["fold"].astype(int)
    va = tr_df[tr_df["fold"] == fold]
    tr = tr_df[tr_df["fold"] != fold]
    assert len(tr) > 0 and len(va) > 0, f"fold {fold} split is empty; check splits.csv"

    tr_pids, va_pids = tr["anon_id"].tolist(), va["anon_id"].tolist()
    tr_labels = tr["label"].astype(int).tolist()
    va_labels = va["label"].astype(int).tolist()
    logger.info(f"[fold {fold}] cv_train {len(tr_pids)} cases "
                f"(positive {sum(tr_labels)}) | cv_val {len(va_pids)} cases "
                f"(positive {sum(va_labels)})")
    return tr_pids, tr_labels, va_pids, va_labels


def load_feature_frame(features_path):
    """
    Read the radiomics feature table.
    Returns (feat_df, feature_cols):
      feat_df      -- DataFrame indexed by anon_id (str), 107 feature columns only
      feature_cols -- full 107-column order (list[str]), frozen into checkpoints
                      so inference aligns exactly
    """
    df = pd.read_csv(features_path, dtype={"anon_id": str})
    feature_cols = [c for c in df.columns if c != "anon_id"]
    assert len(feature_cols) == IN_DIM_FULL, \
        f"feature dimension {len(feature_cols)} != {IN_DIM_FULL}; check radiomics_features.csv"
    assert not df[feature_cols].isna().any().any(), "feature table contains NaN"
    feat_df = df.set_index("anon_id")[feature_cols]
    dup = int(feat_df.index.duplicated().sum())
    assert dup == 0, f"feature table has {dup} duplicated anon_id"
    return feat_df, feature_cols


def fetch_xy(feat_df, pids, labels):
    """Fetch the feature matrix in ``pids`` order; returns (X float64, y float32)."""
    missing = [p for p in pids if p not in feat_df.index]
    assert not missing, f"anon_id missing from radiomics_features.csv: {missing[:5]}"
    X = feat_df.loc[pids].to_numpy(dtype=np.float64)
    y = np.asarray(labels, dtype=np.float32)
    return X, y


# ------------------------------------------------------------------ LASSO selection
def lasso_select_features(fold, X_tr_s, y_tr, all_feature_cols):
    """
    LASSO selection (LogisticRegressionCV L1/saga) on the scaled cv_train
    matrix (X_tr_s, 107-dim). If the per-fold JSON already exists it is read
    directly (keeps the feature set identical across --resume); otherwise the
    selection is computed and persisted.
    Returns (selected_cols, best_C, coef_dict).
    """
    json_path = os.path.join(project_path("results", "logs"),
                             f"radmlp_fold{fold}_selected_features.json")
    if os.path.isfile(json_path):
        with open(json_path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        selected = payload["selected_features"]
        logger.info(f"[fold {fold}] loaded persisted LASSO selection "
                    f"({len(selected)} features, C={payload['best_C']:.6g}): {json_path}")
        return selected, float(payload["best_C"]), payload["coefficients"]

    logger.info(f"[fold {fold}] LASSO selection: LogisticRegressionCV(L1/saga, "
                f"Cs=25, cv={LASSO_CV}, scoring=roc_auc) on "
                f"{X_tr_s.shape[0]}x{X_tr_s.shape[1]} cv_train ...")
    t0 = time.time()
    clf = LogisticRegressionCV(penalty="l1", solver="saga", Cs=LASSO_CS,
                               cv=LASSO_CV, scoring="roc_auc",
                               max_iter=LASSO_MAX_ITER,
                               random_state=42, n_jobs=-1)
    clf.fit(X_tr_s, y_tr.astype(int))
    best_C = float(clf.C_[0])
    coef = clf.coef_.ravel().astype(float)
    coef_dict = {c: float(v) for c, v in zip(all_feature_cols, coef)}

    # selected = non-zero coefficient at best C, keeping the original column order
    selected = [c for c, v in zip(all_feature_cols, coef) if v != 0.0]
    fallback = False
    if len(selected) == 0:
        top_idx = np.argsort(-np.abs(coef))[:LASSO_FALLBACK_TOPK]
        selected = [all_feature_cols[i] for i in sorted(top_idx)]
        fallback = True
        logger.warning(f"[fold {fold}] all coefficients are zero at best C={best_C:.6g}; "
                       f"falling back to the {LASSO_FALLBACK_TOPK} largest |coef| features")
    sec = time.time() - t0
    logger.info(f"[fold {fold}] LASSO done ({sec:.1f}s): best C={best_C:.6g} | "
                f"selected {len(selected)}/{len(all_feature_cols)} features"
                f"{' (fallback)' if fallback else ''}")
    logger.info(f"[fold {fold}] selected features: {selected}")

    os.makedirs(os.path.dirname(json_path), exist_ok=True)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump({"fold": fold, "best_C": best_C, "n_selected": len(selected),
                   "fallback_top10": fallback,
                   "selected_features": selected,
                   "coefficients": coef_dict},
                  f, ensure_ascii=False, indent=2)
    logger.info(f"[fold {fold}] selection persisted: {json_path}")
    return selected, best_C, coef_dict


# ------------------------------------------------------------------ train / validate
def train_one_epoch(model, loader, optimizer, criterion):
    """One epoch (CPU, full precision); returns the sample-mean loss."""
    model.train()
    lsum, ns = 0.0, 0
    for x, y in loader:
        logits = model(x).squeeze(1)
        loss = criterion(logits, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        lsum += loss.item() * len(x)
        ns += len(x)
    return lsum / max(ns, 1)


def evaluate_auc(model, X, y):
    """Validation forward -> sigmoid probabilities -> ROC AUC (nan on single-class)."""
    from sklearn.metrics import roc_auc_score
    model.eval()
    with torch.no_grad():
        prob = torch.sigmoid(model(X).squeeze(1)).cpu().numpy()
    try:
        return float(roc_auc_score(y, prob))
    except ValueError as e:      # e.g. validation subset reduced to a single class
        logger.warning(f"AUC computation failed (recorded as nan, no best-save): {e}")
        return float("nan")


def append_epoch_log(log_path, epoch, train_loss, val_auc, lr, epoch_sec):
    """Append one epoch row to the CSV log (header written on first call)."""
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    write_header = not os.path.isfile(log_path)
    with open(log_path, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if write_header:
            w.writerow(["epoch", "train_loss", "val_auc", "lr", "epoch_sec"])
        w.writerow([epoch, f"{train_loss:.6f}",
                    f"{val_auc:.6f}" if not np.isnan(val_auc) else "nan",
                    f"{lr:.3e}", f"{epoch_sec:.1f}"])


def scaler_payload(scaler):
    """StandardScaler -> JSON-friendly checkpoint fields (full 107-dim lists)."""
    return {"scaler_mean": scaler.mean_.astype(float).tolist(),
            "scaler_scale": scaler.scale_.astype(float).tolist()}


# ------------------------------------------------------------------ dry-run (wiring check only)
def dry_run(args):
    """Load all 5 fold splits and the feature table, verify alignment, and run
    a fold-0 LASSO smoke test; no model is built and no training happens."""
    feat_df, feature_cols = load_feature_frame(args.features)
    print(f"[dry-run] feature table OK: {feat_df.shape[0]} cases x "
          f"{feat_df.shape[1]} dims (0 NaN / unique ids)")
    for k in range(N_FOLDS):
        tr_pids, tr_labels, va_pids, va_labels = load_fold_split(k, args.splits)
        X_tr, y_tr = fetch_xy(feat_df, tr_pids, tr_labels)
        X_va, y_va = fetch_xy(feat_df, va_pids, va_labels)
        scaler = StandardScaler().fit(X_tr)     # fit only, to validate the data flow
        _ = scaler.transform(X_va)
        print(f"[dry-run] fold {k}: X_tr={X_tr.shape} positive {int(y_tr.sum())} | "
              f"X_va={X_va.shape} positive {int(y_va.sum())} | scaler fit OK")
    # fold-0 LASSO smoke (the persisted JSON is reused by the real training run)
    tr_pids, tr_labels, _, _ = load_fold_split(0, args.splits)
    X_tr, y_tr = fetch_xy(feat_df, tr_pids, tr_labels)
    X_tr_s = StandardScaler().fit(X_tr).transform(X_tr)
    selected, best_C, _ = lasso_select_features(0, X_tr_s, y_tr, feature_cols)
    print(f"[dry-run] fold 0 LASSO smoke OK: best C={best_C:.6g}, "
          f"{len(selected)} features selected (persisted, reused at training time)")
    print("[dry-run] all data wiring passed; no model built, no training performed.")


# ------------------------------------------------------------------ single fold
def train_fold(fold, args, t0_global):
    """
    Train fold ``fold``.
    Returns (best_auc, time_up):
      best_auc -- best cv_val AUC of the fold
      time_up  -- whether the run ended early because --max-seconds was reached
    """
    from src.models.mlp import RadMLP

    set_seed(42)   # reset all random sources per fold: reproducible and independent folds

    tr_pids, tr_labels, va_pids, va_labels = load_fold_split(fold, args.splits)
    feat_df, all_feature_cols = load_feature_frame(args.features)
    X_tr, y_tr = fetch_xy(feat_df, tr_pids, tr_labels)
    X_va, y_va = fetch_xy(feat_df, va_pids, va_labels)

    # StandardScaler fitted on cv_train only (no leakage), then applied to cv_val
    scaler = StandardScaler().fit(X_tr)
    X_tr_full = scaler.transform(X_tr)
    X_va_full = scaler.transform(X_va)

    # LASSO selection on the scaled cv_train only (never touches cv_val)
    selected_cols, best_C, _ = lasso_select_features(fold, X_tr_full, y_tr,
                                                     all_feature_cols)
    sel_idx = [all_feature_cols.index(c) for c in selected_cols]
    in_dim = len(selected_cols)

    X_tr_s = X_tr_full[:, sel_idx].astype(np.float32)
    X_va_s = X_va_full[:, sel_idx].astype(np.float32)

    dl_tr = DataLoader(
        TensorDataset(torch.from_numpy(X_tr_s), torch.from_numpy(y_tr)),
        batch_size=BATCH_SIZE, shuffle=True)
    X_va_t = torch.from_numpy(X_va_s)   # single full-matrix forward is enough

    model = RadMLP(in_dim=in_dim, hidden=HIDDEN, dropout=DROPOUT,
                   num_classes=1).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR,
                                 weight_decay=WEIGHT_DECAY)
    criterion = nn.BCEWithLogitsLoss()

    ckpt_dir = project_path("results", "checkpoints", "radmlp", f"fold{fold}")
    best_path = os.path.join(ckpt_dir, "best.pth")
    last_path = os.path.join(ckpt_dir, "last.pth")
    log_path = os.path.join(project_path("results", "logs"),
                            f"radmlp_fold{fold}_log.csv")

    # shared checkpoint fields: scaler covers the full 107 dims; feature_cols is the selection
    def ckpt_common(ep):
        return {**scaler_payload(scaler),
                "all_feature_cols": all_feature_cols,   # full 107-column order
                "feature_cols": selected_cols,          # selected columns of this fold
                "lasso_C": best_C,
                "epoch": ep}

    # ---------------- resume ----------------
    start_ep, best_auc, best_ep, bad = 0, 0.0, -1, 0
    if args.resume and os.path.isfile(last_path):
        c = load_checkpoint(last_path, map_location=DEVICE)
        assert list(c["feature_cols"]) == selected_cols, \
            f"fold {fold}: checkpoint feature_cols differ from this run's LASSO selection"
        model.load_state_dict(c["model"])
        optimizer.load_state_dict(c["optimizer"])
        start_ep = c["epoch"] + 1
        best_auc = c["best_auc"]
        best_ep = c.get("best_epoch", -1)
        bad = c["bad_epochs"]
        logger.info(f"[fold {fold}] resuming from last.pth: epoch {start_ep}, "
                    f"best_auc={best_auc:.4f}, bad_epochs={bad}")
    elif args.resume:
        logger.info(f"[fold {fold}] --resume but no last.pth; starting from scratch")

    if start_ep >= EPOCHS:
        logger.info(f"[fold {fold}] all {EPOCHS} epochs done (best={best_auc:.4f}), skipped")
        print(f">>> Fold {fold} best cv_val AUC = {best_auc:.4f} (completed earlier)")
        return best_auc, False

    logger.info(f"[fold {fold}] training: in_dim={in_dim} (LASSO selection) "
                f"epochs<={EPOCHS} BS={BATCH_SIZE} lr={LR} wd={WEIGHT_DECAY} "
                f"patience={PATIENCE} device=cpu")

    # ---------------- epoch loop ----------------
    for ep in range(start_ep, EPOCHS):
        te = time.time()
        train_loss = train_one_epoch(model, dl_tr, optimizer, criterion)
        val_auc = evaluate_auc(model, X_va_t, y_va)
        ep_sec = time.time() - te

        append_epoch_log(log_path, ep, train_loss, val_auc, LR, ep_sec)
        logger.info(f"[fold {fold}] ep {ep:3d}/{EPOCHS - 1} "
                    f"loss {train_loss:.4f} | val_auc {val_auc:.4f} | {ep_sec:.1f}s")

        if not np.isnan(val_auc) and val_auc > best_auc:
            best_auc, best_ep, bad = val_auc, ep, 0
            # best.pth freezes the scaler (full 107-dim) and the selected columns
            # for leakage-free inference by predict_per_fold.py
            save_checkpoint({"model": model.state_dict(),
                             **ckpt_common(ep), "val_auc": val_auc}, best_path)
            logger.info(f"  * fold {fold} new best AUC={best_auc:.4f} -> best.pth")
        else:
            bad += 1

        # full checkpoint at the end of every epoch (crash/chunk-resume safe)
        save_checkpoint({"model": model.state_dict(),
                         "optimizer": optimizer.state_dict(),
                         **ckpt_common(ep), "best_auc": best_auc,
                         "best_epoch": best_ep, "bad_epochs": bad}, last_path)

        if bad >= PATIENCE:
            logger.info(f"[fold {fold}] early stopping (patience={PATIENCE})")
            break
        if args.max_seconds and (time.time() - t0_global) >= args.max_seconds:
            logger.info(f"[fold {fold}] reached --max-seconds={args.max_seconds} budget; "
                        f"checkpoint saved at end of epoch {ep}; resume with --resume")
            return best_auc, True

    logger.info(f"[fold {fold} done] best cv_val AUC = {best_auc:.4f} (epoch {best_ep})")
    print(f">>> Fold {fold} best cv_val AUC = {best_auc:.4f} "
          f"(LASSO selected {in_dim} dims, C={best_C:.6g})")
    return best_auc, False


# ------------------------------------------------------------------ entry
def parse_args():
    ap = argparse.ArgumentParser(
        description="Radiomics MLP five-fold cross-validation training "
                    "(LASSO selection + RadMLP, CPU)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--splits", default=project_path("data", "splits.csv"),
                    help="splits CSV (anon_id, group, cohort, fold, label)")
    ap.add_argument("--features", default=project_path("data", "radiomics_features.csv"),
                    help="radiomics feature CSV (anon_id + 107 IBSI features)")
    ap.add_argument("--fold", type=int, default=None, choices=range(N_FOLDS),
                    metavar="K", help="train only fold K (0-4); default trains all 5 folds")
    ap.add_argument("--resume", action="store_true",
                    help="resume each fold from results/checkpoints/radmlp/foldK/last.pth")
    ap.add_argument("--max-seconds", type=int, default=None,
                    help="total time budget (seconds): save and exit gracefully on expiry")
    ap.add_argument("--dry-run", action="store_true",
                    help="wiring check only (splits/features/scaler/fold-0 LASSO smoke); "
                         "no model is built and no training happens")
    return ap.parse_args()


def main():
    args = parse_args()
    set_seed(42)
    logger.info("device=cpu (the radiomics MLP is tiny; CPU-only by design)")

    if args.dry_run:
        dry_run(args)
        return

    folds = [args.fold] if args.fold is not None else list(range(N_FOLDS))
    logger.info(f"5-fold CV training started (radiomics MLP, LASSO): folds={folds} "
                f"resume={args.resume} max_seconds={args.max_seconds}")

    t0 = time.time()
    results = {}
    for k in folds:
        best_auc, time_up = train_fold(k, args, t0)
        results[k] = best_auc
        if time_up:
            logger.info("time budget exhausted; stopping; all trained folds are saved")
            break

    if len(results) > 1:
        aucs = list(results.values())
        detail = " | ".join(f"fold{k}: {a:.4f}" for k, a in sorted(results.items()))
        logger.info(f"[5-fold summary] {detail} | mean={np.mean(aucs):.4f} ± {np.std(aucs):.4f}")
        print(f">>> 5-fold summary mean AUC = {np.mean(aucs):.4f} ± {np.std(aucs):.4f}")


if __name__ == "__main__":
    main()
