# -*- coding: utf-8 -*-
"""
2D CNN five-fold cross-validation training
===========================================
Trains the single-slice 2D branch on the 489-case training cohort with the
exact recipe used for the manuscript:

  ResNet2D (torchvision ResNet-18 backbone, ImageNet1K_V1 pretrained,
  dropout=0.5 head; the (1, 224, 224) single-channel ROI is repeated to 3
  channels by the dataset to match the ImageNet layout) | set_seed(42)
  AdamW(lr=1e-3, weight_decay=1e-4) | CosineAnnealingLR(T_max=60) | epochs=60
  batch_size=32 (physical batch; no gradient accumulation needed at 224x224)
  AMP | grad_clip=5.0 | BCEWithLogitsLoss | early stopping patience=15
  (monitored on cv_val AUC) | num_workers=4 (configs/training.yaml)
  optional MixUp (--mixup 0.2: linear mixing of images and labels within a
  batch, applied with 50% probability during training only; OFF by default,
  matching the reported models)
  Resume: a full checkpoint last.pth is written at the end of every epoch;
  --resume restores it (optimizer/scheduler/scaler/epoch/best_auc/bad_epochs);
  --max-seconds N saves at the end of the current epoch and exits gracefully.

Data:
  --splits   data/splits.csv (fold=K -> the case is in the cv_val of fold K)
  --roi-dir  roi_arrays/roi_2d/{anon_id}.npy, (1, 224, 224) float16 in [0, 1]

Per-fold outputs:
  results/checkpoints/cnn2d/foldK/best.pth      state_dict at best cv_val AUC
  results/checkpoints/cnn2d/foldK/last.pth      full resume checkpoint
  results/logs/cnn2d_foldK_log.csv              epoch/train_loss/val_auc/lr/epoch_sec

Usage:
  python scripts/train_2d.py                        # train all 5 folds in order
  python scripts/train_2d.py --fold 2               # train only fold 2
  python scripts/train_2d.py --resume               # resume each fold from last.pth
  python scripts/train_2d.py --max-seconds 3500 --resume   # time-boxed run
  python scripts/train_2d.py --mixup 0.2            # enable MixUp (not used in the paper models)
"""
import argparse
import csv
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.utils.helpers import (
    load_config, project_path, set_seed, get_device, save_checkpoint, load_checkpoint,
)
from src.utils.logger import get_logger

logger = get_logger("train_2d")

# ------------------------------------------------------------------ locked recipe constants
N_FOLDS = 5
EPOCHS = 60
BATCH_SIZE = 32           # physical batch (224x224 + AMP, safe on a 6 GB GPU)
LR = 1e-3
WEIGHT_DECAY = 1e-4
GRAD_CLIP = 5.0
PATIENCE = 15             # early stopping (epochs without cv_val AUC improvement)
VAL_BATCH_SIZE = 64       # validation has no gradients, can be larger
NUM_WORKERS = 4           # default DataLoader workers (configs/training.yaml overrides)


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


# ------------------------------------------------------------------ MixUp
def mixup_batch(x, y, alpha):
    """
    Image MixUp: random within-batch pairing, linear mixing of images and the
    same mixing ratio for labels. x: (B,3,H,W)  y: (B,) -> mixed (x, y).
    """
    lam = float(np.random.beta(alpha, alpha))
    idx = torch.randperm(x.size(0), device=x.device)
    return lam * x + (1.0 - lam) * x[idx], lam * y + (1.0 - lam) * y[idx]


# ------------------------------------------------------------------ train / validate
def train_one_epoch(model, loader, optimizer, scaler, criterion, device, mixup_alpha):
    """One epoch: AMP + grad_clip (BS=32, direct updates), returns the sample-mean loss."""
    model.train()
    optimizer.zero_grad(set_to_none=True)
    use_amp = device.type == "cuda"
    lsum, ns = 0.0, 0

    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        # MixUp: training only, applied with 50% probability
        if mixup_alpha > 0 and np.random.rand() < 0.5:
            x, y = mixup_batch(x, y, mixup_alpha)

        with torch.cuda.amp.autocast(enabled=use_amp):
            logits = model(x).squeeze(1)
            loss = criterion(logits, y)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)

        lsum += loss.item() * len(x)
        ns += len(x)
    return lsum / max(ns, 1)


def evaluate_auc(model, loader, device):
    """Validation forward -> sigmoid probabilities -> ROC AUC (nan on single-class)."""
    from sklearn.metrics import roc_auc_score
    model.eval()
    use_amp = device.type == "cuda"
    probs, gts = [], []
    with torch.no_grad():
        for x, y in loader:
            with torch.cuda.amp.autocast(enabled=use_amp):
                pv = torch.sigmoid(model(x.to(device, non_blocking=True)).squeeze(1))
            probs.append(pv.float().cpu().numpy())
            gts.append(y.numpy())
    y_true, y_prob = np.concatenate(gts), np.concatenate(probs)
    try:
        return float(roc_auc_score(y_true, y_prob))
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


# ------------------------------------------------------------------ single fold
def train_fold(fold, args, device, t0_global):
    """
    Train fold ``fold``.
    Returns (best_auc, time_up):
      best_auc -- best cv_val AUC of the fold; fatal failures raise
      time_up  -- whether the run ended early because --max-seconds was reached
    """
    from src.models.resnet2d import ResNet2D
    from src.data.dataset import Roi2DDataset

    set_seed(42)   # reset all random sources per fold: reproducible and independent folds

    data_dir = args.roi_dir
    num_workers = load_config("training").get("common", {}).get("num_workers",
                                                                NUM_WORKERS)

    tr_pids, tr_labels, va_pids, va_labels = load_fold_split(fold, args.splits)
    dl_tr = DataLoader(Roi2DDataset(tr_pids, tr_labels, data_dir, augment=True),
                       batch_size=BATCH_SIZE, shuffle=True, num_workers=num_workers,
                       pin_memory=(device.type == "cuda"))
    dl_va = DataLoader(Roi2DDataset(va_pids, va_labels, data_dir, augment=False),
                       batch_size=VAL_BATCH_SIZE, shuffle=False, num_workers=num_workers,
                       pin_memory=(device.type == "cuda"))

    # pretrained=True: load the ImageNet1K_V1 backbone (automatic fallback to
    # random init when offline); the dataset repeats the input to 3 channels,
    # so in_channels=3 and the pretrained conv1 transfers in full
    model = ResNet2D(num_classes=1, in_channels=3, dropout=0.5,
                     pretrained=True).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    criterion = nn.BCEWithLogitsLoss()
    scaler = torch.cuda.amp.GradScaler(enabled=(device.type == "cuda"))

    ckpt_dir = project_path("results", "checkpoints", "cnn2d", f"fold{fold}")
    best_path = os.path.join(ckpt_dir, "best.pth")
    last_path = os.path.join(ckpt_dir, "last.pth")
    log_path = os.path.join(project_path("results", "logs"),
                            f"cnn2d_fold{fold}_log.csv")

    # ---------------- resume ----------------
    start_ep, best_auc, best_ep, bad = 0, 0.0, -1, 0
    if args.resume and os.path.isfile(last_path):
        c = load_checkpoint(last_path, map_location=device)
        model.load_state_dict(c["model"])
        optimizer.load_state_dict(c["optimizer"])
        scheduler.load_state_dict(c["scheduler"])
        scaler.load_state_dict(c["scaler"])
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

    logger.info(f"[fold {fold}] training: epochs={EPOCHS} BS={BATCH_SIZE} "
                f"lr={LR} wd={WEIGHT_DECAY} patience={PATIENCE} "
                f"mixup={args.mixup if args.mixup > 0 else 'off'} | data={data_dir}")

    # ---------------- epoch loop ----------------
    for ep in range(start_ep, EPOCHS):
        te = time.time()
        train_loss = train_one_epoch(model, dl_tr, optimizer, scaler, criterion,
                                     device, args.mixup)
        scheduler.step()
        val_auc = evaluate_auc(model, dl_va, device)
        ep_sec = time.time() - te
        lr_now = scheduler.get_last_lr()[0]

        append_epoch_log(log_path, ep, train_loss, val_auc, lr_now, ep_sec)
        logger.info(f"[fold {fold}] ep {ep:3d}/{EPOCHS - 1} "
                    f"loss {train_loss:.4f} | val_auc {val_auc:.4f} | "
                    f"lr {lr_now:.2e} | {ep_sec:.1f}s")

        if not np.isnan(val_auc) and val_auc > best_auc:
            best_auc, best_ep, bad = val_auc, ep, 0
            save_checkpoint(model.state_dict(), best_path)
            logger.info(f"  * fold {fold} new best AUC={best_auc:.4f} -> best.pth")
        else:
            bad += 1

        # full checkpoint at the end of every epoch (crash/chunk-resume safe)
        save_checkpoint({"model": model.state_dict(),
                         "optimizer": optimizer.state_dict(),
                         "scheduler": scheduler.state_dict(),
                         "scaler": scaler.state_dict(),
                         "epoch": ep, "best_auc": best_auc,
                         "best_epoch": best_ep, "bad_epochs": bad}, last_path)

        if bad >= PATIENCE:
            logger.info(f"[fold {fold}] early stopping (patience={PATIENCE})")
            break
        if args.max_seconds and (time.time() - t0_global) >= args.max_seconds:
            logger.info(f"[fold {fold}] reached --max-seconds={args.max_seconds} budget; "
                        f"checkpoint saved at end of epoch {ep}; resume with --resume")
            return best_auc, True

    logger.info(f"[fold {fold} done] best cv_val AUC = {best_auc:.4f} (epoch {best_ep})")
    print(f">>> Fold {fold} best cv_val AUC = {best_auc:.4f}")
    return best_auc, False


# ------------------------------------------------------------------ entry
def parse_args():
    ap = argparse.ArgumentParser(
        description="2D CNN five-fold cross-validation training "
                    "(ResNet-18 + ImageNet pretraining, single channel repeated to 3)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--splits", default=project_path("data", "splits.csv"),
                    help="splits CSV (anon_id, group, cohort, fold, label)")
    ap.add_argument("--roi-dir", default=project_path("roi_arrays", "roi_2d"),
                    help="directory of 2D ROI arrays {anon_id}.npy")
    ap.add_argument("--fold", type=int, default=None, choices=range(N_FOLDS),
                    metavar="K", help="train only fold K (0-4); default trains all 5 folds")
    ap.add_argument("--resume", action="store_true",
                    help="resume each fold from results/checkpoints/cnn2d/foldK/last.pth")
    ap.add_argument("--max-seconds", type=int, default=None,
                    help="total time budget (seconds): save and exit gracefully on expiry")
    ap.add_argument("--mixup", type=float, default=0.0, metavar="ALPHA",
                    help="MixUp strength (e.g. 0.2); 0 disables (default, as reported). "
                         "Training only, applied with 50%% probability")
    return ap.parse_args()


def main():
    args = parse_args()
    if args.mixup < 0:
        raise ValueError("--mixup must be >= 0")
    set_seed(42)
    device = get_device()

    folds = [args.fold] if args.fold is not None else list(range(N_FOLDS))
    logger.info(f"5-fold CV training started (2D CNN): folds={folds} mixup={args.mixup} "
                f"resume={args.resume} max_seconds={args.max_seconds}")

    t0 = time.time()
    results = {}
    for k in folds:
        best_auc, time_up = train_fold(k, args, device, t0)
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
