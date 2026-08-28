# -*- coding: utf-8 -*-
"""
3D CNN (z-scored volumes) five-fold cross-validation training
==============================================================
Trains the 3D ResNet-50 branch on the 489-case training cohort with the exact
locked recipe used for the manuscript:

  LegacyResNet3D50 (BatchNorm, trained from scratch, dropout=0.5) | set_seed(42)
  Adam(lr=1e-3, weight_decay=1e-5) | BCEWithLogitsLoss | batch_size=8
  (automatic halving on OOM, training floor 2 / validation floor 1, restored
  from the checkpoint on resume)
  full fp32: no AMP, no gradient clipping | training batches of size 1 skipped
  ReduceLROnPlateau(mode='max', patience=10, factor=0.5) monitoring cv_val AUC
  EMA(decay=0.999): validation / best-model / scheduler / early stopping all
  use the EMA weights; best.pth stores the bare EMA state_dict (so the
  prediction script needs no changes); 150 epochs + early stopping patience 40
  Augmentation: as implemented in Roi3DZSDataset._augment (rotation /
  translation / scaling always applied, mirroring p=0.5, elastic deformation /
  gamma / brightness / contrast p=0.3, clip [-10, 10])

Data:
  --splits   data/splits.csv (anon_id, group, cohort, fold, label); the 489
             train rows carry fold 0-4 (fold=K means the case is in the
             cv_val of fold K, the remaining train cases form cv_train);
             ~98 cv_val cases per fold.
  --roi-dir  roi_arrays/roi_3d/{anon_id}.npy, (1, 96, 96, 96) float32.

Per-fold outputs:
  results/checkpoints/cnn3d/foldK/best.pth   bare EMA state_dict at best cv_val AUC
  results/checkpoints/cnn3d/foldK/last.pth   full resume checkpoint (training
                                             weights + EMA + optimizer/scheduler + batch size)
  results/checkpoints/cnn3d/foldK/done.flag  completion marker (skipped on --resume)
  results/logs/cnn3d_foldK_log.csv           epoch/train_loss/val_auc(EMA)/lr/epoch_sec
  results/logs/cnn3d_progress.json           per-fold progress (for chunked runs)

Usage:
  python scripts/train_3d.py                          # train all 5 folds in order
  python scripts/train_3d.py --fold 2                 # train only fold 2
  python scripts/train_3d.py --resume                 # resume each fold from last.pth
  python scripts/train_3d.py --resume --max-seconds 270   # time-boxed chunked run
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
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.utils.helpers import (
    load_config, project_path, set_seed, get_device, save_checkpoint, load_checkpoint,
)
from src.utils.logger import get_logger

logger = get_logger("train_3d")

# ------------------------------------------------- locked recipe constants
N_FOLDS = 5
EPOCHS = 150            # default of --epochs
BATCH_SIZE = 8
MIN_BATCH_SIZE = 2      # OOM halving floor (BatchNorm needs >= 2)
LR = 1e-3
WEIGHT_DECAY = 1e-5
PATIENCE = 40           # early stopping patience (default of --patience)
VAL_BATCH_SIZE = 8
PLATEAU_PATIENCE = 10   # ReduceLROnPlateau patience
PLATEAU_FACTOR = 0.5    # ReduceLROnPlateau factor
EMA_DECAY = 0.999       # EMA decay (default of --ema-decay)
DEFAULT_DATA_DIR = project_path("roi_arrays", "roi_3d")

CKPT_ROOT = project_path("results", "checkpoints", "cnn3d")
LOG_DIR = project_path("results", "logs")
PROGRESS_JSON = os.path.join(LOG_DIR, "cnn3d_progress.json")


# ------------------------------------------------------------------ EMA
class ModelEMA:
    """Exponential moving average of the model weights."""

    def __init__(self, model, decay):
        self.decay = float(decay)
        self._backup = None
        self.reset(model)

    @torch.no_grad()
    def reset(self, model):
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model):
        d = self.decay
        for k, v in model.state_dict().items():
            s = self.shadow[k]
            if v.is_floating_point():
                s.mul_(d).add_(v, alpha=1.0 - d)
            else:                       # counters like num_batches_tracked: copy
                s.copy_(v)

    @torch.no_grad()
    def swap_in(self, model):
        assert self._backup is None, "EMA already swapped in; nested swap_in is forbidden"
        self._backup = {k: v.detach().clone() for k, v in model.state_dict().items()}
        model.load_state_dict(self.shadow, strict=True)

    @torch.no_grad()
    def swap_out(self, model):
        assert self._backup is not None, "cannot swap_out without swap_in"
        model.load_state_dict(self._backup, strict=True)
        self._backup = None

    def state_dict(self):
        return {"decay": self.decay, "shadow": self.shadow}

    def load_state_dict(self, state):
        self.shadow = {k: v.detach().clone() for k, v in state["shadow"].items()}

    def shadow_state_dict(self):
        return {k: v for k, v in self.shadow.items()}


# ------------------------------------------------------------------ data
def load_fold_split(fold, splits_path):
    """
    Read splits.csv (anon_id, group, cohort, fold, label) and derive the
    cv_train / cv_val case ids of fold ``fold`` (fold=K -> cv_val of fold K,
    the remaining train cases -> cv_train). Labels come from the same file.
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


def _is_oom(err):
    return isinstance(err, torch.cuda.OutOfMemoryError) or \
        "out of memory" in str(err).lower()


# ------------------------------------------------------------------ progress file
def _load_progress():
    if os.path.isfile(PROGRESS_JSON):
        try:
            with open(PROGRESS_JSON, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {}


def _save_progress(state):
    """state: {fold: {status, epoch, best_auc, best_epoch}}; refreshed each epoch."""
    os.makedirs(LOG_DIR, exist_ok=True)
    with open(PROGRESS_JSON, "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False, indent=1)


# ------------------------------------------------------------------ train / validate
def train_one_epoch(model, loader, optimizer, criterion, device, ema=None):
    """One epoch: full fp32, no gradient clipping, batch-size-1 batches skipped."""
    model.train()
    optimizer.zero_grad(set_to_none=True)
    lsum, ns, skipped = 0.0, 0, 0

    for x, y in loader:
        if x.size(0) == 1:                       # skip bs==1 (BatchNorm protection)
            skipped += 1
            continue
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        logits = model(x).squeeze(1)             # (B,)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()                         # no grad clip (locked recipe)
        if ema is not None:
            ema.update(model)

        lsum += loss.item() * len(x)
        ns += len(x)

    if skipped:
        logger.info(f"skipped {skipped} batch_size=1 batches (BatchNorm protection)")
    return lsum / max(ns, 1)


def evaluate_auc(model, loader, device):
    """Validation AUC computed with the EMA weights (callers swap EMA in)."""
    from sklearn.metrics import roc_auc_score
    model.eval()
    probs, gts = [], []
    with torch.no_grad():
        for x, y in loader:
            pv = torch.sigmoid(model(x.to(device, non_blocking=True)).squeeze(1))
            probs.append(pv.float().cpu().numpy())
            gts.append(y.numpy())
    y_true, y_prob = np.concatenate(gts), np.concatenate(probs)
    try:
        return float(roc_auc_score(y_true, y_prob))
    except ValueError as e:
        logger.warning(f"AUC computation failed (recorded as nan, no best-save): {e}")
        return float("nan")


def append_epoch_log(log_path, epoch, train_loss, val_auc, lr, epoch_sec):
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
def train_fold(fold, args, device, t0_global, progress):
    """Train fold ``fold``. Returns (best_auc, time_up)."""
    from src.models.cnn3d import LegacyResNet3D50
    from src.data.dataset import Roi3DZSNpyDataset as RoiDataset

    set_seed(42)   # reset all random sources per fold: reproducible and independent folds

    ckpt_dir = os.path.join(CKPT_ROOT, f"fold{fold}")
    best_path = os.path.join(ckpt_dir, "best.pth")
    last_path = os.path.join(ckpt_dir, "last.pth")
    done_path = os.path.join(ckpt_dir, "done.flag")
    log_path = os.path.join(LOG_DIR, f"cnn3d_fold{fold}_log.csv")

    # completed fold: skip on --resume chunked runs, do not re-train an epoch
    if args.resume and os.path.isfile(done_path):
        best_auc = progress.get(str(fold), {}).get("best_auc", float("nan"))
        logger.info(f"[fold {fold}] done.flag exists (best={best_auc}), skipped")
        print(f">>> Fold {fold} already done (done.flag), skipped")
        try:
            return float(best_auc), False
        except (TypeError, ValueError):
            return float("nan"), False

    data_dir = args.roi_dir
    num_workers = load_config("training").get("common", {}).get("num_workers", 4)

    tr_pids, tr_labels, va_pids, va_labels = load_fold_split(fold, args.splits)

    bs_state = {"train": BATCH_SIZE, "val": VAL_BATCH_SIZE}

    def build_loaders():
        dl_tr = DataLoader(RoiDataset(tr_pids, tr_labels, data_dir, augment=True),
                           batch_size=bs_state["train"], shuffle=True,
                           num_workers=num_workers,
                           pin_memory=(device.type == "cuda"))
        dl_va = DataLoader(RoiDataset(va_pids, va_labels, data_dir, augment=False),
                           batch_size=bs_state["val"], shuffle=False,
                           num_workers=num_workers,
                           pin_memory=(device.type == "cuda"))
        return dl_tr, dl_va

    dl_tr, dl_va = build_loaders()

    model = LegacyResNet3D50(num_classes=1, in_channels=1, dropout=0.5).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    logger.info(f"[fold {fold}] ResNet3D50 from scratch (BN) | params {n_params/1e6:.2f} M")

    ema = ModelEMA(model, args.ema_decay)

    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", patience=PLATEAU_PATIENCE, factor=PLATEAU_FACTOR)
    criterion = nn.BCEWithLogitsLoss()

    # ---------------- resume (training weights + full EMA state) ----------------
    start_ep, best_auc, best_ep, bad = 0, 0.0, -1, 0
    if args.resume and os.path.isfile(last_path):
        c = load_checkpoint(last_path, map_location=device)
        model.load_state_dict(c["model"])
        optimizer.load_state_dict(c["optimizer"])
        scheduler.load_state_dict(c["scheduler"])
        start_ep = c["epoch"] + 1
        best_auc = c["best_auc"]
        best_ep = c.get("best_epoch", -1)
        bad = c["bad_epochs"]
        bs_state["train"] = c.get("batch_size", bs_state["train"])
        bs_state["val"] = c.get("val_batch_size", bs_state["val"])
        dl_tr, dl_va = build_loaders()
        if "ema" in c and isinstance(c["ema"], dict) and "shadow" in c["ema"]:
            ema.load_state_dict(c["ema"])
            ckpt_decay = float(c["ema"].get("decay", args.ema_decay))
            if abs(ckpt_decay - args.ema_decay) > 1e-12:
                logger.info(f"[fold {fold}] checkpoint EMA decay={ckpt_decay} differs from "
                            f"--ema-decay={args.ema_decay}; continuing with the CLI value")
        else:
            ema.reset(model)
            logger.warning(f"[fold {fold}] last.pth has no EMA state (old-format "
                           f"checkpoint?); EMA re-initialized to the current weights")
        logger.info(f"[fold {fold}] resuming from last.pth: epoch {start_ep}, "
                    f"best_auc={best_auc:.4f}, bad_epochs={bad}, "
                    f"bs(train/val)={bs_state['train']}/{bs_state['val']}, "
                    f"ema_decay={args.ema_decay}")
    elif args.resume:
        logger.info(f"[fold {fold}] --resume but no last.pth; starting from scratch")

    progress[str(fold)] = {"status": f"training (from epoch {start_ep})",
                           "epoch": start_ep - 1,
                           "best_auc": round(float(best_auc), 4),
                           "best_epoch": best_ep}
    _save_progress(progress)

    if start_ep >= args.epochs:
        logger.info(f"[fold {fold}] all {args.epochs} epochs done (best={best_auc:.4f}), skipped")
        os.makedirs(ckpt_dir, exist_ok=True)
        with open(done_path, "w") as f:
            f.write(f"done best_auc={best_auc:.6f} best_epoch={best_ep}\n")
        progress[str(fold)] = {"status": "done", "epoch": args.epochs - 1,
                               "best_auc": round(float(best_auc), 4),
                               "best_epoch": best_ep}
        _save_progress(progress)
        print(f">>> Fold {fold} best cv_val AUC = {best_auc:.4f} (completed earlier)")
        return best_auc, False

    logger.info(f"[fold {fold}] training: epochs={args.epochs} BS={bs_state['train']} "
                f"lr={LR} wd={WEIGHT_DECAY} | Adam + ReduceLROnPlateau(max,"
                f"p{PLATEAU_PATIENCE},x{PLATEAU_FACTOR}) | full fp32, no AMP, no grad clip | "
                f"EMA(decay={args.ema_decay}); validation/best on EMA weights | "
                f"early stopping patience={args.patience} | data={data_dir}")

    # ---------------- epoch loop ----------------
    for ep in range(start_ep, args.epochs):
        te = time.time()

        while True:
            try:
                train_loss = train_one_epoch(model, dl_tr, optimizer, criterion,
                                             device, ema=ema)
                break
            except RuntimeError as e:
                if not _is_oom(e) or bs_state["train"] <= MIN_BATCH_SIZE:
                    raise
                bs_state["train"] = max(MIN_BATCH_SIZE, bs_state["train"] // 2)
                logger.warning(f"[fold {fold}] training OOM -> batch reduced to "
                               f"{bs_state['train']}; rebuilding DataLoader and retrying")
                optimizer.zero_grad(set_to_none=True)
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                dl_tr, dl_va = build_loaders()

        ema.swap_in(model)
        try:
            while True:
                try:
                    val_auc = evaluate_auc(model, dl_va, device)
                    break
                except RuntimeError as e:
                    if not _is_oom(e) or bs_state["val"] <= 1:
                        raise
                    bs_state["val"] = max(1, bs_state["val"] // 2)
                    logger.warning(f"[fold {fold}] validation OOM -> val batch reduced to "
                                   f"{bs_state['val']}; rebuilding DataLoader and retrying")
                    if device.type == "cuda":
                        torch.cuda.empty_cache()
                    dl_tr, dl_va = build_loaders()
        finally:
            ema.swap_out(model)

        scheduler.step(val_auc if not np.isnan(val_auc) else 0.0)
        ep_sec = time.time() - te
        lr_now = optimizer.param_groups[0]["lr"]

        append_epoch_log(log_path, ep, train_loss, val_auc, lr_now, ep_sec)
        logger.info(f"[fold {fold}] ep {ep:3d}/{args.epochs - 1} "
                    f"loss {train_loss:.4f} | val_auc {val_auc:.4f} (EMA) | "
                    f"lr {lr_now:.2e} | {ep_sec:.1f}s")

        if not np.isnan(val_auc) and val_auc > best_auc:
            best_auc, best_ep, bad = val_auc, ep, 0
            save_checkpoint(ema.shadow_state_dict(), best_path)
            logger.info(f"  * fold {fold} new best AUC={best_auc:.4f} (EMA) -> best.pth")
        else:
            bad += 1

        save_checkpoint({"model": model.state_dict(),
                         "ema": ema.state_dict(),
                         "optimizer": optimizer.state_dict(),
                         "scheduler": scheduler.state_dict(),
                         "epoch": ep, "best_auc": best_auc,
                         "best_epoch": best_ep, "bad_epochs": bad,
                         "batch_size": bs_state["train"],
                         "val_batch_size": bs_state["val"]}, last_path)

        progress[str(fold)] = {"status": "training",
                               "epoch": ep,
                               "best_auc": round(float(best_auc), 4),
                               "best_epoch": best_ep}
        _save_progress(progress)

        if bad >= args.patience:
            logger.info(f"[fold {fold}] early stopping (patience={args.patience})")
            break
        if args.max_seconds and (time.time() - t0_global) >= args.max_seconds:
            logger.info(f"[fold {fold}] reached --max-seconds={args.max_seconds} budget; "
                        f"checkpoint saved at end of epoch {ep}; resume with --resume")
            return best_auc, True

    # fold complete: write done.flag (early stop or all epochs done)
    os.makedirs(ckpt_dir, exist_ok=True)
    with open(done_path, "w") as f:
        f.write(f"done best_auc={best_auc:.6f} best_epoch={best_ep}\n")
    progress[str(fold)] = {"status": "done", "epoch": ep,
                           "best_auc": round(float(best_auc), 4),
                           "best_epoch": best_ep}
    _save_progress(progress)
    logger.info(f"[fold {fold} done] best cv_val AUC = {best_auc:.4f} (epoch {best_ep})")
    print(f">>> Fold {fold} best cv_val AUC = {best_auc:.4f}")
    return best_auc, False


# ------------------------------------------------------------------ entry
def parse_args():
    ap = argparse.ArgumentParser(
        description="3D CNN (z-scored volumes) five-fold CV training "
                    "(locked recipe: EMA, patience 40, 150 epochs)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--splits", default=project_path("data", "splits.csv"),
                    help="splits CSV (anon_id, group, cohort, fold, label)")
    ap.add_argument("--roi-dir", default=DEFAULT_DATA_DIR,
                    help="directory of 3D ROI arrays {anon_id}.npy")
    ap.add_argument("--fold", type=int, default=None, choices=range(N_FOLDS),
                    metavar="K", help="train only fold K (0-4); default trains all 5 folds")
    ap.add_argument("--resume", action="store_true",
                    help="resume each fold from results/checkpoints/cnn3d/foldK/last.pth "
                         "(training weights and EMA are restored; folds with done.flag are skipped)")
    ap.add_argument("--max-seconds", type=int, default=None,
                    help="total time budget (seconds): on expiry, save the checkpoint "
                         "at the end of the current epoch and exit gracefully")
    ap.add_argument("--ema-decay", type=float, default=EMA_DECAY,
                    help="EMA decay: ema <- d*ema + (1-d)*w after each optimizer.step()")
    ap.add_argument("--epochs", type=int, default=EPOCHS,
                    help="epoch cap (150 in the locked recipe)")
    ap.add_argument("--patience", type=int, default=PATIENCE,
                    help="early stopping patience: epochs without cv_val AUC (EMA) improvement")
    return ap.parse_args()


def main():
    args = parse_args()
    set_seed(42)
    device = get_device()

    folds = [args.fold] if args.fold is not None else list(range(N_FOLDS))
    logger.info(f"5-fold CV training started (3D z-score recipe: EMA d={args.ema_decay}, "
                f"patience={args.patience}, epochs={args.epochs}): folds={folds} "
                f"resume={args.resume} max_seconds={args.max_seconds}")

    progress = _load_progress()
    t0 = time.time()
    results = {}
    for k in folds:
        best_auc, time_up = train_fold(k, args, device, t0, progress)
        results[k] = best_auc
        if time_up:
            logger.info("time budget exhausted; stopping; all trained folds are saved")
            break

    if len(results) > 1:
        aucs = [a for a in results.values() if not np.isnan(a)]
        detail = " | ".join(f"fold{k}: {a:.4f}" for k, a in sorted(results.items()))
        logger.info(f"[folds trained this run] {detail}")
        print(f">>> Folds trained this run: {detail}")

    # full summary once all 5 folds are done
    done_all = all(os.path.isfile(os.path.join(CKPT_ROOT, f"fold{k}", "done.flag"))
                   for k in range(N_FOLDS))
    if done_all:
        aucs = [progress.get(str(k), {}).get("best_auc", float("nan")) for k in range(N_FOLDS)]
        detail = " | ".join(f"fold{k}: {a:.4f}" for k, a in enumerate(aucs))
        logger.info(f"[5-fold summary] {detail} | mean={np.mean(aucs):.4f} ± {np.std(aucs):.4f}")
        print(f">>> 5-fold summary mean AUC = {np.mean(aucs):.4f} ± {np.std(aucs):.4f}")
        print(">>> all folds done; run prediction: "
              "python scripts/predict_per_fold.py --branch 3d")


if __name__ == "__main__":
    main()
