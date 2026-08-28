# -*- coding: utf-8 -*-
"""
Per-fold CNN embedding extraction for the fusion experiments
=============================================================
For each image branch (3d / 2d / triplanar) and each fold K, the fold's
best.pth runs a single forward pass over all 958 cases (splits.csv row
order) and the post-global-pooling embedding is stored:

    results/embeddings/emb_{branch}_fold{K}.npy

    3d         (958, 2048)  hook on model.avgpool
    2d         (958, 512)   hook on model.backbone.avgpool
    triplanar  (958, 512)   hook on model.backbone.avgpool

Leakage-free usage in scripts/fusion_matrix.py: a train-cohort case that
served as cv_val of fold K uses the fold-K embedding (OOF convention,
identical to the branch probabilities); test cases use the five-fold mean
embedding (identical to prob_ensemble_mean).

Embeddings are single-view (no multi-view averaging), matching the fusion
experiments of the manuscript.

Already-written (branch, fold) files are skipped, so the script can be
re-run until all 15 files exist.

Usage:
  python scripts/extract_embeddings.py                # all branches, all folds
  python scripts/extract_embeddings.py --only 3d      # one branch only
  python scripts/extract_embeddings.py --only 2d,triplanar
"""
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.utils.helpers import (load_config, project_path, set_seed,
                               load_checkpoint)
from src.utils.logger import get_logger

logger = get_logger("extract_embeddings")

BRANCH_CFG = {
    "2d": {
        "roi": "roi_2d", "dataset": "Roi2DDataset", "ckpt": "cnn2d",
        "family": "2d", "bs": 32,
    },
    "triplanar": {
        "roi": "roi_triplanar", "dataset": "RoiTriplanarDataset",
        "ckpt": "triplanar", "family": "2d", "bs": 32,
    },
    "3d": {
        "roi": "roi_3d", "dataset": "Roi3DZSNpyDataset", "ckpt": "cnn3d",
        "family": "3d", "bs": 8,
    },
}


@torch.no_grad()
def embed_cnn(model, hook_module, loader, device, use_amp):
    """Forward pass capturing the hook module output (post global pooling);
    returns (N, D) float32."""
    feats = {}

    def hook(_m, _in, out):
        feats["x"] = out.detach()

    h = hook_module.register_forward_hook(hook)
    model.eval()
    embs = []
    for x, _ in loader:
        x = x.to(device, non_blocking=True)
        with torch.cuda.amp.autocast(enabled=use_amp):
            _ = model(x)
        embs.append(torch.flatten(feats["x"], 1).float().cpu().numpy())
    h.remove()
    return np.concatenate(embs, axis=0)


def load_branch_model(branch, ckpt_path, device):
    """Instantiate the branch model and load best.pth (tolerant unwrapping)."""
    if BRANCH_CFG[branch]["family"] == "3d":
        from src.models.cnn3d import LegacyResNet3D50
        model = LegacyResNet3D50(num_classes=1, in_channels=1, dropout=0.5)
    else:
        from src.models.resnet2d import ResNet2D
        model = ResNet2D(num_classes=1, in_channels=3, dropout=0.5,
                         pretrained=False)
    state = load_checkpoint(ckpt_path, map_location=device)
    if isinstance(state, dict):
        for key in ("state_dict", "model_state_dict", "model"):
            if key in state and isinstance(state[key], dict):
                state = state[key]
                break
    model.load_state_dict(state)
    return model.to(device)


def run_fold(branch, fold, pids, labels, device, num_workers, use_amp):
    cfg = BRANCH_CFG[branch]
    from src.data import dataset as _ds_mod
    DatasetCls = getattr(_ds_mod, cfg["dataset"])
    data_dir = project_path("roi_arrays", cfg["roi"])
    ckpt_path = project_path("results", "checkpoints", cfg["ckpt"],
                             f"fold{fold}", "best.pth")
    if not os.path.isfile(ckpt_path):
        raise RuntimeError(f"checkpoint missing: {ckpt_path} "
                           f"(train the {branch} branch first)")
    ds = DatasetCls(list(pids), list(labels), data_dir, augment=False)
    loader = DataLoader(ds, batch_size=cfg["bs"], shuffle=False,
                        num_workers=num_workers,
                        pin_memory=(device.type == "cuda"))
    model = load_branch_model(branch, ckpt_path, device)
    hook_module = model.avgpool if cfg["family"] == "3d" else model.backbone.avgpool
    emb = embed_cnn(model, hook_module, loader, device, use_amp)
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    assert emb.shape[0] == len(pids) and np.isfinite(emb).all()
    logger.info(f"[{branch}] fold {fold} embedding {emb.shape}")
    return emb


def main():
    ap = argparse.ArgumentParser(
        description="Per-fold CNN embedding extraction (958 cases, "
                    "splits.csv row order)")
    ap.add_argument("--only", type=str, default=None,
                    help="comma-separated branch subset, e.g. 3d or 2d,triplanar")
    ap.add_argument("--splits", default=project_path("data", "splits.csv"),
                    help="splits CSV (row order is the embedding row order)")
    ap.add_argument("--out-dir", default=project_path("results", "embeddings"),
                    help="output directory for emb_{branch}_fold{K}.npy")
    args = ap.parse_args()
    only = set(args.only.split(",")) if args.only else None

    os.makedirs(args.out_dir, exist_ok=True)
    set_seed(42)
    t0 = time.time()

    sk = pd.read_csv(args.splits, dtype={"anon_id": str})
    assert sk["anon_id"].is_unique, "splits.csv anon_id is not unique"
    pids = sk["anon_id"].tolist()
    labels = sk["label"].astype(int).tolist()
    np.save(os.path.join(args.out_dir, "skeleton_anon_ids.npy"),
            np.asarray(pids))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tcfg = load_config("training")
    num_workers = int(tcfg["common"].get("num_workers", 4))
    use_amp = bool(tcfg["common"].get("amp", True)) and device.type == "cuda"
    logger.info(f"device={device} | skeleton of {len(pids)} cases fixed")

    n_done = n_skip = 0
    for branch in ("2d", "triplanar", "3d"):
        if only is not None and branch not in only:
            continue
        for fold in range(5):
            path = os.path.join(args.out_dir, f"emb_{branch}_fold{fold}.npy")
            if os.path.isfile(path):
                n_skip += 1
                continue
            logger.info(f"embedding {branch} fold {fold} ({time.time()-t0:.1f}s)")
            np.save(path, run_fold(branch, fold, pids, labels, device,
                                   num_workers, use_amp))
            n_done += 1
            logger.info(f"[{branch}/fold{fold}] saved {path} "
                        f"({time.time()-t0:.1f}s)")

    print(f"[extract_embeddings] completed {n_done} (branch, fold) pairs, "
          f"skipped {n_skip} existing, {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
