# -*- coding: utf-8 -*-
"""
Fusion matrix: 31 branch combinations x 5 fusion methods = 155 models
======================================================================
Branches (5):
  3d         3D ResNet (whole-volume z-scored ROI)
  2d         2D ResNet (single axial slice)
  triplanar  triplanar 2D ResNet (axial/coronal/sagittal)
  radmlp     radiomics MLP (LASSO-selected IBSI features)
  clinpath   clinical MLP (13 prespecified preoperative fields, LASSO)

Fusion methods (5):
  late_mean   probability averaging (training-free)
  late_wauc   weighted averaging, w_b proportional to
              max(branch train OOF AUC - 0.5, 0), normalized
  late_stack  stacking: LogisticRegression(C=1) meta-learner; train metrics
              use nested 5-fold cross_val_predict (unbiased), test uses the
              meta-learner fitted on the full 489 train cases
  early       feature-level fusion: branch feature blocks concat ->
              StandardScaler (fitted on cv_train) -> LASSO
              (LogisticRegressionCV L1/saga, Cs=25, cv=5) -> RadMLP(64,32)
              branch blocks: clinpath = 13 raw fields; radmlp = 107 raw
              features; CNN = per-fold embeddings (train rows use their own
              fold's embedding = OOF; test rows use the five-fold mean),
              compressed per fold with StandardScaler+PCA(<=32) on cv_train
  inter       representation-level fusion: each branch block
              StandardScaler+PCA(<=16) (fitted on cv_train) -> concat (<=80
              dims) -> RadMLP(64,32) joint training (no feature selection)

Leakage-free conventions (identical to branch training):
  - branch probabilities: train rows = OOF of the case's own fold, test
    rows = five-fold ensemble mean (from results/preds/*_per_fold_preds.csv);
  - CNN embeddings: train rows = own fold, test rows = five-fold mean
    (from scripts/extract_embeddings.py);
  - every Scaler/PCA/LASSO is fitted on the current cv_train only;
  - MLP recipe identical to the branches: seed 42 / Adam(1e-3, 1e-4) /
    batch 32 / <=300 epochs / patience 30 on cv_val AUC / RadMLP(64,32)
    dropout 0.3 / CPU.

Inputs:
  data/splits.csv                                958-row skeleton
  results/preds/{branch}_per_fold_preds.csv      5 branch tables
  data/radiomics_features.csv                    107 IBSI features
  data/clinical_features.csv                     13 clinical fields
  results/embeddings/emb_{branch}_fold{K}.npy    CNN per-fold embeddings
                                                 (early/inter only)

Outputs (incremental, resume-safe):
  results/fusion/fusion_aucs.csv        one row per (combo, method), 6 AUCs
  results/fusion/fusion_probs_long.csv  model_id, anon_id, prob (958 rows/model)
  after all 155 models are done (or via --finalize):
  results/fusion/fusion_aucs_full_155.csv / .xlsx (sorted by ext_test desc)
  results/fusion/fusion_probs_long_155.csv

Usage:
  python scripts/fusion_matrix.py --dry-run          # wiring check only
  python scripts/fusion_matrix.py --max-seconds 280  # chunked, auto-resume
  python scripts/fusion_matrix.py                    # run everything
  python scripts/fusion_matrix.py --finalize         # full_155 summary only
"""
import argparse
import itertools
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_predict
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.utils.helpers import project_path, set_seed
from src.utils.logger import get_logger

logger = get_logger("fusion_matrix")

# ---------------------------------------------------------------- constants
BRANCHES = ["3d", "2d", "triplanar", "radmlp", "clinpath"]
CNN_BRANCHES = ["3d", "2d", "triplanar"]
METHODS = ["late_mean", "late_wauc", "late_stack", "early", "inter"]
N_FOLDS = 5
DEVICE = torch.device("cpu")

EPOCHS, BATCH_SIZE = 300, 32
LR, WEIGHT_DECAY, PATIENCE = 1e-3, 1e-4, 30
HIDDEN, DROPOUT = (64, 32), 0.3
LASSO_CS = np.logspace(-3, 1, 25)
PCA_EARLY, PCA_INTER = 32, 16
CLIN_COLS = ["age", "gender", "height", "weight", "bmi", "afp", "cea",
             "ca125", "ct_stage", "tumor_length", "differentiation",
             "distance_from_anal_verge", "gross_type"]

OUT_DIR = project_path("results", "fusion")
AUC_CSV = os.path.join(OUT_DIR, "fusion_aucs.csv")
PROBS_CSV = os.path.join(OUT_DIR, "fusion_probs_long.csv")
EMB_DIR = project_path("results", "embeddings")

FULL_AUC_CSV = os.path.join(OUT_DIR, "fusion_aucs_full_155.csv")
FULL_AUC_XLSX = os.path.join(OUT_DIR, "fusion_aucs_full_155.xlsx")
FULL_PROBS_CSV = os.path.join(OUT_DIR, "fusion_probs_long_155.csv")


# ---------------------------------------------------------------- data assembly
def load_skeleton(splits_path):
    sk = pd.read_csv(splits_path, dtype={"anon_id": str})
    assert sk["anon_id"].is_unique, "splits.csv anon_id is not unique"
    sk["label"] = sk["label"].astype(int)
    return sk


def assemble_branch_probs(sk, preds_dir):
    """
    Returns dict: branch -> 958-dim probability vector (skeleton row order;
    train rows = own-fold OOF, test rows = five-fold ensemble mean).
    """
    is_train = (sk["group"] == "train").to_numpy()
    own_fold = np.full(len(sk), -1, dtype=int)
    tr_mask = is_train
    own_fold[tr_mask] = sk.loc[tr_mask, "fold"].astype(int).to_numpy()
    assert (own_fold[tr_mask] >= 0).all(), "train rows miss fold assignment"

    probs = {}
    for b in BRANCHES:
        path = os.path.join(preds_dir, f"{b}_per_fold_preds.csv")
        if not os.path.isfile(path):
            raise RuntimeError(f"branch prediction table missing: {path} "
                               f"(run scripts/predict_per_fold.py --branch {b})")
        tab = pd.read_csv(path, dtype={"anon_id": str}).set_index("anon_id")
        missing = [p for p in sk["anon_id"] if p not in tab.index]
        assert not missing, f"{path} misses anon_id: {missing[:5]}"
        tab = tab.loc[sk["anon_id"]]
        mat = tab[[f"prob_fold{k}" for k in range(N_FOLDS)]].to_numpy(np.float64)
        ens = tab["prob_ensemble_mean"].to_numpy(np.float64)
        p = ens.copy()
        p[is_train] = mat[is_train, own_fold[is_train]]
        assert np.isfinite(p).all(), f"{b} probabilities contain NaN"
        probs[b] = p
    logger.info("five branch probabilities assembled "
                "(train=OOF / test=ensemble mean, verified)")
    return probs, own_fold


def assemble_features(sk, own_fold, emb_dir, radiomics_path, clinical_path):
    """
    Returns dict: branch -> {"train": (489 x D), "test": (469 x D)} feature
    blocks (skeleton row order split). CNN: train rows = own-fold embedding
    (OOF); test rows = five-fold mean. radmlp/clinpath: raw fields (the
    scaler is fitted inside each fusion fold).
    """
    is_train = (sk["group"] == "train").to_numpy()
    feats = {}
    for tag in CNN_BRANCHES:
        embs = []
        for k in range(N_FOLDS):
            fp = os.path.join(emb_dir, f"emb_{tag}_fold{k}.npy")
            if not os.path.isfile(fp):
                raise RuntimeError(
                    f"CNN embedding missing: {fp} — run "
                    f"scripts/extract_embeddings.py (needed by early/inter "
                    f"fusion methods)")
            embs.append(np.load(fp))
        D = embs[0].shape[1]
        tr = np.zeros((int(is_train.sum()), D), dtype=np.float32)
        tr_rows = np.flatnonzero(is_train)
        tr_fold = own_fold[is_train]
        for k in range(N_FOLDS):
            sel = tr_rows[tr_fold == k]
            tr[tr_fold == k] = embs[k][sel]
        te = np.mean([e[~is_train] for e in embs], axis=0).astype(np.float32)
        feats[tag] = {"train": tr, "test": te}
        logger.info(f"[feat] {tag}: train {tr.shape} test {te.shape} "
                    f"(per-fold OOF embeddings)")

    rad = pd.read_csv(radiomics_path, dtype={"anon_id": str})
    rad_cols = [c for c in rad.columns if c != "anon_id"]
    assert len(rad_cols) == 107, f"expected 107 radiomics features, got {len(rad_cols)}"
    rad958 = rad.set_index("anon_id")[rad_cols].loc[sk["anon_id"]] \
        .to_numpy(np.float64)
    assert np.isfinite(rad958).all()
    feats["radmlp"] = {"train": rad958[is_train], "test": rad958[~is_train]}

    clin = pd.read_csv(clinical_path, dtype={"anon_id": str})
    for c in CLIN_COLS:
        clin[c] = pd.to_numeric(clin[c], errors="coerce")
    clin958 = clin.set_index("anon_id")[CLIN_COLS].loc[sk["anon_id"]] \
        .to_numpy(np.float64)
    assert np.isfinite(clin958).all(), "clinical 13-field block contains NaN"
    feats["clinpath"] = {"train": clin958[is_train], "test": clin958[~is_train]}
    logger.info(f"[feat] radmlp {feats['radmlp']['train'].shape} | "
                f"clinpath {feats['clinpath']['train'].shape}")
    return feats


# ---------------------------------------------------------------- MLP training (recipe identical to branches)
def pca_block(X_tr, X_va, X_te, k):
    """StandardScaler + PCA (fitted on cv_train only); returns the three
    transformed blocks."""
    sc = StandardScaler().fit(X_tr)
    k = int(min(k, X_tr.shape[1], X_tr.shape[0]))
    pca = PCA(n_components=k, random_state=42).fit(sc.transform(X_tr))
    return (pca.transform(sc.transform(X_tr)).astype(np.float32),
            pca.transform(sc.transform(X_va)).astype(np.float32),
            pca.transform(sc.transform(X_te)).astype(np.float32))


def lasso_select(X_tr_s, y_tr, cols):
    clf = LogisticRegressionCV(penalty="l1", solver="saga", Cs=LASSO_CS, cv=5,
                               scoring="roc_auc", max_iter=20000,
                               random_state=42, n_jobs=-1)
    clf.fit(X_tr_s, y_tr.astype(int))
    coef = clf.coef_.ravel()
    sel = [c for c, v in zip(cols, coef) if v != 0.0]
    if not sel:
        sel = [cols[i] for i in np.argsort(-np.abs(coef))[:10]]
    return sel, float(clf.C_[0])


# ---------------------------------------------------------------- five fusion methods
IS_TRAIN = None
FOLD_OF_TR = None


def run_late(combo, method, probs, y_tr):
    """The three late-fusion methods. Returns (train489 prob, test469 prob, note)."""
    P_tr = np.column_stack([probs[b][IS_TRAIN] for b in combo])
    P_te = np.column_stack([probs[b][~IS_TRAIN] for b in combo])
    if method == "late_mean":
        return P_tr.mean(1), P_te.mean(1), ""
    if method == "late_wauc":
        aucs = np.array([roc_auc_score(y_tr, P_tr[:, j]) for j in range(len(combo))])
        w = np.maximum(aucs - 0.5, 0.0)
        w = w / w.sum() if w.sum() > 0 else np.full(len(combo), 1 / len(combo))
        note = "weights=" + ",".join(f"{b}:{x:.3f}" for b, x in zip(combo, w))
        return P_tr @ w, P_te @ w, note
    if method == "late_stack":
        if len(combo) == 1:
            return P_tr[:, 0], P_te[:, 0], "singleton->identity"
        oof = cross_val_predict(LogisticRegression(C=1, max_iter=5000), P_tr, y_tr,
                                cv=5, method="predict_proba")[:, 1]
        meta = LogisticRegression(C=1, max_iter=5000).fit(P_tr, y_tr)
        coef = ",".join(f"{b}:{c:.3f}" for b, c in zip(combo, meta.coef_[0]))
        return oof, meta.predict_proba(P_te)[:, 1], f"coef={coef}"
    raise ValueError(method)


def run_trained(combo, method, feats, y_tr, fold_of_tr):
    """early / inter: per-fold training. Returns (train489 OOF prob,
    test469 mean prob, note)."""
    from src.models.mlp import RadMLP
    oof = np.zeros(len(y_tr), dtype=np.float64)
    te_acc, fold_aucs, notes = None, [], []
    for k in range(N_FOLDS):
        va_mask = (fold_of_tr == k)
        tr_mask = ~va_mask
        blocks_tr, blocks_va, blocks_te, cols = [], [], [], []
        for b in combo:
            fb = feats[b]
            X_tr, X_va, X_te = fb["train"][tr_mask], fb["train"][va_mask], fb["test"]
            if b in CNN_BRANCHES:
                X_tr, X_va, X_te = pca_block(
                    X_tr, X_va, X_te, PCA_EARLY if method == "early" else PCA_INTER)
            if method == "inter" and b not in CNN_BRANCHES:
                X_tr, X_va, X_te = pca_block(X_tr, X_va, X_te, PCA_INTER)
            blocks_tr.append(X_tr); blocks_va.append(X_va); blocks_te.append(X_te)
            cols += [f"{b}#{j}" for j in range(X_tr.shape[1])]
        Xtr = np.concatenate(blocks_tr, 1)
        Xva = np.concatenate(blocks_va, 1)
        Xte = np.concatenate(blocks_te, 1)

        if method == "early":
            sc = StandardScaler().fit(Xtr)
            Xtr_s, Xva_s, Xte_s = sc.transform(Xtr), sc.transform(Xva), sc.transform(Xte)
            sel, C = lasso_select(Xtr_s, y_tr[tr_mask], cols)
            idx = [cols.index(c) for c in sel]
            Xtr_s, Xva_s, Xte_s = (Xtr_s[:, idx].astype(np.float32),
                                   Xva_s[:, idx].astype(np.float32),
                                   Xte_s[:, idx].astype(np.float32))
            notes.append(f"f{k}:C={C:.3g},sel={len(sel)}")
        else:
            sc = StandardScaler().fit(Xtr)
            Xtr_s = sc.transform(Xtr).astype(np.float32)
            Xva_s = sc.transform(Xva).astype(np.float32)
            Xte_s = sc.transform(Xte).astype(np.float32)

        set_seed(42)
        model = RadMLP(in_dim=Xtr_s.shape[1], hidden=HIDDEN, dropout=DROPOUT,
                       num_classes=1).to(DEVICE)
        opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
        crit = nn.BCEWithLogitsLoss()
        dl = DataLoader(TensorDataset(torch.from_numpy(Xtr_s),
                                      torch.from_numpy(y_tr[tr_mask].astype(np.float32))),
                        batch_size=BATCH_SIZE, shuffle=True)
        Xva_t = torch.from_numpy(Xva_s)
        best_auc, bad, best_state = 0.0, 0, None
        for ep in range(EPOCHS):
            model.train()
            for x, y in dl:
                loss = crit(model(x).squeeze(1), y)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            model.eval()
            with torch.no_grad():
                pv = torch.sigmoid(model(Xva_t).squeeze(1)).numpy()
            try:
                va = float(roc_auc_score(y_tr[va_mask], pv))
            except ValueError:
                va = float("nan")
            if not np.isnan(va) and va > best_auc:
                best_auc, bad = va, 0
                best_state = {kk: vv.clone() for kk, vv in model.state_dict().items()}
            else:
                bad += 1
            if bad >= PATIENCE:
                break
        if best_state is not None:
            model.load_state_dict(best_state)
        model.eval()
        with torch.no_grad():
            oof[va_mask] = torch.sigmoid(model(Xva_t).squeeze(1)).numpy()
            p_te = torch.sigmoid(model(torch.from_numpy(Xte_s)).squeeze(1)).numpy()
        fold_aucs.append(best_auc)
        te_acc = p_te if te_acc is None else te_acc + p_te
    note = (f"fold_auc={np.mean(fold_aucs):.4f}±{np.std(fold_aucs):.4f}"
            + ("; " + "; ".join(notes) if notes else ""))
    return oof, te_acc / N_FOLDS, note


# ---------------------------------------------------------------- evaluation
def aucs_of(p_tr, p_te, sk, y_tr):
    """AUCs per cohort. p_tr: 489-order (train rows); p_te: 469-order
    (non-train rows, skeleton order)."""
    out = {}
    out["train_oof"] = roc_auc_score(y_tr, p_tr)
    te = sk[~IS_TRAIN]
    y_te = te["label"].astype(int).to_numpy()
    grp = te["group"].to_numpy()
    coh = te["cohort"].to_numpy()
    out["int_test"] = roc_auc_score(y_te[grp == "int_test"],
                                    p_te[grp == "int_test"])
    out["ext_test"] = roc_auc_score(y_te[grp == "ext_test"],
                                    p_te[grp == "ext_test"])   # pooled external test set
    for c, tag in [("external1", "ext1"), ("external2", "ext2"),
                   ("external3", "ext3")]:
        m = (coh == c)
        out[tag] = roc_auc_score(y_te[m], p_te[m])
    return out


# ---------------------------------------------------------------- full_155 summary
def finalize_full_155():
    """Generate the full_155 summary artifacts once all 155 models exist
    (idempotent; reports and returns False when fewer are present)."""
    if not (os.path.isfile(AUC_CSV) and os.path.isfile(PROBS_CSV)):
        print("[finalize] fusion_aucs.csv / fusion_probs_long.csv not present")
        return False
    df = pd.read_csv(AUC_CSV)
    if len(df) != 155 or not df["model_id"].is_unique:
        print(f"[finalize] only {len(df)} models present (need 155 unique); "
              f"skipping the full_155 summary")
        return False
    for c in ["train_oof", "int_test", "ext_test", "ext1", "ext2", "ext3"]:
        df[c] = df[c].astype(float)
    df = df.sort_values("ext_test", ascending=False).reset_index(drop=True)
    df.insert(0, "rank", df.index + 1)
    df.to_csv(FULL_AUC_CSV, index=False, encoding="utf-8-sig")
    df.to_excel(FULL_AUC_XLSX, index=False)
    probs = pd.read_csv(PROBS_CSV, dtype={"anon_id": str})
    assert probs["model_id"].nunique() == 155, \
        "fusion_probs_long.csv model count is abnormal"
    probs.to_csv(FULL_PROBS_CSV, index=False, encoding="utf-8-sig")
    print(f"[finalize] saved: {FULL_AUC_CSV}")
    print(f"[finalize] saved: {FULL_AUC_XLSX}")
    print(f"[finalize] saved: {FULL_PROBS_CSV} (155 models x {len(sk_global)} cases)")
    return True


sk_global = None


# ---------------------------------------------------------------- main
def main():
    global IS_TRAIN, FOLD_OF_TR, sk_global
    ap = argparse.ArgumentParser(
        description="Fusion matrix: 31 branch combinations x 5 methods = 155 models")
    ap.add_argument("--splits", default=project_path("data", "splits.csv"),
                    help="splits CSV (958-row skeleton)")
    ap.add_argument("--preds-dir", default=project_path("results", "preds"),
                    help="directory of {branch}_per_fold_preds.csv")
    ap.add_argument("--radiomics", default=project_path("data", "radiomics_features.csv"),
                    help="radiomics feature CSV")
    ap.add_argument("--clinical", default=project_path("data", "clinical_features.csv"),
                    help="clinical feature CSV")
    ap.add_argument("--emb-dir", default=EMB_DIR,
                    help="directory of emb_{branch}_fold{K}.npy (early/inter only)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--max-seconds", type=float, default=None)
    ap.add_argument("--methods", type=str, default=None,
                    help="comma-separated method subset, e.g. late_mean,late_stack")
    ap.add_argument("--finalize", action="store_true",
                    help="only generate the full_155 summary artifacts")
    args = ap.parse_args()
    t0 = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)
    set_seed(42)

    sk = load_skeleton(args.splits)
    sk_global = sk
    if args.finalize:
        finalize_full_155()
        return

    IS_TRAIN = (sk["group"] == "train").to_numpy()
    FOLD_OF_TR = sk.loc[IS_TRAIN, "fold"].astype(int).to_numpy()
    y_tr = sk.loc[IS_TRAIN, "label"].astype(int).to_numpy()

    probs, own_fold = assemble_branch_probs(sk, args.preds_dir)
    if args.dry_run:
        for b in BRANCHES:
            p = probs[b]
            ext_mask = (~IS_TRAIN) & (sk["group"].to_numpy() == "ext_test")
            print(f"[dry-run] {b:9s} train-OOF AUC="
                  f"{roc_auc_score(y_tr, p[IS_TRAIN]):.4f} | "
                  f"ext_test AUC={roc_auc_score(sk.loc[ext_mask, 'label'].astype(int), p[ext_mask]):.4f}")
        n_combos = sum(1 for r in range(1, 6) for _ in itertools.combinations(BRANCHES, r))
        print(f"[dry-run] {n_combos} combinations x {len(METHODS)} methods = "
              f"{n_combos * len(METHODS)} fusion models")
        print("[dry-run] no model trained.")
        return

    methods = args.methods.split(",") if args.methods else METHODS
    need_feats = any(m in ("early", "inter") for m in methods)
    feats = assemble_features(sk, own_fold, args.emb_dir, args.radiomics,
                              args.clinical) if need_feats else None

    # incremental resume: read completed (combo, method) ids
    done = set()
    if os.path.isfile(AUC_CSV):
        done = set(pd.read_csv(AUC_CSV, dtype=str)["model_id"])
    done_probs = set()
    if os.path.isfile(PROBS_CSV):
        done_probs = set(pd.read_csv(PROBS_CSV, dtype=str,
                                     usecols=["model_id"])["model_id"].unique())

    combos = [tuple(c) for r in range(1, 6)
              for c in itertools.combinations(BRANCHES, r)]    # 31 x 5 = 155

    n_new = 0
    for combo in combos:
        for method in methods:
            mid = "+".join(combo) + "|" + method
            if mid in done and mid in done_probs:
                continue
            t1 = time.time()
            try:
                if method.startswith("late"):
                    p_tr, p_te, note = run_late(combo, method, probs, y_tr)
                else:
                    p_tr, p_te, note = run_trained(combo, method, feats, y_tr,
                                                   FOLD_OF_TR)
            except Exception as e:
                logger.error(f"[{mid}] failed: {e}")
                raise
            aucs = aucs_of(p_tr, p_te, sk, y_tr)
            row = {"model_id": mid, "branches": "+".join(combo),
                   "n_branches": len(combo), "method": method,
                   **{k: f"{v:.6f}" for k, v in aucs.items()},
                   "note": note, "sec": f"{time.time()-t1:.1f}"}
            pd.DataFrame([row]).to_csv(AUC_CSV, mode="a",
                                       header=not os.path.isfile(AUC_CSV),
                                       index=False, encoding="utf-8-sig")
            if mid not in done_probs:
                p958 = np.zeros(len(sk))
                p958[IS_TRAIN] = p_tr
                p958[~IS_TRAIN] = p_te
                pd.DataFrame({"model_id": mid, "anon_id": sk["anon_id"],
                              "prob": p958}).to_csv(
                    PROBS_CSV, mode="a",
                    header=not os.path.isfile(PROBS_CSV), index=False,
                    encoding="utf-8-sig")
            n_new += 1
            logger.info(f"[{mid}] ext_test={aucs['ext_test']:.4f} "
                        f"train={aucs['train_oof']:.4f} "
                        f"({time.time()-t1:.1f}s, #{n_new} this run)")
            if args.max_seconds and (time.time() - t0) >= args.max_seconds:
                print(f"[fusion_matrix] time budget reached, {n_new} models this "
                      f"run, {len(done) + n_new}/{len(combos) * len(methods)} total; "
                      f"rerun to resume")
                return

    # summary
    df = pd.read_csv(AUC_CSV)
    df["extf"] = df["ext_test"].astype(float)
    top = df.sort_values("extf", ascending=False).head(20)
    print(f"\n===== fusion matrix done: {len(df)} models | ext_test AUC Top20 =====")
    for _, r in top.iterrows():
        print(f"{r['extf']:.4f} | {r['model_id']:55s} | "
              f"train={float(r['train_oof']):.4f} int={float(r['int_test']):.4f}")
    finalize_full_155()


if __name__ == "__main__":
    main()
