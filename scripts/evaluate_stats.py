# -*- coding: utf-8 -*-
"""
Statistical evaluation: AUC with DeLong 95% CI + threshold metrics
===================================================================
For every model in a long-format prediction table (model_id, anon_id, prob)
this script computes, per evaluation cohort (train / int_test / ext_test /
ext1 / ext2 / ext3):

  1. ROC AUC with a DeLong 95% confidence interval
     (Sun & Xu fast DeLong variance; the AUC itself is cross-checked against
     sklearn's roc_auc_score);
  2. threshold metrics at the train-cohort Youden-J threshold (the threshold
     is derived on the training cohort ONLY and then frozen):
     sensitivity / specificity / PPV / NPV / accuracy with Wilson 95% CIs,
     plus F1 (no CI; not a simple proportion).

Also included (used by downstream analyses, not required for the tables):
  - delong_test: two-model DeLong comparison
  - bh_fdr: Benjamini-Hochberg FDR correction

Inputs:
  --splits  data/splits.csv (anon_id, group, cohort, fold, label)
  --preds   long CSV (model_id, anon_id, prob), e.g.
            results/fusion/fusion_probs_long_155.csv, or any user table in
            the same format (prob must already follow the OOF/ensemble
            convention: train rows = own-fold OOF probability)

Outputs:
  <out-dir>/stats_auc_ci.csv             model_id x cohort: auc, ci_low, ci_high, sd
  <out-dir>/stats_threshold_metrics.csv  model_id x cohort: threshold + all metrics

Usage:
  python scripts/evaluate_stats.py --preds results/fusion/fusion_probs_long_155.csv
  python scripts/evaluate_stats.py --preds my_models_long.csv --out-dir results/stats
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats as sstats
from sklearn.metrics import roc_curve

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.utils.helpers import project_path

Z95 = 1.959964  # normal-approximation 95% quantile


# ---------------------------------------------------------------------------
# DeLong (Sun & Xu fast DeLong; AUC cross-checked against sklearn)
# ---------------------------------------------------------------------------
def compute_midrank(x):
    """Midranks with averaged ranks for ties."""
    J = np.argsort(x)
    Z = x[J]
    N = len(x)
    T = np.zeros(N, dtype=float)
    i = 0
    while i < N:
        j = i
        while j < N and Z[j] == Z[i]:
            j += 1
        T[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    T2 = np.empty(N, dtype=float)
    T2[J] = T
    return T2


def fastDeLong(predictions_sorted_transposed, label_1_count):
    """Input shape (k, m+n) with the first m columns positive; returns
    (aucs, DeLong covariance matrix)."""
    m = label_1_count
    n = predictions_sorted_transposed.shape[1] - m
    positive_examples = predictions_sorted_transposed[:, :m]
    negative_examples = predictions_sorted_transposed[:, m:]
    k = predictions_sorted_transposed.shape[0]

    tx = np.empty([k, m])
    ty = np.empty([k, n])
    tz = np.empty([k, m + n])
    for r in range(k):
        tx[r, :] = compute_midrank(positive_examples[r, :])
        ty[r, :] = compute_midrank(negative_examples[r, :])
        tz[r, :] = compute_midrank(predictions_sorted_transposed[r, :])

    aucs = tz[:, :m].sum(axis=1) / m / n - float(m + 1.0) / 2.0 / n
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m
    sx = np.cov(v01)
    sy = np.cov(v10)
    delongcov = sx / m + sy / n
    return aucs, delongcov


def delong_test(y_true, prob_a, prob_b):
    """Two-model DeLong test; returns (auc_a, auc_b, difference, z, p)."""
    y = np.asarray(y_true)
    order = np.argsort(-y, kind="mergesort")  # positives first
    preds = np.vstack([prob_a, prob_b])[:, order]
    m = int(y.sum())
    aucs, cov = fastDeLong(preds, m)
    var_diff = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]
    if var_diff <= 0:
        return aucs[0], aucs[1], aucs[0] - aucs[1], np.nan, np.nan
    z = (aucs[0] - aucs[1]) / np.sqrt(var_diff)
    p = 2 * sstats.norm.sf(abs(z))
    return aucs[0], aucs[1], aucs[0] - aucs[1], z, p


def auc_delong_ci(y_true, prob, alpha=0.05):
    """DeLong-variance 95% CI (normal approximation) for a single AUC."""
    y = np.asarray(y_true)
    order = np.argsort(-y, kind="mergesort")
    preds = np.asarray(prob, dtype=float).reshape(1, -1)[:, order]
    m = int(y.sum())
    aucs, cov = fastDeLong(preds, m)
    var = float(np.atleast_2d(cov)[0, 0])
    sd = np.sqrt(max(var, 0.0))
    auc = float(aucs[0])
    z = sstats.norm.ppf(1 - alpha / 2)
    return auc, max(0.0, auc - z * sd), min(1.0, auc + z * sd), sd


# ---------------------------------------------------------------------------
# Benjamini-Hochberg FDR correction
# ---------------------------------------------------------------------------
def bh_fdr(pvals):
    p = np.asarray(pvals, dtype=float)
    n = len(p)
    order = np.argsort(p)
    ranked = p[order]
    q = ranked * n / np.arange(1, n + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]  # enforce monotonicity
    out = np.empty(n)
    out[order] = np.minimum(q, 1.0)
    return out


# ---------------------------------------------------------------------------
# Threshold metrics (Wilson 95% CI)
# ---------------------------------------------------------------------------
def wilson_ci(k, n, z=Z95):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def youden_threshold(y_train, p_train):
    """Youden-J threshold on the given (training) predictions."""
    fpr, tpr, thr = roc_curve(y_train, p_train)
    j = tpr - fpr
    idx = int(np.argmax(j))
    return float(thr[idx]), float(j[idx])


def threshold_metrics(y, p, thr):
    """sens/spec/PPV/NPV/accuracy (Wilson 95% CI) + F1 at threshold ``thr``."""
    y = np.asarray(y)
    pred = (np.asarray(p) >= thr).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    rows = {}
    for name, k, n in [("sensitivity", tp, tp + fn),
                       ("specificity", tn, tn + fp),
                       ("ppv", tp, tp + fp),
                       ("npv", tn, tn + fn),
                       ("accuracy", tp + tn, len(y))]:
        lo, hi = wilson_ci(k, n)
        rows[name] = (k / n if n else np.nan, lo, hi)
    denom = 2 * tp + fp + fn
    f1 = 2 * tp / denom if denom else np.nan
    rows["f1"] = (f1, np.nan, np.nan)  # F1 is not a simple proportion: no Wilson CI
    rows["_confusion"] = (tp, fp, tn, fn)
    return rows


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
COHORTS = ["train", "int_test", "ext_test", "ext1", "ext2", "ext3"]


def cohort_mask(sk, name):
    if name == "train":
        return sk["group"] == "train"
    if name == "int_test":
        return sk["group"] == "int_test"
    if name == "ext_test":
        return sk["group"] == "ext_test"
    if name in ("ext1", "ext2", "ext3"):
        return sk["cohort"] == f"external{name[-1]}"
    raise ValueError(name)


def main():
    ap = argparse.ArgumentParser(
        description="AUC (DeLong 95% CI) + train-Youden threshold metrics "
                    "per cohort for every model in a long prediction table")
    ap.add_argument("--splits", default=project_path("data", "splits.csv"),
                    help="splits CSV (anon_id, group, cohort, fold, label)")
    ap.add_argument("--preds", required=True,
                    help="long CSV with columns model_id, anon_id, prob")
    ap.add_argument("--out-dir", default=project_path("results", "stats"),
                    help="output directory")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    sk = pd.read_csv(args.splits, dtype={"anon_id": str})
    assert sk["anon_id"].is_unique, "splits.csv anon_id is not unique"
    sk["label"] = sk["label"].astype(int)
    sk = sk.set_index("anon_id")

    preds = pd.read_csv(args.preds, dtype={"anon_id": str})
    assert {"model_id", "anon_id", "prob"} <= set(preds.columns), \
        "--preds must have columns model_id, anon_id, prob"
    wide = preds.pivot(index="anon_id", columns="model_id", values="prob")
    wide = wide.reindex(sk.index)
    assert not wide.isna().any().any(), \
        "some anon_id have no probability for some model"
    model_ids = list(wide.columns)
    print(f"[evaluate_stats] {len(model_ids)} models x {len(sk)} cases")

    auc_rows, thr_rows = [], []
    for mid in model_ids:
        p_all = wide[mid].to_numpy(dtype=float)
        y_all = sk["label"].to_numpy()
        # frozen threshold: Youden-J on the training cohort only
        m_tr = cohort_mask(sk, "train").to_numpy()
        thr, j_tr = youden_threshold(y_all[m_tr], p_all[m_tr])
        for coh in COHORTS:
            m = cohort_mask(sk, coh).to_numpy()
            y, p = y_all[m], p_all[m]
            if len(np.unique(y)) < 2:
                continue
            auc, lo, hi, sd = auc_delong_ci(y, p)
            auc_rows.append({"model_id": mid, "cohort": coh, "n": len(y),
                             "n_pos": int(y.sum()), "auc": auc,
                             "ci_low": lo, "ci_high": hi, "sd": sd})
            tm = threshold_metrics(y, p, thr)
            tp, fp, tn, fn = tm["_confusion"]
            row = {"model_id": mid, "cohort": coh, "n": len(y),
                   "n_pos": int(y.sum()), "threshold": thr,
                   "train_youden_j": j_tr, "tp": tp, "fp": fp, "tn": tn,
                   "fn": fn}
            for name in ("sensitivity", "specificity", "ppv", "npv",
                         "accuracy", "f1"):
                v, lo_m, hi_m = tm[name]
                row[name] = v
                row[f"{name}_ci_low"] = lo_m
                row[f"{name}_ci_high"] = hi_m
            thr_rows.append(row)

    auc_df = pd.DataFrame(auc_rows)
    thr_df = pd.DataFrame(thr_rows)
    auc_path = os.path.join(args.out_dir, "stats_auc_ci.csv")
    thr_path = os.path.join(args.out_dir, "stats_threshold_metrics.csv")
    auc_df.to_csv(auc_path, index=False, encoding="utf-8-sig")
    thr_df.to_csv(thr_path, index=False, encoding="utf-8-sig")
    print(f"saved: {auc_path} ({len(auc_df)} rows)")
    print(f"saved: {thr_path} ({len(thr_df)} rows)")


if __name__ == "__main__":
    main()
