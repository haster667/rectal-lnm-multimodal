# -*- coding: utf-8 -*-
"""
Champion selection + full Excel + ROC for the fusion matrix
============================================================
Selection rule (fixed): models are selected by the train-cohort OOF AUC
ONLY; the internal and external test sets are evaluation-only and never
participate in selection (this removes test-set multiple-comparison bias).

Inputs (from scripts/fusion_matrix.py):
  results/fusion/fusion_aucs_full_155.csv
  results/fusion/fusion_probs_long_155.csv
  data/splits.csv

Outputs:
  results/fusion/fusion_train_selected_155.xlsx
    - sheet "champions_by_method": the champion of each of the 5 fusion
      methods + the best single branch (selected by train OOF AUC, with the
      int_test / ext_test / per-center AUCs attached)
    - sheet "all_155_models_auc": 155 rows x 6 cohort AUCs, sorted by train
      OOF AUC descending
    - sheet "all_predictions_958": 958 rows (anon_id/group/cohort/label) x
      155 model probability columns
  results/fusion/roc_train_selected_champions.png
    ROC curves of the 5 method champions + the best single branch on the
    pooled external test set (selection never touched the external set)

Usage:
  python scripts/fusion_champions.py
"""
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.utils.helpers import project_path

AUC_COLS = ["train_oof", "int_test", "ext_test", "ext1", "ext2", "ext3"]
METHOD_ORDER = ["early", "inter", "late_stack", "late_wauc", "late_mean"]


def roc_auc_manual(y, s):
    """Rank-based ROC; returns (fpr, tpr, AUC by trapezoid rule)."""
    y = np.asarray(y)
    s = np.asarray(s)
    order = np.argsort(-s, kind="mergesort")
    y = y[order]
    P, N = y.sum(), len(y) - y.sum()
    tpr = np.concatenate([[0], np.cumsum(y) / P])
    fpr = np.concatenate([[0], np.cumsum(1 - y) / N])
    return fpr, tpr, np.trapezoid(tpr, fpr)


def main():
    fusion_dir = project_path("results", "fusion")
    auc_csv = os.path.join(fusion_dir, "fusion_aucs_full_155.csv")
    probs_csv = os.path.join(fusion_dir, "fusion_probs_long_155.csv")
    for p in (auc_csv, probs_csv):
        if not os.path.isfile(p):
            raise RuntimeError(f"missing {p} — run scripts/fusion_matrix.py "
                               f"to completion (or --finalize) first")

    # ---------------- read the full table, select champions by train OOF ----------------
    df = pd.read_csv(auc_csv)
    for c in AUC_COLS:
        df[c] = df[c].astype(float)

    champ_rows = []
    for m in METHOD_ORDER:
        sub = df[df.method == m]
        r = sub.loc[sub["train_oof"].idxmax()]
        champ_rows.append({"category": m, **{c: r[c] for c in
                          ["model_id", "branches", "n_branches"] + AUC_COLS}})
    single = df[df.n_branches == 1]
    r = single.loc[single["train_oof"].idxmax()]
    champ_rows.append({"category": "best_single_branch",
                       **{c: r[c] for c in
                          ["model_id", "branches", "n_branches"] + AUC_COLS}})
    champs = pd.DataFrame(champ_rows)
    print("champions selected by train(OOF) AUC:")
    for _, r in champs.iterrows():
        print(f"  {r['category']:20s} {r['model_id']:45s} "
              f"train={r['train_oof']:.4f} int={r['int_test']:.4f} "
              f"ext={r['ext_test']:.4f}")

    # ---------------- wide prediction table ----------------
    probs = pd.read_csv(probs_csv, dtype={"anon_id": str})
    sk = pd.read_csv(project_path("data", "splits.csv"), dtype={"anon_id": str})
    meta = sk[["anon_id", "group", "cohort", "label"]]
    wide = probs.pivot(index="anon_id", columns="model_id", values="prob") \
        .reset_index()
    wide = meta.merge(wide, on="anon_id", how="left")
    n_cases = len(sk)
    assert wide.shape[0] == n_cases and wide.shape[1] == 4 + 155
    assert not wide.iloc[:, 4:].isna().any().any()
    print(f"wide prediction table: {wide.shape[0]} cases x "
          f"{wide.shape[1] - 4} model columns, 0 NaN")

    # ---------------- Excel ----------------
    df_sorted = df.sort_values("train_oof", ascending=False).reset_index(drop=True)
    df_sorted.insert(0, "rank_by_train", df_sorted.index + 1)
    out_xlsx = os.path.join(fusion_dir, "fusion_train_selected_155.xlsx")
    with pd.ExcelWriter(out_xlsx, engine="openpyxl") as w:
        champs.to_excel(w, sheet_name="champions_by_method", index=False)
        df_sorted.to_excel(w, sheet_name="all_155_models_auc", index=False)
        wide.to_excel(w, sheet_name="all_predictions_958", index=False)
    print("saved:", out_xlsx)

    # ---------------- ROC: champions on the pooled external test set ----------------
    probs = probs.merge(meta, on="anon_id", how="left")
    fig, ax = plt.subplots(figsize=(9.5, 8.5))
    colors = ["#d62728", "#ff7f0e", "#1f77b4", "#2ca02c", "#9467bd", "#7f7f7f"]
    for i, (_, r) in enumerate(champs.iterrows()):
        sub = probs[(probs.model_id == r["model_id"]) &
                    (probs["group"] == "ext_test")]
        fpr, tpr, auc = roc_auc_manual(sub.label, sub.prob)
        ls = "--" if r["category"] == "best_single_branch" else "-"
        ax.plot(fpr, tpr, color=colors[i], lw=2.2, ls=ls,
                label=f"{r['category']} champion "
                      f"{r['model_id'].split('|')[0]}  AUC = {auc:.4f}")
    ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.4)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("1 - specificity (FPR)", fontsize=13)
    ax.set_ylabel("sensitivity (TPR)", fontsize=13)
    ax.set_title("Fusion champions selected by train (OOF) AUC - ROC on the "
                 "pooled external test set\n(selection used the training "
                 "cohort only; the external set is evaluation-only)",
                 fontsize=13)
    ax.legend(loc="lower right", fontsize=10, framealpha=0.92)
    ax.grid(alpha=0.3)
    out_png = os.path.join(fusion_dir, "roc_train_selected_champions.png")
    fig.savefig(out_png, dpi=260, bbox_inches="tight")
    plt.close(fig)
    print("saved:", out_png)


if __name__ == "__main__":
    main()
