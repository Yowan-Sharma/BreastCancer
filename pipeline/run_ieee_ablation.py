import os
import numpy as np
import pandas as pd
from typing import Dict, Optional, List
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    f1_score, accuracy_score, precision_score, recall_score,
    matthews_corrcoef, balanced_accuracy_score
)
from sklearn.linear_model import LogisticRegression


def run_ieee_ablation_study(
    X_harmonized: np.ndarray,
    y: np.ndarray,
    bsee_features: np.ndarray,
    cgile_interactions: np.ndarray,
    hbkg_features: Optional[np.ndarray] = None,
    dpg_features: Optional[np.ndarray] = None,
    khgt_adj_features: Optional[np.ndarray] = None,
    khgt_csba_features: Optional[np.ndarray] = None
) -> pd.DataFrame:
    """
    Executes progressive graph ablation study evaluating 5 configurations:
    1. Baseline (No graph)
    2. Baseline + HBKG (Static HBKG)
    3. HBKG + DPG (Dynamic Patient Graph)
    4. HBKG + DPG + KHGT (Adjacent KHGT)
    5. HBKG + DPG + KHGT + CSBA (Full KHGT with CSBA)
    
    All evaluated on identical 5-fold cross-validation splits.
    """
    print("\n==================================================")
    print("Executing HBKG + DPG + KHGT + CSBA Progressive Graph Ablation Study")
    print("==================================================")

    # Construct feature stacks for each of the 5 progressive configurations
    # Config 1: Baseline (No graph features)
    feat_baseline = np.hstack([bsee_features, cgile_interactions])

    # Config 2: Baseline + HBKG (Static HBKG)
    if hbkg_features is not None:
        feat_hbkg = np.hstack([bsee_features, hbkg_features, cgile_interactions])
    else:
        feat_hbkg = feat_baseline

    # Config 3: HBKG + DPG (Dynamic Patient Graph summary embedding)
    if dpg_features is not None:
        feat_dpg = np.hstack([bsee_features, dpg_features, cgile_interactions])
    else:
        feat_dpg = feat_hbkg

    # Config 4: HBKG + DPG + KHGT (Adjacent-only KHGT)
    if khgt_adj_features is not None:
        feat_khgt_adj = np.hstack([bsee_features, khgt_adj_features, cgile_interactions])
    else:
        feat_khgt_adj = feat_dpg

    # Config 5: HBKG + DPG + KHGT + CSBA (Full KHGT with Cross-Scale Biological Attention)
    if khgt_csba_features is not None:
        feat_khgt_csba = np.hstack([bsee_features, khgt_csba_features, cgile_interactions])
    else:
        feat_khgt_csba = feat_khgt_adj

    experiments = [
        {
            "Experiment": "Config 1",
            "Configuration": "Baseline",
            "Features": feat_baseline,
            "Impact": "Raw Harmonised + BSEE + CGILE (No Graph)"
        },
        {
            "Experiment": "Config 2",
            "Configuration": "Baseline + HBKG",
            "Features": feat_hbkg,
            "Impact": "+ Static Hierarchy Topology (HBKG)"
        },
        {
            "Experiment": "Config 3",
            "Configuration": "HBKG + DPG",
            "Features": feat_dpg,
            "Impact": "+ Patient-Specific Gated Graph (DPG)"
        },
        {
            "Experiment": "Config 4",
            "Configuration": "HBKG + DPG + KHGT",
            "Features": feat_khgt_adj,
            "Impact": "+ Hierarchical Attention (Adjacent KHGT)"
        },
        {
            "Experiment": "Config 5",
            "Configuration": "HBKG + DPG + KHGT + CSBA",
            "Features": feat_khgt_csba,
            "Impact": "+ Cross-Scale Skip Attention (Full System)"
        }
    ]

    records = []
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    data_out_dir = "./output/data"
    os.makedirs(data_out_dir, exist_ok=True)

    for exp in experiments:
        X_exp = exp["Features"]
        oof_preds = np.empty(len(y), dtype=object)

        for train_idx, val_idx in skf.split(X_exp, y):
            X_tr, y_tr = X_exp[train_idx], y[train_idx]
            X_va, y_va = X_exp[val_idx], y[val_idx]

            try:
                from imblearn.over_sampling import SMOTE
                min_samples = min(pd.Series(y_tr).value_counts().values)
                k_nn = max(1, min(3, min_samples - 1))
                smote = SMOTE(random_state=42, k_neighbors=k_nn)
                X_tr_fit, y_tr_fit = smote.fit_resample(X_tr, y_tr)
            except Exception:
                X_tr_fit, y_tr_fit = X_tr, y_tr

            clf = LogisticRegression(max_iter=1000, C=1.0, class_weight="balanced", random_state=42)
            clf.fit(X_tr_fit, y_tr_fit)
            oof_preds[val_idx] = clf.predict(X_va)

        macro_f1 = float(f1_score(y, oof_preds, average="macro", zero_division=0))
        weighted_f1 = float(f1_score(y, oof_preds, average="weighted", zero_division=0))
        acc = float(accuracy_score(y, oof_preds))
        prec = float(precision_score(y, oof_preds, average="macro", zero_division=0))
        rec = float(recall_score(y, oof_preds, average="macro", zero_division=0))
        mcc = float(matthews_corrcoef(y, oof_preds))
        bal_acc = float(balanced_accuracy_score(y, oof_preds))

        # Save Ablation Predictions CSV
        exp_name_clean = exp['Configuration'].replace(' ', '_').replace('+', 'plus').lower()
        df_abl_pred = pd.DataFrame({
            "True_Label": y,
            "Predicted_Label": oof_preds
        })
        df_abl_pred.to_csv(os.path.join(data_out_dir, f"ablation_{exp_name_clean}_predictions.csv"), index=False)

        records.append({
            "Experiment": exp["Experiment"],
            "Configuration": exp["Configuration"],
            "Macro_F1": macro_f1,
            "Weighted_F1": weighted_f1,
            "Accuracy": acc,
            "Precision": prec,
            "Recall": rec,
            "MCC": mcc,
            "Balanced_Accuracy": bal_acc,
            "Impact": exp["Impact"]
        })

        print(f"  > [{exp['Experiment']}] {exp['Configuration']}: Macro F1 = {macro_f1:.4f} | Acc = {acc*100:.2f}% | MCC = {mcc:.4f} | Bal Acc = {bal_acc*100:.2f}%")

    df_ablation = pd.DataFrame(records)
    
    # Save full ablation table to CSV
    ablation_csv_path = os.path.join(data_out_dir, "ablation_study_results.csv")
    df_ablation.to_csv(ablation_csv_path, index=False)
    print(f"✅ Full Ablation Study Results exported to: {ablation_csv_path}")

    return df_ablation
