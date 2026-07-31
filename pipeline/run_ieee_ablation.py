import numpy as np
import pandas as pd
from typing import Dict
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score, accuracy_score
from sklearn.ensemble import ExtraTreesClassifier

def run_ieee_ablation_study(
    X_harmonized: np.ndarray,
    y: np.ndarray,
    bsee_features: np.ndarray,
    cbre_states: np.ndarray,
    cgile_interactions: np.ndarray
) -> pd.DataFrame:
    print("\n==================================================")
    print("Executing IEEE Specific Ablation Study Suite")
    print("==================================================")

    experiments = [
        {
            "Experiment": "Full System",
            "Configuration": "Full Biology-Driven Framework (Modules 1-8)",
            "Features": np.hstack([X_harmonized, bsee_features, cgile_interactions]),
            "Impact": "Baseline Full Pipeline"
        },
        {
            "Experiment": "Ablation 1",
            "Configuration": "w/o BSEE (No Signature Extraction)",
            "Features": np.hstack([X_harmonized, cgile_interactions]),
            "Impact": "- No Pathway Signatures"
        },
        {
            "Experiment": "Ablation 2",
            "Configuration": "w/o CBRE (No Latent Representations)",
            "Features": np.hstack([X_harmonized, bsee_features]),
            "Impact": "- No Biological States"
        },
        {
            "Experiment": "Ablation 3",
            "Configuration": "w/o CGILE (No Cross-Gene Interactions)",
            "Features": np.hstack([X_harmonized, bsee_features, cbre_states]),
            "Impact": "- No Interaction Learning"
        },
        {
            "Experiment": "Ablation 4",
            "Configuration": "w/o RCE (Uncalibrated Baseline Classifier)",
            "Features": X_harmonized,
            "Impact": "- Raw Feature Baseline"
        }
    ]

    records = []
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)

    data_out_dir = "./output/data"
    import os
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

            from sklearn.linear_model import LogisticRegression
            clf = LogisticRegression(max_iter=500, class_weight="balanced", random_state=42)
            clf.fit(X_tr_fit, y_tr_fit)
            oof_preds[val_idx] = clf.predict(X_va)

        mean_f1 = float(f1_score(y, oof_preds, average="macro", zero_division=0))
        mean_acc = float(accuracy_score(y, oof_preds))
        weighted_f1 = float(f1_score(y, oof_preds, average="weighted", zero_division=0))

        # Save Ablation Predictions CSV
        exp_name_clean = exp['Experiment'].replace(' ', '_').lower()
        df_abl_pred = pd.DataFrame({
            "True_Label": y,
            "Predicted_Label": oof_preds
        })
        df_abl_pred.to_csv(os.path.join(data_out_dir, f"ablation_{exp_name_clean}_predictions.csv"), index=False)

        records.append({
            "Experiment": exp["Experiment"],
            "Configuration": exp["Configuration"],
            "Macro_F1": mean_f1,
            "Weighted_F1": weighted_f1,
            "Accuracy": mean_acc,
            "Impact": exp["Impact"]
        })

        print(f"  > [{exp['Experiment']}] {exp['Configuration']}: OOF Macro F1 = {mean_f1:.4f} | OOF Acc = {mean_acc*100:.2f}% | Weighted F1 = {weighted_f1:.4f}")

    df_ablation = pd.DataFrame(records)
    return df_ablation
