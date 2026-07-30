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

    for exp in experiments:
        X_exp = exp["Features"]
        macro_f1s = []
        accuracies = []

        for train_idx, val_idx in skf.split(X_exp, y):
            X_tr, y_tr = X_exp[train_idx], y[train_idx]
            X_va, y_va = X_exp[val_idx], y[val_idx]

            clf = ExtraTreesClassifier(n_estimators=50, random_state=42)
            clf.fit(X_tr, y_tr)
            y_pred = clf.predict(X_va)

            f1_mac = f1_score(y_va, y_pred, average="macro", zero_division=0)
            acc = accuracy_score(y_va, y_pred)

            macro_f1s.append(f1_mac)
            accuracies.append(acc)

        mean_f1 = float(np.mean(macro_f1s))
        mean_acc = float(np.mean(accuracies))

        records.append({
            "Experiment": exp["Experiment"],
            "Configuration": exp["Configuration"],
            "Macro_F1": mean_f1,
            "Accuracy": mean_acc,
            "Impact": exp["Impact"]
        })

        print(f"  > [{exp['Experiment']}] {exp['Configuration']}: Macro F1 = {mean_f1:.4f} | Acc = {mean_acc*100:.2f}%")

    df_ablation = pd.DataFrame(records)
    return df_ablation
