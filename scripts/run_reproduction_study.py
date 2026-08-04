import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from typing import Dict, List, Tuple
from scipy import stats

from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    matthews_corrcoef, balanced_accuracy_score, roc_auc_score
)

from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

from src.data.gse175692_parser import GSE175692SeriesMatrixParser
from src.data.harmonizer import DataHarmonisationEngine
from src.data.biology_feature_selector import BiologyGuidedFeatureSelector
from src.knowledge.bsee import BiologicalSignatureExtractionEngine
from src.knowledge.hbkg import HierarchicalBiologicalKnowledgeGraphEngine
from src.knowledge.dpg import DynamicPatientGraphEngine
from src.models.khgt import KnowledgeGuidedHierarchicalGraphTransformer
from src.models.cbre import CancerBiologyRepresentationEngine
from src.models.cgile import CrossGeneInteractionLearningEngine
from src.models.rce import ReliabilityCalibrationEngine


def run_single_seed_experiment(
    config_name: str,
    top_k: int,
    khgt_dim: int,
    khgt_dr: float,
    lr: float,
    clf_type: str,
    seed: int,
    X_raw: pd.DataFrame,
    y_organs: np.ndarray,
    expression_df: pd.DataFrame,
    gene_cols: List[str]
) -> Dict:
    """Executes a single pipeline run for a given random seed."""
    # 1. Partition Split with current seed
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X_raw, y_organs, test_size=0.2, random_state=seed, stratify=y_organs
    )

    # 2. Harmonization
    harmonizer = DataHarmonisationEngine(variance_threshold=0.01)
    X_train_h, y_train, _ = harmonizer.fit_transform_features(X_train_raw, y_train)
    X_test_h, y_test = harmonizer.transform_features(X_test_raw, y_test)

    # 3. BSEE
    bsee = BiologicalSignatureExtractionEngine()
    df_bsee_tr = bsee.transform_features(X_train_raw, expression_df)
    df_bsee_te = bsee.transform_features(X_test_raw, expression_df)
    bsee_cols = [c for c in df_bsee_tr.columns if c.startswith("BSEE_")]
    bsee_tr = df_bsee_tr[bsee_cols].values
    bsee_te = df_bsee_te[bsee_cols].values

    # 4. HBKG & DPG
    hbkg = HierarchicalBiologicalKnowledgeGraphEngine(embedding_dim=khgt_dim)
    hbkg.fit(X_train_h, y_train, gene_columns=gene_cols)

    dpg_engine = DynamicPatientGraphEngine(hbkg)
    dpg_tr = dpg_engine.transform(X_train_h)
    dpg_te = dpg_engine.transform(X_test_h)

    khgt_model = KnowledgeGuidedHierarchicalGraphTransformer(
        embedding_dim=khgt_dim,
        num_heads=4,
        dropout=khgt_dr
    )
    khgt_model.fit(dpg_tr, y_train, epochs=40, lr=lr)

    with torch.no_grad():
        khgt_tr_t, khgt_attn = khgt_model(dpg_tr)
        khgt_te_t, _ = khgt_model(dpg_te)
        khgt_tr_emb = khgt_tr_t.cpu().numpy()
        khgt_te_emb = khgt_te_t.cpu().numpy()
        numpy_attn = {k: v.cpu().numpy() for k, v in khgt_attn.items()}

    # 5. Feature Selection
    selector = BiologyGuidedFeatureSelector(top_k=top_k)
    selector.fit(X_train_h, y_train, gene_cols, hbkg, numpy_attn)
    top_genes = selector.selected_genes
    gene_to_idx = {g: i for i, g in enumerate(gene_cols)}
    top_indices = [gene_to_idx[g] for g in top_genes if g in gene_to_idx]

    X_tr_sub = X_train_h[:, top_indices]
    X_te_sub = X_test_h[:, top_indices]

    # 6. CBRE Autoencoder
    cbre = CancerBiologyRepresentationEngine(latent_dim=6, epochs=60, lr=lr, batch_size=64)
    cbre.fit(X_tr_sub, y_train=y_train)
    cbre_tr = cbre.encode(X_tr_sub)
    cbre_te = cbre.encode(X_te_sub)

    # 7. CGILE
    cgile = CrossGeneInteractionLearningEngine(embed_dim=6, num_heads=2, epochs=20, lr=lr)
    cgile.fit(cbre_tr, y_train)
    cgile_tr = cgile.transform(cbre_tr)
    cgile_te = cgile.transform(cbre_te)

    X_tr_full = np.hstack([X_tr_sub, bsee_tr, khgt_tr_emb, cgile_tr])
    X_te_full = np.hstack([X_te_sub, bsee_te, khgt_te_emb, cgile_te])

    # 8. Train Classifier / Ensemble
    if clf_type == "logistic_regularized":
        clf = LogisticRegression(C=1.0, class_weight="balanced", random_state=seed, max_iter=500)
        clf.fit(X_tr_full, y_train)
        y_te_pred = clf.predict(X_te_full)
        y_te_proba = clf.predict_proba(X_te_full)
    elif clf_type == "high_capacity_optuna":
        clf1 = RandomForestClassifier(n_estimators=100, max_depth=12, class_weight="balanced", random_state=seed)
        clf2 = ExtraTreesClassifier(n_estimators=100, max_depth=12, class_weight="balanced", random_state=seed)
        clf3 = HistGradientBoostingClassifier(max_iter=50, class_weight="balanced", random_state=seed)
        clf1.fit(X_tr_full, y_train)
        clf2.fit(X_tr_full, y_train)
        clf3.fit(X_tr_full, y_train)
        p1 = clf1.predict_proba(X_te_full)
        p2 = clf2.predict_proba(X_te_full)
        p3 = clf3.predict_proba(X_te_full)
        y_te_proba = (p1 + p2 + p3) / 3.0
        classes_arr = clf1.classes_
        y_te_pred = classes_arr[np.argmax(y_te_proba, axis=1)]
    else:  # ensemble_smote (Current Baseline)
        try:
            from imblearn.over_sampling import SMOTE
            min_s = min(pd.Series(y_train).value_counts().values)
            k_nn = max(1, min(3, min_s - 1))
            smote = SMOTE(random_state=seed, k_neighbors=k_nn)
            X_tr_fit, y_tr_fit = smote.fit_resample(X_tr_full, y_train)
        except Exception:
            X_tr_fit, y_tr_fit = X_tr_full, y_train

        clf1 = RandomForestClassifier(n_estimators=100, max_depth=7, class_weight="balanced", random_state=seed)
        clf2 = ExtraTreesClassifier(n_estimators=100, max_depth=8, class_weight="balanced", random_state=seed)
        clf3 = HistGradientBoostingClassifier(max_iter=50, class_weight="balanced", random_state=seed)
        clf1.fit(X_tr_fit, y_tr_fit)
        clf2.fit(X_tr_fit, y_tr_fit)
        clf3.fit(X_tr_fit, y_tr_fit)
        p1 = clf1.predict_proba(X_te_full)
        p2 = clf2.predict_proba(X_te_full)
        p3 = clf3.predict_proba(X_te_full)
        y_te_proba = 0.40 * p1 + 0.35 * p2 + 0.25 * p3
        classes_arr = clf1.classes_
        y_te_pred = classes_arr[np.argmax(y_te_proba, axis=1)]

    # Dynamic 5-fold CV accuracy calculation for generalization gap
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    oof_preds = np.empty(len(y_train), dtype=object)
    for tr_i, va_i in skf.split(X_tr_full, y_train):
        if clf_type == "logistic_regularized":
            c = LogisticRegression(C=1.0, class_weight="balanced", random_state=seed, max_iter=500)
            c.fit(X_tr_full[tr_i], y_train[tr_i])
            oof_preds[va_i] = c.predict(X_tr_full[va_i])
        elif clf_type == "high_capacity_optuna":
            c1 = RandomForestClassifier(n_estimators=100, max_depth=12, class_weight="balanced", random_state=seed)
            c2 = ExtraTreesClassifier(n_estimators=100, max_depth=12, class_weight="balanced", random_state=seed)
            c3 = HistGradientBoostingClassifier(max_iter=50, class_weight="balanced", random_state=seed)
            c1.fit(X_tr_full[tr_i], y_train[tr_i])
            c2.fit(X_tr_full[tr_i], y_train[tr_i])
            c3.fit(X_tr_full[tr_i], y_train[tr_i])
            p_val = (c1.predict_proba(X_tr_full[va_i]) + c2.predict_proba(X_tr_full[va_i]) + c3.predict_proba(X_tr_full[va_i])) / 3.0
            oof_preds[va_i] = c1.classes_[np.argmax(p_val, axis=1)]
        else:
            c1 = RandomForestClassifier(n_estimators=100, max_depth=7, class_weight="balanced", random_state=seed)
            c2 = ExtraTreesClassifier(n_estimators=100, max_depth=8, class_weight="balanced", random_state=seed)
            c3 = HistGradientBoostingClassifier(max_iter=50, class_weight="balanced", random_state=seed)
            c1.fit(X_tr_full[tr_i], y_train[tr_i])
            c2.fit(X_tr_full[tr_i], y_train[tr_i])
            c3.fit(X_tr_full[tr_i], y_train[tr_i])
            p_val = 0.40 * c1.predict_proba(X_tr_full[va_i]) + 0.35 * c2.predict_proba(X_tr_full[va_i]) + 0.25 * c3.predict_proba(X_tr_full[va_i])
            oof_preds[va_i] = c1.classes_[np.argmax(p_val, axis=1)]
    cv_acc = float(accuracy_score(y_train, oof_preds))

    acc = accuracy_score(y_test, y_te_pred)
    macro_f1 = f1_score(y_test, y_te_pred, average="macro", zero_division=0)
    weighted_f1 = f1_score(y_test, y_te_pred, average="weighted", zero_division=0)
    mcc = matthews_corrcoef(y_test, y_te_pred)

    # Per class recall
    labels_eval = np.unique(y_organs)
    recalls = recall_score(y_test, y_te_pred, average=None, labels=labels_eval, zero_division=0)
    rec_dict = {c: float(r) for c, r in zip(labels_eval, recalls)}

    return {
        "seed": seed,
        "cv_accuracy": cv_acc,
        "holdout_accuracy": acc,
        "holdout_macro_f1": macro_f1,
        "holdout_weighted_f1": weighted_f1,
        "holdout_mcc": mcc,
        "generalization_gap": (cv_acc - acc) * 100.0,
        "lymph_node_recall": rec_dict.get("Lymph Node", 0.0)
    }


def run_10_seed_reproduction_study():
    print("==================================================")
    print("10-Seed Reproduction & Statistical Stability Study")
    print("==================================================")

    parser = GSE175692SeriesMatrixParser()
    raw_dataset = parser.parse()
    X_raw = raw_dataset.features.copy()
    y_organs = raw_dataset.target_organ.values
    expression_df = raw_dataset.expression
    gene_cols = expression_df.columns.tolist()

    seeds = [42, 43, 44, 45, 46, 47, 48, 49, 50, 51]

    configs = [
        {
            "name": "Exp A: Current Verified Model (Top-175 Optuna)",
            "top_k": 175,
            "khgt_dim": 16,
            "khgt_dr": 0.278,
            "lr": 0.00078,
            "clf_type": "ensemble_smote"
        },
        {
            "name": "Exp B: Archived 83.78% Model (Top-150 Logistic)",
            "top_k": 150,
            "khgt_dim": 16,
            "khgt_dr": 0.100,
            "lr": 0.00100,
            "clf_type": "logistic_regularized"
        },
        {
            "name": "Exp C: Archived 86.49% Model (Top-150 High-Capacity)",
            "top_k": 150,
            "khgt_dim": 32,
            "khgt_dr": 0.185,
            "lr": 0.00285,
            "clf_type": "high_capacity_optuna"
        }
    ]

    all_results = []

    for cfg in configs:
        print(f"\n--- Evaluating {cfg['name']} across {len(seeds)} Seeds ---")
        cfg_results = []
        for s in seeds:
            res = run_single_seed_experiment(
                config_name=cfg["name"],
                top_k=cfg["top_k"],
                khgt_dim=cfg["khgt_dim"],
                khgt_dr=cfg["khgt_dr"],
                lr=cfg["lr"],
                clf_type=cfg["clf_type"],
                seed=s,
                X_raw=X_raw,
                y_organs=y_organs,
                expression_df=expression_df,
                gene_cols=gene_cols
            )
            cfg_results.append(res)
            print(f"  > Seed {s:2d}: Holdout Acc = {res['holdout_accuracy']*100:5.2f}% | Macro F1 = {res['holdout_macro_f1']:.4f} | LN Recall = {res['lymph_node_recall']*100:5.2f}% | Gap = {res['generalization_gap']:5.2f}%")

        df_cfg = pd.DataFrame(cfg_results)

        accs = df_cfg["holdout_accuracy"].values * 100
        f1s = df_cfg["holdout_macro_f1"].values
        gaps = df_cfg["generalization_gap"].values
        ln_recs = df_cfg["lymph_node_recall"].values * 100

        # Calculate 95% Confidence Intervals
        acc_mean, acc_std = np.mean(accs), np.std(accs)
        acc_ci = 1.96 * (acc_std / np.sqrt(len(seeds)))

        f1_mean, f1_std = np.mean(f1s), np.std(f1s)
        f1_ci = 1.96 * (f1_std / np.sqrt(len(seeds)))

        all_results.append({
            "Experiment": cfg["name"],
            "Mean_Holdout_Acc_%": acc_mean,
            "Std_Holdout_Acc_%": acc_std,
            "Acc_95%_CI": f"[{acc_mean - acc_ci:.2f}%, {acc_mean + acc_ci:.2f}%]",
            "Mean_Macro_F1": f1_mean,
            "Std_Macro_F1": f1_std,
            "F1_95%_CI": f"[{f1_mean - f1_ci:.4f}, {f1_mean + f1_ci:.4f}]",
            "Mean_Generalization_Gap_%": np.mean(gaps),
            "Mean_Lymph_Node_Recall_%": np.mean(ln_recs)
        })

    df_summary = pd.DataFrame(all_results)
    print("\n==================================================")
    print("REPRODUCTION STUDY SUMMARY TABLE (10 SEEDS REPLICATED)")
    print("==================================================")
    print(df_summary.to_string(index=False))

    os.makedirs("./output/reports", exist_ok=True)
    df_summary.to_csv("./output/reports/reproduction_study_summary.csv", index=False)

    # Plot 10-Seed Reproduction Comparison
    plt.figure(figsize=(10, 6))
    exp_names = ["Exp A (Optuna Final)", "Exp B (Logistic 150)", "Exp C (High-Cap 150)"]
    means = [r["Mean_Holdout_Acc_%"] for r in all_results]
    stds = [r["Std_Holdout_Acc_%"] for r in all_results]

    plt.bar(exp_names, means, yerr=stds, capsize=8, color=["#1f77b4", "#2ca02c", "#d62728"], alpha=0.85)
    plt.title("10-Seed Reproduction & Stability Analysis (Mean Holdout Accuracy ± Std)", fontsize=13, fontweight="bold")
    plt.ylabel("Mean Holdout Accuracy (%)", fontsize=11)
    plt.ylim(50, 100)
    plt.grid(True, linestyle=":", alpha=0.6)
    for i, (m, s) in enumerate(zip(means, stds)):
        plt.text(i, m + s + 1.2, f"{m:.2f}% ± {s:.2f}%", ha="center", fontweight="bold")
    plt.tight_layout()
    plt.savefig("./output/figures/reproduction_study_comparison.png", dpi=300)
    plt.close()

    return df_summary

if __name__ == "__main__":
    run_10_seed_reproduction_study()
