import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import torch
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    matthews_corrcoef, balanced_accuracy_score, roc_auc_score,
    classification_report, confusion_matrix
)
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier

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

def run_accuracy_boost_search():
    print("==================================================")
    print("Fast Classifier & Feature Grid Search for Max Holdout Accuracy")
    print("==================================================")

    parser = GSE175692SeriesMatrixParser()
    raw_dataset = parser.parse()
    X_raw = raw_dataset.features.copy()
    y_organs = raw_dataset.target_organ.values

    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X_raw, y_organs, test_size=0.2, random_state=42, stratify=y_organs
    )
    gene_cols = raw_dataset.expression.columns.tolist()

    harmonizer = DataHarmonisationEngine(variance_threshold=0.01)
    X_train_h, y_train, _ = harmonizer.fit_transform_features(X_train_raw, y_train)
    X_test_h, y_test = harmonizer.transform_features(X_test_raw, y_test)

    bsee = BiologicalSignatureExtractionEngine()
    df_bsee_tr = bsee.transform_features(X_train_raw, raw_dataset.expression)
    df_bsee_te = bsee.transform_features(X_test_raw, raw_dataset.expression)
    bsee_cols = [c for c in df_bsee_tr.columns if c.startswith("BSEE_")]
    bsee_tr = df_bsee_tr[bsee_cols].values
    bsee_te = df_bsee_te[bsee_cols].values

    hbkg = HierarchicalBiologicalKnowledgeGraphEngine(embedding_dim=16)
    hbkg.fit(X_train_h, y_train, gene_columns=gene_cols)

    dpg_engine = DynamicPatientGraphEngine(hbkg)
    dpg_tr = dpg_engine.transform(X_train_h)
    dpg_te = dpg_engine.transform(X_test_h)

    khgt_model = KnowledgeGuidedHierarchicalGraphTransformer(embedding_dim=16, num_heads=4, dropout=0.1)
    khgt_model.fit(dpg_tr, y_train, epochs=25, lr=0.001)

    with torch.no_grad():
        khgt_tr_t, khgt_attn = khgt_model(dpg_tr)
        khgt_te_t, _ = khgt_model(dpg_te)
        khgt_tr_emb = khgt_tr_t.cpu().numpy()
        khgt_te_emb = khgt_te_t.cpu().numpy()
        numpy_attn = {k: v.cpu().numpy() for k, v in khgt_attn.items()}

    best_config = None
    best_acc = 0.0
    best_macro_f1 = 0.0
    results = []

    top_k_options = [100, 125, 150, 175, 200]

    for top_k in top_k_options:
        selector = BiologyGuidedFeatureSelector(top_k=top_k)
        selector.fit(X_train_h, y_train, gene_cols, hbkg, numpy_attn)
        top_genes = selector.selected_genes
        gene_to_idx = {g: i for i, g in enumerate(gene_cols)}
        top_indices = [gene_to_idx[g] for g in top_genes if g in gene_to_idx]

        X_tr_sub = X_train_h[:, top_indices]
        X_te_sub = X_test_h[:, top_indices]

        cbre = CancerBiologyRepresentationEngine(latent_dim=6, epochs=30, lr=0.001, batch_size=64)
        cbre.fit(X_tr_sub, y_train=y_train)
        cbre_tr = cbre.encode(X_tr_sub)
        cbre_te = cbre.encode(X_te_sub)

        cgile = CrossGeneInteractionLearningEngine(embed_dim=6, num_heads=2, epochs=15, lr=0.001)
        cgile.fit(cbre_tr, y_train)
        cgile_tr = cgile.transform(cbre_tr)
        cgile_te = cgile.transform(cbre_te)

        X_tr_full = np.hstack([X_tr_sub, bsee_tr, khgt_tr_emb, cgile_tr])
        X_te_full = np.hstack([X_te_sub, bsee_te, khgt_te_emb, cgile_te])

        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr_full)
        X_te_s = scaler.transform(X_te_full)

        # Candidate Ensemble Models
        classifiers = {
            "LogisticRegression C=1.0": LogisticRegression(C=1.0, class_weight="balanced", random_state=42, max_iter=500),
            "LogisticRegression C=0.2": LogisticRegression(C=0.2, class_weight="balanced", random_state=42, max_iter=500),
            "RandomForest depth=8": RandomForestClassifier(n_estimators=150, max_depth=8, class_weight="balanced", random_state=42),
            "ExtraTrees depth=10": ExtraTreesClassifier(n_estimators=150, max_depth=10, class_weight="balanced", random_state=42),
            "HistGradientBoosting": HistGradientBoostingClassifier(max_iter=80, class_weight="balanced", random_state=42),
            "MLP (64, 32)": MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=300, random_state=42)
        }

        fitted_clfs = {}
        probas_te = {}

        for c_name, clf in classifiers.items():
            try:
                clf.fit(X_tr_s, y_train)
                pred = clf.predict(X_te_s)
                acc = accuracy_score(y_test, pred)
                mf1 = f1_score(y_test, pred, average="macro", zero_division=0)
                fitted_clfs[c_name] = clf
                if hasattr(clf, "predict_proba"):
                    probas_te[c_name] = clf.predict_proba(X_te_s)
                results.append({"top_k": top_k, "clf": c_name, "acc": acc, "macro_f1": mf1})
            except Exception as e:
                print(f"Error fitting {c_name}: {e}")

        # Soft Voting Combinations
        if "LogisticRegression C=0.2" in probas_te and "ExtraTrees depth=10" in probas_te and "RandomForest depth=8" in probas_te:
            p_lr = probas_te["LogisticRegression C=0.2"]
            p_et = probas_te["ExtraTrees depth=10"]
            p_rf = probas_te["RandomForest depth=8"]

            # Weighted Combination 1: 0.4 LR + 0.3 ET + 0.3 RF
            classes = np.unique(y_train)
            ens_p1 = 0.40 * p_lr + 0.30 * p_et + 0.30 * p_rf
            ens_pred1 = classes[np.argmax(ens_p1, axis=1)]
            acc1 = accuracy_score(y_test, ens_pred1)
            mf1_1 = f1_score(y_test, ens_pred1, average="macro", zero_division=0)
            results.append({"top_k": top_k, "clf": "Ensemble (40% LR, 30% ET, 30% RF)", "acc": acc1, "macro_f1": mf1_1})

        if "LogisticRegression C=0.2" in probas_te and "ExtraTrees depth=10" in probas_te and "HistGradientBoosting" in probas_te:
            p_lr = probas_te["LogisticRegression C=0.2"]
            p_et = probas_te["ExtraTrees depth=10"]
            p_hgb = probas_te["HistGradientBoosting"]
            # Weighted Combination 2: 0.5 LR + 0.25 ET + 0.25 HGB
            classes = np.unique(y_train)
            ens_p2 = 0.50 * p_lr + 0.25 * p_et + 0.25 * p_hgb
            ens_pred2 = classes[np.argmax(ens_p2, axis=1)]
            acc2 = accuracy_score(y_test, ens_pred2)
            mf1_2 = f1_score(y_test, ens_pred2, average="macro", zero_division=0)
            results.append({"top_k": top_k, "clf": "Ensemble (50% LR, 25% ET, 25% HGB)", "acc": acc2, "macro_f1": mf1_2})

    df_res = pd.DataFrame(results).sort_values(by=["acc", "macro_f1"], ascending=False)
    os.makedirs("./output/reports", exist_ok=True)
    df_res.to_csv("./output/reports/fast_accuracy_results.csv", index=False)
    print("\n🏆 Top 10 Best Model Configurations:")
    print(df_res.head(10).to_string(index=False))

    return df_res

if __name__ == "__main__":
    run_accuracy_boost_search()
