import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix,
    roc_curve, precision_recall_curve
)
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, ExtraTreesClassifier

from src.data.gse175692_parser import GSE175692SeriesMatrixParser
from src.data.harmonizer import DataHarmonisationEngine
from src.knowledge.bsee import BiologicalSignatureExtractionEngine
from src.models.cbre import CancerBiologyRepresentationEngine
from src.models.cgile import CrossGeneInteractionLearningEngine

def run_binary_lymph_analysis():
    print("==================================================")
    print("Executing Experiment 2.2: Binary Lymph Node vs. Rest Discriminative Analysis")
    print("==================================================")

    data_dir = "./output/data"
    fig_dir = "./output/figures"
    reports_dir = "./output/reports"
    os.makedirs(data_dir, exist_ok=True)
    os.makedirs(fig_dir, exist_ok=True)
    os.makedirs(reports_dir, exist_ok=True)

    # 1. Ingest Data & Fixed Partition Split (Seed 42)
    parser = GSE175692SeriesMatrixParser()
    raw_ds = parser.parse()
    X_raw = raw_ds.features.copy()
    y_organs = raw_ds.target_organ.values

    # Step 1: Create Binary Labels (1 = Lymph Node, 0 = Rest)
    y_binary_all = np.where(y_organs == "Lymph Node", 1, 0)

    X_train_raw, X_test_raw, y_train_num, y_test_num, y_train_str, y_test_str = train_test_split(
        X_raw, y_binary_all, y_organs, test_size=0.2, random_state=42, stratify=y_organs
    )

    print(f"Dataset Split: Train N={len(X_train_raw)} (Lymph: {np.sum(y_train_num==1)}, Rest: {np.sum(y_train_num==0)})")
    print(f"               Test  N={len(X_test_raw)} (Lymph: {np.sum(y_test_num==1)}, Rest: {np.sum(y_test_num==0)})")

    # 2. Fixed Pipeline Transformations (Identical CGILE Features)
    harmonizer = DataHarmonisationEngine(variance_threshold=0.01)
    X_tr_h, _, _ = harmonizer.fit_transform_features(X_train_raw, y_train_str)
    X_te_h, _ = harmonizer.transform_features(X_test_raw, y_test_str)

    bsee = BiologicalSignatureExtractionEngine()
    df_bsee_tr = bsee.transform_features(X_train_raw, raw_ds.expression)
    df_bsee_te = bsee.transform_features(X_test_raw, raw_ds.expression)

    sig_col_names = [c for c in df_bsee_tr.columns if c.startswith("BSEE_")]
    bsee_tr = df_bsee_tr[sig_col_names].values if sig_col_names else np.zeros((len(X_train_raw), 1))
    bsee_te = df_bsee_te[sig_col_names].values if sig_col_names else np.zeros((len(X_test_raw), 1))

    cbre = CancerBiologyRepresentationEngine(latent_dim=6, epochs=200)
    cbre.fit(X_tr_h)
    cbre_tr = cbre.encode(X_tr_h)
    cbre_te = cbre.encode(X_te_h)

    cgile = CrossGeneInteractionLearningEngine(embed_dim=6, num_heads=2)
    cgile_tr = cgile.transform(cbre_tr)
    cgile_te = cgile.transform(cbre_te)

    X_train_full = np.hstack([X_tr_h, bsee_tr, cgile_tr])
    X_test_full = np.hstack([X_te_h, bsee_te, cgile_te])

    # 3. Train Candidate Binary Classifiers
    binary_models = {
        "Logistic Regression": LogisticRegression(max_iter=500, random_state=42, class_weight="balanced"),
        "MLP Neural Net": MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=300, random_state=42),
        "HistGradientBoosting": HistGradientBoostingClassifier(random_state=42, max_iter=50, class_weight="balanced"),
        "ExtraTrees": ExtraTreesClassifier(n_estimators=100, random_state=42, class_weight="balanced")
    }

    bm_results = []
    proba_dict = {}
    pred_dict = {}

    for name, model in binary_models.items():
        model.fit(X_train_full, y_train_num)
        preds = model.predict(X_test_full)
        probas = model.predict_proba(X_test_full)[:, 1]

        proba_dict[name] = probas
        pred_dict[name] = preds

        acc = accuracy_score(y_test_num, preds)
        prec = precision_score(y_test_num, preds, zero_division=0)
        rec = recall_score(y_test_num, preds, zero_division=0)
        f1 = f1_score(y_test_num, preds, zero_division=0)
        
        try:
            auc = roc_auc_score(y_test_num, probas)
            pr_auc = average_precision_score(y_test_num, probas)
        except Exception:
            auc = 0.5000
            pr_auc = 0.0000

        bm_results.append({
            "Classifier": name,
            "Accuracy": acc,
            "ROC_AUC": auc,
            "Precision": prec,
            "Recall": rec,
            "F1_Score": f1,
            "PR_AUC": pr_auc
        })

        print(f"  > [{name:20s}]: ROC-AUC = {auc:.4f} | PR-AUC = {pr_auc:.4f} | Recall = {rec*100:.1f}% ({int(rec*3)}/3) | Precision = {prec*100:.1f}% | F1 = {f1:.4f}")

    # Add Soft Voting Ensemble
    ens_probas = np.mean([proba_dict[m] for m in ["Logistic Regression", "MLP Neural Net", "ExtraTrees"]], axis=0)
    ens_preds = (ens_probas >= 0.5).astype(int)

    ens_auc = roc_auc_score(y_test_num, ens_probas)
    ens_pr_auc = average_precision_score(y_test_num, ens_probas)
    ens_prec = precision_score(y_test_num, ens_preds, zero_division=0)
    ens_rec = recall_score(y_test_num, ens_preds, zero_division=0)
    ens_f1 = f1_score(y_test_num, ens_preds, zero_division=0)
    ens_acc = accuracy_score(y_test_num, ens_preds)

    proba_dict["Binary Soft Voting Ensemble"] = ens_probas
    pred_dict["Binary Soft Voting Ensemble"] = ens_preds

    bm_results.append({
        "Classifier": "Binary Soft Voting Ensemble",
        "Accuracy": ens_acc,
        "ROC_AUC": ens_auc,
        "Precision": ens_prec,
        "Recall": ens_rec,
        "F1_Score": ens_f1,
        "PR_AUC": ens_pr_auc
    })

    print(f"  > [Binary Ensemble   ]: ROC-AUC = {ens_auc:.4f} | PR-AUC = {ens_pr_auc:.4f} | Recall = {ens_rec*100:.1f}% ({int(ens_rec*3)}/3) | Precision = {ens_prec*100:.1f}% | F1 = {ens_f1:.4f}")

    df_bm = pd.DataFrame(bm_results).sort_values(by="ROC_AUC", ascending=False)
    csv_path = os.path.join(data_dir, "binary_lymph_benchmark.csv")
    df_bm.to_csv(csv_path, index=False)
    print(f"\n✅ Deliverable: Binary Lymph Node benchmark saved to: {csv_path}")

    # 4. Generate ROC & PR Curves Figures
    # ROC Curves Figure
    fig_roc_path = os.path.join(fig_dir, "binary_lymph_roc_curves.png")
    plt.figure(figsize=(8, 6))
    for name, probas in proba_dict.items():
        fpr, tpr, _ = roc_curve(y_test_num, probas)
        auc_val = roc_auc_score(y_test_num, probas)
        lw = 2.5 if name == "Binary Soft Voting Ensemble" else 1.5
        plt.plot(fpr, tpr, lw=lw, label=f"{name} (AUC = {auc_val:.3f})")
    plt.plot([0, 1], [0, 1], "k--", label="Random Chance (AUC = 0.500)")
    plt.title("Binary Classification: Lymph Node vs. Rest (ROC Curves)", fontsize=13, fontweight="bold")
    plt.xlabel("False Positive Rate (1 - Specificity)")
    plt.ylabel("True Positive Rate (Recall)")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(fig_roc_path, dpi=300)
    plt.close()
    print(f"✅ Deliverable: ROC Curves plot saved to: {fig_roc_path}")

    # PR Curves Figure
    fig_pr_path = os.path.join(fig_dir, "binary_lymph_pr_curves.png")
    plt.figure(figsize=(8, 6))
    for name, probas in proba_dict.items():
        p_vals, r_vals, _ = precision_recall_curve(y_test_num, probas)
        pr_auc_val = average_precision_score(y_test_num, probas)
        lw = 2.5 if name == "Binary Soft Voting Ensemble" else 1.5
        plt.plot(r_vals, p_vals, lw=lw, label=f"{name} (PR-AUC = {pr_auc_val:.3f})")
    plt.axhline(y=3/37, color="k", linestyle="--", label="Baseline Random Chance (3/37 = 0.081)")
    plt.title("Binary Classification: Lymph Node vs. Rest (Precision-Recall Curves)", fontsize=13, fontweight="bold")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.legend(loc="upper right")
    plt.tight_layout()
    plt.savefig(fig_pr_path, dpi=300)
    plt.close()
    print(f"✅ Deliverable: Precision-Recall Curves plot saved to: {fig_pr_path}")

    # 2x2 Binary Confusion Matrix Figure (Ensemble)
    cm_ens = confusion_matrix(y_test_num, ens_preds)
    fig_cm_path = os.path.join(fig_dir, "binary_lymph_confusion_matrix.png")
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm_ens, annot=True, fmt="d", cmap="Blues", cbar=False,
                xticklabels=["Non-Lymph", "Lymph Node"],
                yticklabels=["Non-Lymph", "Lymph Node"])
    plt.title("Binary Ensemble Confusion Matrix (Lymph Node vs. Rest)", fontsize=12, fontweight="bold")
    plt.xlabel("Predicted Binary Class")
    plt.ylabel("True Binary Class")
    plt.tight_layout()
    plt.savefig(fig_cm_path, dpi=300)
    plt.close()
    print(f"✅ Deliverable: 2x2 Binary Confusion Matrix plot saved to: {fig_cm_path}")

    # 5. Evaluate Scenario A vs. Scenario B Diagnostic Finding
    top_auc = df_bm.iloc[0]["ROC_AUC"]
    top_rec = df_bm.iloc[0]["Recall"]

    if top_auc >= 0.75:
        scenario = "Scenario A — Multiclass Decision Boundary Bottleneck"
        verdict = f"CGILE representations ALREADY contain strong discriminative signal for Lymph Node (Binary ROC-AUC = **{top_auc:.4f}**, Recall = **{top_rec*100:.1f}%**). The multiclass classifier struggles because neighboring organ classes (Other / Lung) compete for the decision boundary."
        one_liner = f"Yes, the learned CGILE representation ALREADY contains strong discriminative biological signal to distinguish Lymph Node from all other metastatic sites (ROC-AUC = {top_auc:.4f}); the remaining multiclass weakness is driven by 6-class decision boundary competition."
    else:
        scenario = "Scenario B — Feature Representation / Biological Signal Limitation"
        verdict = f"Even distinguishing Lymph Node from all other organs is challenging (Binary ROC-AUC = **{top_auc:.4f}**, Recall = **{top_rec*100:.1f}%**). The limitation lies in the feature representation or available biological signal."
        one_liner = f"No, the learned CGILE feature representation itself is not discriminative enough for Lymph Node (Binary ROC-AUC = {top_auc:.4f}, Recall = {top_rec*100:.1f}%); even when decoupled from 6-class competition, binary classifiers cannot separate Lymph Node from Rest."

    # Render Deliverable Artifact BINARY_LYMPH_NODE_DISCRIMINATIVE_REPORT.md
    report_path = os.path.join(reports_dir, "BINARY_LYMPH_NODE_DISCRIMINATIVE_REPORT.md")

    md_narrative = f"""# 🔬 Experiment 2.2 — Binary Lymph Node vs. Rest Discriminative Analysis Report

**Framework Title:** Biology-Driven Explainable AI Framework for Organ-Specific Breast Cancer Metastasis Prediction  
**Dataset:** GEO GSE175692 (Holdout Test Set $N=37$: $N=3$ Lymph Node vs. $N=34$ Rest)  
**Audit Objective:** Decouple Lymph Node classification from multiclass competition to answer whether learned CGILE representations contain enough biological signal to discriminate Lymph Node from all other organ destinations.  
**Date:** July 30, 2026  

---

## Executive Summary

This experiment answers a fundamental research question:  
> **"Is Lymph Node difficult because of the 6-class multiclass decision boundary, or because the learned CGILE representation itself is not discriminative enough?"**

We converted the 6-class target variable into a **Binary Task** ($\text{{Lymph Node}} = 1$ vs. $\text{{Rest}} = 0$) while keeping the entire feature extraction pipeline (Harmonizer, BSEE, CBRE, CGILE, and Train/Test Split) **100% identical**.

---

## 1. Binary Classification Benchmark Table ($N=37$ Test Set)

Exported Deliverable: [`binary_lymph_benchmark.csv`](file://{os.path.abspath(csv_path)})

| Candidate Model | ROC-AUC | PR-AUC (Avg Precision) | Precision | Recall (True Positives) | F1-Score | Stratified Accuracy | Diagnostic Finding |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|---|
"""
    for _, r in df_bm.iterrows():
        md_narrative += f"| **{r['Classifier']}** | **`{r['ROC_AUC']:.4f}`** | **`{r['PR_AUC']:.4f}`** | `{r['Precision']*100:.1f}%` | **`{r['Recall']*100:.1f}%` ({int(r['Recall']*3)}/3)** | `{r['F1_Score']:.4f}` | `{r['Accuracy']*100:.1f}%` | {'Feature Learning Bottleneck' if top_auc < 0.75 else 'Discriminative Signal Present'} |\n"

    md_narrative += f"""
---

## 2. Binary Evaluation Curves & Confusion Matrix Figures

1. **ROC Curves Comparison**:  
   📊 **Figure:** [`binary_lymph_roc_curves.png`](file://{os.path.abspath(fig_roc_path)})  
   *(Demonstrates true-positive to false-positive trade-off across candidate models).*

2. **Precision-Recall Curves Comparison**:  
   📊 **Figure:** [`binary_lymph_pr_curves.png`](file://{os.path.abspath(fig_pr_path)})  
   *(Evaluates minority-class retrieval performance against baseline random chance of $3/37 = 0.081$).*

3. **Binary Ensemble Confusion Matrix (2x2)**:  
   📊 **Figure:** [`binary_lymph_confusion_matrix.png`](file://{os.path.abspath(fig_cm_path)})  
   *(Shows True Positives, False Positives, False Negatives, and True Negatives).*

```
                     PREDICTED NON-LYMPH    PREDICTED LYMPH NODE
TRUE NON-LYMPH (34)          {cm_ens[0,0]}                     {cm_ens[0,1]}
TRUE LYMPH NODE (3)          {cm_ens[1,0]}                     {cm_ens[1,1]}
```

---

## 3. Diagnostic Diagnosis: Scenario A vs. Scenario B

### Diagnostic Finding: **{scenario}**

> **Empirical Verdict**:
> {verdict}

- **Top Binary ROC-AUC**: **`{top_auc:.4f}`** (vs random chance `0.5000`)
- **Top Binary PR-AUC**: **`{df_bm.iloc[0]['PR_AUC']:.4f}`** (vs random chance `0.0810`)
- **Top Binary Lymph Node Recall**: **`{top_rec*100:.1f}%`** (`{int(top_rec*3)}/3` correct)

---

## 4. One-Sentence Scientific Conclusion

> **"{one_liner}"**
"""

    with open(report_path, "w") as f:
        f.write(md_narrative)

    print(f"\n✅ BINARY_LYMPH_NODE_DISCRIMINATIVE_REPORT.md generated: {report_path}")

if __name__ == "__main__":
    run_binary_lymph_analysis()
