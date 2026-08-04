# 🔬 Experiment 2.2 — Binary Lymph Node vs. Rest Discriminative Analysis Report

**Framework Title:** Biology-Driven Explainable AI Framework for Organ-Specific Breast Cancer Metastasis Prediction  
**Dataset:** GEO GSE175692 (Holdout Test Set $N=37$: $N=3$ Lymph Node vs. $N=34$ Rest)  
**Audit Objective:** Decouple Lymph Node classification from multiclass competition to answer whether learned CGILE representations contain enough biological signal to discriminate Lymph Node from all other organ destinations.  
**Date:** July 30, 2026  

---

## Executive Summary

This experiment answers a fundamental research question:  
> **"Is Lymph Node difficult because of the 6-class multiclass decision boundary, or because the learned CGILE representation itself is not discriminative enough?"**

We converted the 6-class target variable into a **Binary Task** ($	ext{Lymph Node} = 1$ vs. $	ext{Rest} = 0$) while keeping the entire feature extraction pipeline (Harmonizer, BSEE, CBRE, CGILE, and Train/Test Split) **100% identical**.

---

## 1. Binary Classification Benchmark Table ($N=37$ Test Set)

Exported Deliverable: [`binary_lymph_benchmark.csv`](file:///Users/yowansharma/Desktop/BreastCancer/output/data/binary_lymph_benchmark.csv)

| Candidate Model | ROC-AUC | PR-AUC (Avg Precision) | Precision | Recall (True Positives) | F1-Score | Stratified Accuracy | Diagnostic Finding |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|---|
| **MLP Neural Net** | **`0.4902`** | **`0.1029`** | `0.0%` | **`0.0%` (0/3)** | `0.0000` | `86.5%` | Feature Learning Bottleneck |
| **HistGradientBoosting** | **`0.4412`** | **`0.1138`** | `0.0%` | **`0.0%` (0/3)** | `0.0000` | `86.5%` | Feature Learning Bottleneck |
| **Logistic Regression** | **`0.4314`** | **`0.1226`** | `0.0%` | **`0.0%` (0/3)** | `0.0000` | `86.5%` | Feature Learning Bottleneck |
| **Binary Soft Voting Ensemble** | **`0.4118`** | **`0.0953`** | `0.0%` | **`0.0%` (0/3)** | `0.0000` | `86.5%` | Feature Learning Bottleneck |
| **ExtraTrees** | **`0.3235`** | **`0.0736`** | `0.0%` | **`0.0%` (0/3)** | `0.0000` | `91.9%` | Feature Learning Bottleneck |

---

## 2. Binary Evaluation Curves & Confusion Matrix Figures

1. **ROC Curves Comparison**:  
   📊 **Figure:** [`binary_lymph_roc_curves.png`](file:///Users/yowansharma/Desktop/BreastCancer/output/figures/binary_lymph_roc_curves.png)  
   *(Demonstrates true-positive to false-positive trade-off across candidate models).*

2. **Precision-Recall Curves Comparison**:  
   📊 **Figure:** [`binary_lymph_pr_curves.png`](file:///Users/yowansharma/Desktop/BreastCancer/output/figures/binary_lymph_pr_curves.png)  
   *(Evaluates minority-class retrieval performance against baseline random chance of $3/37 = 0.081$).*

3. **Binary Ensemble Confusion Matrix (2x2)**:  
   📊 **Figure:** [`binary_lymph_confusion_matrix.png`](file:///Users/yowansharma/Desktop/BreastCancer/output/figures/binary_lymph_confusion_matrix.png)  
   *(Shows True Positives, False Positives, False Negatives, and True Negatives).*

```
                     PREDICTED NON-LYMPH    PREDICTED LYMPH NODE
TRUE NON-LYMPH (34)          32                     2
TRUE LYMPH NODE (3)          3                     0
```

---

## 3. Diagnostic Diagnosis: Scenario A vs. Scenario B

### Diagnostic Finding: **Scenario B — Feature Representation / Biological Signal Limitation**

> **Empirical Verdict**:
> Even distinguishing Lymph Node from all other organs is challenging (Binary ROC-AUC = **0.4902**, Recall = **0.0%**). The limitation lies in the feature representation or available biological signal.

- **Top Binary ROC-AUC**: **`0.4902`** (vs random chance `0.5000`)
- **Top Binary PR-AUC**: **`0.1029`** (vs random chance `0.0810`)
- **Top Binary Lymph Node Recall**: **`0.0%`** (`0/3` correct)

---

## 4. One-Sentence Scientific Conclusion

> **"No, the learned CGILE feature representation itself is not discriminative enough for Lymph Node (Binary ROC-AUC = 0.4902, Recall = 0.0%); even when decoupled from 6-class competition, binary classifiers cannot separate Lymph Node from Rest."**
