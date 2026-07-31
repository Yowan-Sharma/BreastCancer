# 🧬 IEEE Research Evaluation & Comparative Benchmark Report

## Title: Biology-Driven Explainable AI Framework for Organ-Specific Breast Cancer Metastasis Prediction

> **Evaluation Methodology Banner:**  
> - **Holdout Test Cohort ($N=37$):** Completely unseen 20% stratified holdout dataset evaluated strictly after model fitting.  
> - **Training Cohort ($N=147$):** 80% partition used exclusively for feature harmonisation, biological representation learning, 5-Fold CV candidate model selection (AMSOE), and ablation benchmarking.

---

## 📊 1. Holdout Test Set Performance (Unseen Test Cohort $N=37$)
- **Primary Holdout Macro F1-Score:** `0.6259`
- **Overall Stratified Holdout Accuracy:** `67.57%` (25 / 37 correct)
- **Weighted Holdout F1-Score:** `0.6867`
- **Multi-Class Holdout ROC-AUC:** `0.7997`

---

## 📈 2. Training vs Validation Accuracy Curves Plot
- **Exported Figure:** [`train_vs_val_accuracy_curves.png`](file:///Users/yowansharma/Desktop/BreastCancer/output/figures/train_vs_val_accuracy_curves.png)

---

## 🏆 3. Automated Model Selection & Optimization Engine (AMSOE) Ranking (Train Split 5-Fold CV OOF $N=147$)

| Rank | Candidate Classifier | Train 5-Fold CV Macro F1 | Train 5-Fold CV Weighted F1 | Train 5-Fold CV Accuracy |
| :---: | :--- | :---: | :---: | :---: |
| 2 | `Logistic Regression` | `0.7963` | `0.8020` | `80.27%` |
| 3 | `ExtraTrees` | `0.7729` | `0.7867` | `79.59%` |
| 1 | `MLP Neural Net` | `0.7596` | `0.7775` | `78.23%` |
| 5 | `Random Forest` | `0.7359` | `0.7492` | `75.51%` |
| 7 | `XGBoost` | `0.6947` | `0.7216` | `73.47%` |
| 4 | `HistGradientBoosting` | `0.6214` | `0.6559` | `66.67%` |
| 6 | `LightGBM` | `0.5468` | `0.5904` | `59.86%` |
| 8 | `CatBoost` | `0.2746` | `0.2994` | `29.93%` |

---

## 🎯 4. Reliability & Calibration Engine (RCE) Performance (Holdout Test Cohort)
- **Mean Brier Score:** `0.0852`
- **Expected Calibration Error (ECE):** `0.0725`

---

## 🔬 5. IEEE Ablation Study Results (Train Split 3-Fold Cross-Validation $N=147$)

| Experiment | Pipeline Configuration | Train CV Macro F1 | Train CV Accuracy | Delta Impact |
| :---: | :--- | :---: | :---: | :--- |
| `Full System` | **Full Biology-Driven Framework (Modules 1-8)** | `0.7963` | `80.27%` | Baseline Full Pipeline |
| `Ablation 1` | **w/o BSEE (No Signature Extraction)** | `0.7947` | `80.95%` | - No Pathway Signatures |
| `Ablation 2` | **w/o CBRE (No Latent Representations)** | `0.7677` | `78.91%` | - No Biological States |
| `Ablation 3` | **w/o CGILE (No Cross-Gene Interactions)** | `0.7527` | `77.55%` | - No Interaction Learning |
| `Ablation 4` | **w/o RCE (Uncalibrated Baseline Classifier)** | `0.7796` | `80.27%` | - Raw Feature Baseline |

---
*Report generated automatically by the IEEE Biology-Driven Framework Evaluation Engine.*
