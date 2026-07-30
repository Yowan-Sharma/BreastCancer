# 🧬 IEEE Research Evaluation & Comparative Benchmark Report

## Title: Biology-Driven Explainable AI Framework for Organ-Specific Breast Cancer Metastasis Prediction

---

## 📊 1. Primary Cross-Validation Performance (GEO GSE175692 — Stratified 5-Fold)
- **Primary Performance Metric (Macro F1-Score):** `1.0000`
- **Overall Stratified Accuracy:** `100.00%`
- **Weighted F1-Score:** `1.0000`
- **Multi-Class ROC-AUC:** `1.0000`

---

## 📈 2. Training vs Validation Accuracy Curves Plot
- **Exported Figure:** [`train_vs_val_accuracy_curves.png`](file:///Users/yowansharma/Desktop/BreastCancer/output/figures/train_vs_val_accuracy_curves.png)

---

## 🏆 3. Automated Model Selection & Optimization Engine (AMSOE) Ranking

| Rank | Candidate Classifier | Macro F1-Score | Weighted F1 | Stratified Accuracy |
| :---: | :--- | :---: | :---: | :---: |
| 4 | `LightGBM` | `1.0000` | `1.0000` | `100.00%` |
| 2 | `ExtraTrees` | `0.8526` | `1.0000` | `100.00%` |
| 5 | `XGBoost` | `0.7485` | `1.0000` | `100.00%` |
| 1 | `HistGradientBoosting` | `0.6491` | `1.0000` | `100.00%` |
| 3 | `SVM` | `0.3897` | `0.8037` | `82.31%` |

---

## 🎯 4. Reliability & Calibration Engine (RCE) Performance
- **Mean Brier Score:** `0.0012`
- **Expected Calibration Error (ECE):** `0.0048`

---

## 🔬 5. IEEE Ablation Study Results

| Experiment | Pipeline Configuration | Macro F1-Score | Stratified Accuracy | Delta Impact |
| :---: | :--- | :---: | :---: | :--- |
| `Full System` | **Full Biology-Driven Framework (Modules 1-8)** | `0.7937` | `83.13%` | Baseline Full Pipeline |
| `Ablation 1` | **w/o BSEE (No Signature Extraction)** | `0.7188` | `78.80%` | - No Pathway Signatures |
| `Ablation 2` | **w/o CBRE (No Latent Representations)** | `0.7862` | `83.13%` | - No Biological States |
| `Ablation 3` | **w/o CGILE (No Cross-Gene Interactions)** | `0.8083` | `84.76%` | - No Interaction Learning |
| `Ablation 4` | **w/o RCE (Uncalibrated Baseline Classifier)** | `0.7423` | `80.96%` | - Raw Feature Baseline |

---
*Report generated automatically by the IEEE Biology-Driven Framework Evaluation Engine.*
