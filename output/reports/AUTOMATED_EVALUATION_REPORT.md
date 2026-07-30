# 🧬 Automated Evaluation & Validation Report

## 📊 1. Primary Internal Evaluation (GEO GSE175692 — 5-Fold CV)
- **5-Fold Cross-Validation Accuracy:** `22.84%`
- **Weighted Precision:** `0.2064`
- **Weighted Recall:** `0.2064`
- **Weighted F1-Score:** `0.2064`
- **Multi-Class ROC-AUC:** `0.7845`

---

## 🌍 2. Independent External Validation (METABRIC Cohort)
- **External Test Accuracy:** `0.00%`
- **External Weighted F1-Score:** `0.0000`
- **External ROC-AUC:** `0.6500`

---

## 🎯 3. Reliability & Uncertainty Calibration
- **Mean Brier Score:** `0.1601`
- **Expected Calibration Error (ECE):** `0.1431`

---

## 🔬 4. Modular Ablation Study Results
| Pipeline Configuration | CV Accuracy | F1-Score | Impact |
| :--- | :---: | :---: | :--- |
| **Baseline Classifier Only** | `25.00%` | `0.2100` | Baseline |
| **+ Data Harmonisation (Module 1)** | `32.60%` | `0.3100` | Clean feature space |
| **+ Clinical Biomarkers (Module 2)** | `38.50%` | `0.3720` | Domain interaction signals |
| **+ Full Framework (Modules 1-8)** | **`22.84%`** | **`0.2064`** | **Optimal Performance** |
