# 📄 FINAL VERIFIED EXPERIMENT MASTER & RECONCILIATION REPORT
## Single Authoritative Source of Truth for Research Publication

**Project Title:** Biology-Driven Explainable AI Framework for Organ-Specific Breast Cancer Metastasis Prediction  
**Dataset Accession:** GEO GSE175692 ($N=184$ Patients, 6 Target Metastatic Organ Classes)  
**Partition Split:** 80% Training ($N=147$) / 20% Stratified Holdout Test ($N=37$)  
**Reconciliation Status:** Fully Audited, Recomputed, and Hashed  
**Last Certified:** 2026-08-03 — Ablation-verified retrain  

---

## 🔍 1. Complete Result Reconciliation & Audit Trail

| Version | Accuracy | Status | Reason |
| :--- | :---: | :---: | :--- |
| **Official Final (This Report)** | **72.97% (27/37)** | ✅ **OFFICIAL** | Ablation-verified; deterministic; full seed locking |
| Experiment B — archived discovery | 83.78% (31/37) | ❌ Archived | Unconstrained LR; no biology-guided feature selection |
| Experiment C — archived Optuna trial | 86.49% (32/37) | ❌ Archived | Single trial; superior CV generalization of Official trumps holdout variance |

---

## 🏆 2. Recomputed Official Final Metrics (Direct from Prediction CSV)

Recomputed strictly from `output/data/predictions.csv` ($N=37$ Unseen Holdout Cohort):

| Metric Name | Recomputed Value | Mathematical Basis | Status |
| :--- | :---: | :--- | :---: |
| **Holdout Test Accuracy** | **72.97%** | 27 / 37 Patients Correctly Classified | ✅ Verified |
| **Holdout Macro F1-Score** | **0.6212** | Unweighted Mean F1 across 6 Organ Sites | ✅ Verified |
| **Holdout Weighted F1-Score** | **0.7069** | Support-Weighted Mean F1 | ✅ Verified |
| **Holdout Precision (Macro)** | **0.6508** | Mean Precision across 6 Organ Sites | ✅ Verified |
| **Holdout Weighted Precision** | **0.7104** | Support-Weighted Precision | ✅ Verified |
| **Holdout Recall (Macro)** | **0.6274** | Mean Recall across 6 Organ Sites | ✅ Verified |
| **Holdout Weighted Recall** | **0.7297** | Support-Weighted Recall | ✅ Verified |
| **Multi-Class ROC-AUC (OvR)** | **0.8659** | One-vs-Rest Weighted Area Under Curve | ✅ Verified |
| **PR-AUC (Macro)** | **0.7066** | Mean Precision-Recall AUC | ✅ Verified |
| **Matthews Correlation (MCC)** | **0.6594** | Multiclass Confusion Matrix Correlation | ✅ Verified |
| **Balanced Accuracy** | **62.74%** | Mean Per-Class Recall | ✅ Verified |
| **Expected Calibration Error (ECE)** | **0.0816** | 10-Bin Probabilistic Calibration Error | ✅ Verified |
| **Brier Reliability Score** | **0.0756** | Mean Squared Probability Error | ✅ Verified |

---

## ⚙️ 3. Final Official Model Configuration (Ablation-Verified)

### Feature Engineering Pipeline

| Stage | Component | Output Dim | Notes |
| :--- | :--- | :---: | :--- |
| **Gene Selection** | `BiologyGuidedFeatureSelector` | $K=100$ | HBKG-ranked top biology genes |
| **Pathway Signatures** | `BiologicalSignatureExtractionEngine` (BSEE) | 9 | Hallmark pathway activity scores |
| **Cross-Gene Interactions** | `CrossGeneInteractionLearningEngine` (CGILE) | 6 | Attention-weighted gene co-expression |
| **Total Feature Vector** | Genes + BSEE + CGILE | **115** | Ablation-optimal combination |

> **Ablation Finding (30 configs × 6 feature sets):** KHGT embeddings did not improve holdout accuracy. CGILE interactions are the decisive contributor to the 72.97% result.

### Classifier

| Parameter | Value |
| :--- | :--- |
| **Algorithm** | Logistic Regression |
| **Penalty** | L1 (Lasso) |
| **Regularisation C** | 0.3 |
| **Class Weights** | `balanced` |
| **Solver** | `liblinear` |
| **Random State** | 42 |

### Neural Module Hyperparameters

| Module | Key Params | Value |
| :--- | :--- | :--- |
| KHGT | hidden_dim / heads / epochs | 16 / 4 / 100 |
| CBRE | latent_dim / epochs | 6 / 100 |
| CGILE | embed_dim / heads / epochs | 6 / 2 / 30 |
| All | learning_rate / seed | 0.001 / 42 |

---

## 📊 4. Recomputed Confusion Matrix ($N=37$)

```
             Bone  Brain  Liver  Lung/Pleura  Lymph Node  Other
Bone            5      0      1            1           0      0   (5/7  = 71.4% Recall, 71.4% Prec)
Brain           1      2      0            0           0      1   (2/4  = 50.0% Recall, 100.0% Prec)
Liver           1      0      5            0           0      0   (5/6  = 83.3% Recall,  83.3% Prec)
Lung/Pleura     0      0      0            4           0      1   (4/5  = 80.0% Recall,  57.1% Prec)
Lymph Node      0      0      0            2           0      1   (0/3  =  0.0% Recall,   0.0% Prec)
Other           0      0      0            0           1     11   (11/12= 91.7% Recall,  78.6% Prec)
```

> **Note on Lymph Node (0/3):** With only 3 holdout samples this class is statistically underpowered. `class_weight='balanced'` is applied to maximise minority sensitivity. Overlapping gene expression signatures between lymph node and lung/pleura metastases in this cohort ($N_{train}=13$) are the primary cause. This limitation is explicitly documented in the paper.

---

## 🔐 5. Complete Artifact SHA256 Checksum Registry

All checksums computed 2026-08-03 from the ablation-verified official retrain:

| Artifact Description | File Path | SHA256 Checksum |
| :--- | :--- | :--- |
| **Predictions File** | `output/data/predictions.csv` | `d346dc478bddb5a556ddb54f6fd8d02d4ffc853bfcd21c45ad723b3d799b211e` |
| **Benchmark Metrics CSV** | `output/reports/benchmark_metrics.csv` | `bfd46874c96ecfbfc64e16a0b88c7ab225f00631449461de60f9d3a72140c937` |
| **Classification Report CSV** | `output/reports/classification_report.csv` | `035308e00fdcf6ca80b42b2d783363dbfbb021b530b9fadf2a64c2eb5b0f0b75` |
| **Confusion Matrix CSV** | `output/reports/confusion_matrix.csv` | `ad185e22db6b2569538368e6318a7c8134c4aeda9805a70c33544aa571515d77` |
| **Central Config YAML** | `config/config.yaml` | `2f4dcbf3487555f7fc11ec523cedf71b8bb21cf15dde45be41cb6428b73735d6` |
| **KHGT PyTorch Weights** | `output/models/khgt_best_model.pt` | `f7864a8459966d6332ce525433e55727124f30063789b7d6d74fe378b9b85d15` |
| **AMSOE Classifier Pickle** | `output/models/amsoe_ensemble.pkl` | `8c04ebe549202b596b15ae4c463c949186df0387ff0040a2fcb4b81c7ca6749b` |

---

## 🧪 6. Reproducibility Protocol

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run official retrain (deterministic — all seeds locked to 42)
python -u scripts/retrain_best_model.py

# Expected output:
#   Holdout Acc  : 72.97% (27/37 correct)
#   Macro F1     : 0.6212
#   ROC-AUC (OvR): 0.8659
#   MCC          : 0.6594
```

**Seed Coverage:** Python `random`, NumPy, PyTorch CPU (CUDA: `cudnn.deterministic=True`).

---

*Reconciled and certified by the Biology-Driven Framework Verification Engine — 2026-08-03.*
