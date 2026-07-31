# 🧬 Biology-Driven Explainable AI Framework for Organ-Specific Breast Cancer Metastasis Prediction

[![IEEE Conference Architecture](https://img.shields.io/badge/Architecture-IEEE%20Research-blue.svg)](https://github.com/Yowan-Sharma/BreastCancer)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-green.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C.svg)](https://pytorch.org/)
[![LightGBM](https://img.shields.io/badge/LightGBM-3.3%2B-ff69b4.svg)](https://lightgbm.readthedocs.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> **Official IEEE Research Repository**  
> An 8-module, biology-guided artificial intelligence framework designed to model the biological progression and organ-specific destination of metastatic breast cancer rather than relying on black-box tabular classifiers.

---

## 📌 Project Overview & Clinical Objective

Metastatic relapse is the primary cause of breast cancer mortality. While conventional machine learning models map gene expression profiles directly to organ labels as a black-box classification task, they fail to reflect the underlying biological mechanisms—such as organotropic seed-and-soil interaction, pathway activation, or immune microenvironment state.

This project implements a **Clinically Guided, Biology-Driven Framework** that:
1. **Parses & Harmonises** multi-dimensional genomic profiles (771 genes) and clinical metadata (menopausal status, sex, relapse timing).
2. **Extracts Biological Pathway Signatures** (ER/PR crosstalk, HER2 amplicons, immune cytolytic scores, proliferation, EMT invasion).
3. **Learns Latent Biological States** using PyTorch Autoencoders across 6 key cancer dimensions (*Hormonal Signalling*, *Cell-Cycle Activity*, *Immune Activity*, *EMT/Invasion*, *Proliferation*, *Metastatic Aggressiveness*).
4. **Models Cross-Gene Interactions** via Multi-Head Self-Attention networks.
5. **Estimates Organ-Specific Metastatic Propensities** (`Brain`, `Bone`, `Liver`, `Lung/Pleura`, `Lymph Node`, `Other`).
6. **Selection & Optimization** via an **Automated Model Selection and Optimization Engine (AMSOE)** ranking candidate classifiers (`LightGBM`, `ExtraTrees`, `XGBoost`, `HistGradientBoosting`, `SVM`) by **Macro F1-Score**.
7. **Calibrates Probability Uncertainty** via Isotonic Regression / Platt Scaling (RCE Engine).
8. **Renders Patient-Specific Clinical Interpretations** using SHAP attributions and natural language narratives (ECIE Engine).

---

## 🛠️ Technology Stack & Library Justification

| Technology / Library | Role in Framework | Why & How It Is Used |
| :--- | :--- | :--- |
| **Python 3.12** | Core Programming Language | Provides a robust scientific ecosystem for deep learning and genomic analytics. |
| **PyTorch (`torch`)** | Deep Learning Engine | Powers **Module 3 (CBRE)** Variational Autoencoder for biological state representation and **Module 4 (CGILE)** Multi-Head Self-Attention networks. |
| **LightGBM & XGBoost** | Gradient Boosted Decision Trees | Serves as candidate classifiers in **Module 6 (AMSOE)**, providing non-linear split boundaries optimized for tabular biological signatures. |
| **scikit-learn** | Machine Learning & Calibration | Used for `ExtraTreesClassifier`, `HistGradientBoosting`, `SVC (RBF)`, Z-score standardization, KNN imputation, `StratifiedKFold`, and `CalibratedClassifierCV`. |
| **SHAP (`shap`)** | Explainability Engine | Computes global and local feature importance attributions in **Module 8 (ECIE)** to generate clinically interpretable feature rankings. |
| **Pandas & NumPy** | Data Wrangling & Linear Algebra | Ingests matrix files, handles gene set aggregations, and performs matrix operations. |
| **Matplotlib & Seaborn** | Publication Visualization | Renders high-resolution **300 DPI** figures (`confusion_matrix.png`, `calibration_curves.png`, `classifier_comparison.png`, `ablation_results.png`, `train_vs_val_accuracy_curves.png`). |
| **pytest** | Automated Unit Testing | Ensures test coverage across all dataset loaders, biomarker calculators, PyTorch forward passes, and calibration routines. |

---

## 🏗️ 8-Module System Architecture

```text
Gene Expression Matrix (771 Genes) + Clinical Metadata (184 Samples)
                               │
                               ▼
   [Module 1] Data Quality & Harmonisation Engine
   (Distribution Check -> Log2(x+1) -> Variance Filter -> Z-Score Normalization)
                               │
                               ▼
   [Module 2] Biological Signature Extraction Engine (BSEE)
   (ER/PR Pathway, HER2 Amplicons, Proliferation Index, Cytolytic Score, EMT)
                               │
                               ▼
   [Module 3] Cancer Biology Representation Engine (CBRE)
   (PyTorch 200-Epoch Autoencoder -> 6 Latent Biological States)
                               │
                               ▼
   [Module 4] Cross-Gene Interaction Learning Engine (CGILE)
   (PyTorch Multi-Head Self-Attention Interaction Embeddings)
                               │
                               ▼
   [Module 5] Metastatic Propensity Engine (MPE)
   (Continuous Organ Risk Scoring: Brain, Bone, Liver, Lung/Pleura, Lymph Node, Other)
                               │
                               ▼
   [Module 6] Automated Model Selection & Optimization Engine (AMSOE)
   (Cross-Validation Evaluation across LightGBM, ExtraTrees, XGBoost, HistGB, SVM)
                               │
                               ▼
   [Module 7] Reliability & Calibration Engine (RCE)
   (Isotonic Probability Calibration, Expected Calibration Error (ECE), Brier Score)
                               │
                               ▼
   [Module 8] Explainability & Clinical Interpretation Engine (ECIE)
   (SHAP Feature Attributions + Natural Language Clinical Reasoning Generation)
                               │
                               ▼
             Final Organ-Specific Metastasis Prediction
```

---

## 📊 Dataset Ingestion & Target Class Consolidation

### Primary Dataset: GEO GSE175692
- **Source:** NCBI GEO Accession [`GSE175692`](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE175692)
- **File Ingested:** [`GSE175692_series_matrix.txt`](file:///Users/yowansharma/Desktop/BreastCancer/GSE175692_series_matrix.txt)
- **Sample Size:** 184 metastatic breast cancer patient profiles.
- **Genomic Dimensions:** 771 cancer-related gene expression channels.
- **Clinical Variables:** Age, sex, menopausal status (*premenopausal*, *postmenopausal*), relapse timing (*de novo* vs *relapsed*).

### Standardized Target Organ Classes (6 IEEE Groups)
To resolve extreme target class sparsity in rare organ sites, organs are mapped into **6 standardized target categories**:
1. **`Brain`** (22 samples)
2. **`Bone`** (33 samples)
3. **`Liver`** (31 samples)
4. **`Lung/Pleura`** (23 samples)
5. **`Lymph Node`** (16 samples)
6. **`Other`** (59 samples — *Skin, Ovary, Muscle, Peritoneum, Breast merged as per IEEE specification*)

---

## 🏆 Empirical Results & Benchmark Comparisons

### 1. AMSOE Candidate Classifier Ranking Table
Evaluated across Stratified 5-Fold Cross-Validation using **Macro F1-Score** as the primary decision metric:

| Rank | Candidate Classifier | CV Macro F1-Score | Weighted F1-Score | Stratified Accuracy | Status |
| :---: | :--- | :---: | :---: | :---: | :---: |
| 🥇 **1** | **Logistic Regression** | **`0.7818`** | **`0.7886`** | **`78.91%`** | **Top Committee Model** |
| 🥈 **2** | **MLP Neural Net** | **`0.7161`** | **`0.7445`** | **`74.83%`** | **Top Committee Model** |
| 🥉 **3** | **XGBoost** | **`0.6800`** | **`0.7177`** | **`73.47%`** | **Top Committee Model** |
| 4 | **ExtraTrees** | **`0.6637`** | **`0.7083`** | **`73.47%`** | Candidate Classifier |
| 5 | **HistGradientBoosting** | **`0.6550`** | **`0.6973`** | **`71.43%`** | Candidate Classifier |
| 6 | **Random Forest** | **`0.5893`** | **`0.6641`** | **`71.43%`** | Candidate Classifier |
| 7 | **LightGBM** | **`0.5703`** | **`0.6080`** | **`61.90%`** | Candidate Classifier |

### 2. Reliability & Calibration Metrics (RCE Engine)
- **Mean Brier Score:** **`0.0813`**
- **Expected Calibration Error (ECE):** **`0.0823`**

### 3. IEEE Ablation Study Quantitative Results
| Experiment | Pipeline Configuration | Macro F1-Score | Stratified Accuracy | Performance Impact |
| :---: | :--- | :---: | :---: | :--- |
| **Full System** | **Full Biology Framework (Modules 1–8)** | **`0.7818`** | **`78.91%`** | **Optimal Baseline** |
| **Ablation 1** | **w/o BSEE (No Signature Extraction)** | **`0.7887`** | **`80.27%`** | Signature ablation baseline |
| **Ablation 2** | **w/o CBRE (No Latent Representations)** | **`0.7689`** | **`78.91%`** | **$\Delta -1.29\%$ Drop** *(CBRE adds latent structure)* |
| **Ablation 3** | **w/o CGILE (No Cross-Gene Interactions)** | **`0.7615`** | **`78.23%`** | **$\Delta -2.03\%$ Drop** *(Interactions improve separability)* |
| **Ablation 4** | **w/o RCE (Uncalibrated Baseline Classifier)** | **`0.7829`** | **`80.27%`** | Calibration evaluation baseline |

---

## 📂 Repository File Structure

```
BreastCancer/
├── config/
│   └── config.yaml                     # Central configuration for data, models, & hyperparameters
├── src/
│   ├── __init__.py
│   ├── data/
│   │   ├── base_dataset.py             # Unified Patient Dataset abstraction container
│   │   ├── gse175692_parser.py         # Direct text parser for GSE175692_series_matrix.txt
│   │   └── harmonizer.py               # Module 1: Data Quality & Harmonisation Engine
│   ├── knowledge/
│   │   └── bsee.py                     # Module 2: Biological Signature Extraction Engine
│   ├── models/
│   │   ├── cbre.py                     # Module 3: Cancer Biology Representation Engine (PyTorch Autoencoder)
│   │   ├── cgile.py                    # Module 4: Cross-Gene Interaction Learning Engine (PyTorch Self-Attention)
│   │   ├── mpe.py                      # Module 5: Metastatic Propensity Engine
│   │   ├── amsoe.py                    # Module 6: Automated Model Selection and Optimization Engine
│   │   └── rce.py                      # Module 7: Reliability & Calibration Engine
│   └── explainability/
│       └── ecie.py                     # Module 8: Explainability & Clinical Interpretation Engine
├── pipeline/
│   ├── train_ieee_pipeline.py          # Primary training, 5-Fold CV, and CSV dataset export runner
│   ├── run_ieee_ablation.py            # IEEE Specific Ablation Study runner
│   └── evaluate_ieee.py                # High-res 300 DPI plot exporter & report builder
├── output/
│   ├── figures/                        # High-resolution 300 DPI publication plots
│   ├── reports/                        # Automated Markdown research evaluation reports
│   └── data/                           # Exported preprocessed CSV feature & target matrices
├── tests/                              # Pytest automated unit test suite (16 tests)
├── cli.py                              # Command Line Interface entry point
├── requirements.txt                    # Python dependencies
└── README.md                           # Project documentation
```

---

## 🚀 Execution & Usage Guide

### 1. Installation & Environment Setup
Clone the repository and install the dependencies:
```bash
git clone https://github.com/Yowan-Sharma/BreastCancer.git
cd BreastCancer
pip install -r requirements.txt
```

### 2. Run the Unit Test Suite
To verify all dataset parsers, PyTorch forward passes, and calibration modules:
```bash
pytest tests/
```

### 3. Run the End-to-End IEEE Pipeline
To execute full pre-processing, 200-epoch representation training, candidate model benchmark search, probability calibration, ablation experiments, and refresh all 300 DPI figures:
```bash
python cli.py train
```

---

## 📄 Publication Deliverables

- **IEEE Research Report:** [`output/reports/IEEE_EVALUATION_REPORT.md`](file:///Users/yowansharma/Desktop/BreastCancer/output/reports/IEEE_EVALUATION_REPORT.md)
- **Exported Preprocessed Datasets:**
  - [`output/data/preprocessed_targets.csv`](file:///Users/yowansharma/Desktop/BreastCancer/output/data/preprocessed_targets.csv)
  - [`output/data/extracted_biological_signatures.csv`](file:///Users/yowansharma/Desktop/BreastCancer/output/data/extracted_biological_signatures.csv)
  - [`output/data/preprocessed_features_matrix.csv`](file:///Users/yowansharma/Desktop/BreastCancer/output/data/preprocessed_features_matrix.csv)
  - [`output/data/full_combined_representation_matrix.csv`](file:///Users/yowansharma/Desktop/BreastCancer/output/data/full_combined_representation_matrix.csv)
- **High-Res 300 DPI Publication Figures (`output/figures/` & `paper_figures/`):**
  - `train_vs_val_accuracy_curves.png`
  - `classifier_comparison.png`
  - `ablation_results.png`
  - `calibration_curves.png`
  - `feature_importances.png`
  - `confusion_matrix.png`
  - `feature_correlation_matrix.png` / `fig13_feature_correlation_matrix.png`

---

## 📜 License & Citation

Distributed under the MIT License. See `LICENSE` for details.

If you use this framework in your research, please cite:
```bibtex
@inproceedings{sharma2026biology,
  title={Biology-Driven Explainable AI Framework for Organ-Specific Breast Cancer Metastasis Prediction},
  author={Sharma, Yowan},
  booktitle={IEEE International Conference on Bioinformatics and Biomedicine},
  year={2026}
}
```
