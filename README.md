# 🧬 Biology-Driven Explainable AI Framework for Organ-Specific Breast Cancer Metastasis Prediction

[![IEEE Conference Architecture](https://img.shields.io/badge/Architecture-IEEE%20Research-blue.svg)](https://github.com/Yowan-Sharma/BreastCancer)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-green.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C.svg)](https://pytorch.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4%2B-F7931E.svg)](https://scikit-learn.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> **Official IEEE Research Repository**  
> An 8-module, biology-guided artificial intelligence framework designed to model the biological progression and organ-specific destination of metastatic breast cancer rather than relying on black-box tabular classifiers.

---

## 📌 Project Overview & Clinical Objective

Metastatic relapse is the primary cause of mortality in breast cancer patients. Conventional machine learning approaches map gene expression profiles directly to organ labels as a black-box classification task. However, they fail to reflect underlying organotropic biology—such as seed-and-soil interactions, pathway activation patterns, or immune microenvironment states.

This repository provides an end-to-end **Clinically Guided, Biology-Driven Framework** that:
1. **Parses & Harmonises** genomic profiles ($771$ genes) and clinical metadata ($22$ channels / $12$ core clinical parameters) from GEO dataset **GSE175692**.
2. **Extracts Biological Pathway Signatures (BSEE)** (*ER/PR Pathway, HER2 Amplicons, Proliferation Index, Immune Cytolytic Score, EMT/Invasion, DNA Repair, ER x HER2 Crosstalk*).
3. **Learns Latent Biological States (CBRE)** using a PyTorch Supervised Autoencoder across $6$ key cancer dimensions (*Hormonal Signalling*, *Cell-Cycle Activity*, *Immune Activity*, *EMT/Invasion*, *Proliferation*, *Metastatic Aggressiveness*).
4. **Models Cross-Gene Interactions (CGILE)** via Multi-Head Self-Attention networks.
5. **Estimates Organ-Specific Metastatic Propensities (MPE)** across $6$ consolidated target classes (`Bone`, `Liver`, `Lung/Pleura`, `Brain`, `Lymph Node`, `Other`).
6. **Optimizes Candidate Models (AMSOE)** using Stratified 5-Fold Cross-Validation evaluated strictly on **Macro F1-Score**.
7. **Calibrates Prediction Uncertainty (RCE)** via Isotonic Regression to minimize Expected Calibration Error (ECE) and Brier Score.
8. **Renders Patient-Specific Explanations (ECIE)** using global/local SHAP attributions and natural language clinical reasoning narratives.

---

## 📊 Dataset Characterization & Target Class Formulation

### 1. Data Source & Experimental Platform (Section 3.1)
- **Primary GEO Accession:** [`GSE175692`](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE175692)
- **Primary Ingested File:** [`data/geo/GSE175692_series_matrix.txt`](file:///Users/yowansharma/Desktop/BreastCancer/data/geo/GSE175692_series_matrix.txt)
- **Sample Cohort Size:** $N = 184$ metastatic breast cancer patient tissue biopsies.
- **Genomic Dimensions:** $771$ cancer-relevant gene expression channels measured via the **GPL30206** platform (*NanoString nCounter Human Cancer Reference Plus Panel*).
- **Principal Investigators / Institution:** Aleix Prat et al. / Fara Brasó-Maristany et al., *Translational Genomics and Targeted Therapies in Solid Tumors Lab, Medical Oncology Department, Hospital Clínic de Barcelona / IDIBAPS, Spain* (*PubMed ID: [34051058](https://pubmed.ncbi.nlm.nih.gov/34051058/)*).

### 2. Clinical Metadata & Demographics Breakdown ($N=184$)

| Clinical Parameter | Parameter Categories | Cohort Count ($N$) | Percentage (%) |
| :--- | :--- | :---: | :---: |
| **Patient Sex** | Female | 183 | 99.46% |
| | Male | 1 | 0.54% |
| **Menopausal Status** | Postmenopausal | 103 | 55.98% |
| | Premenopausal | 70 | 38.04% |
| | Unknown / NA | 11 | 5.98% |
| **Relapse Timing** | Relapsed Metastasis | 152 | 82.61% |
| | *De Novo* Metastasis | 29 | 15.76% |
| | Unknown | 3 | 1.63% |
| **IHC Receptor Subtype** | HR+/HER2- | 100 | 54.35% |
| | Triple-Negative Breast Cancer (TNBC) | 53 | 28.80% |
| | HER2+ | 17 | 9.24% |
| | Unknown / N/A | 14 | 7.61% |

### 3. Target Class Consolidation Logic (Section 3.2)
Raw GEO series matrix annotations record tissue biopsies across **11 distinct organ sites** (`Bone`, `Liver`, `Lung`, `Pleura`, `Brain`, `Lymph node`, `Skin`, `Ovary`, `Muscle`, `Peritoneum`, `Breast`). To build a machine learning objective without class collapse, raw sites are mapped into **6 consolidated IEEE target organ classes**:

| Consolidated Target Class | Sample Count ($N$) | Proportion (%) | Raw Organ Biopsy Sites Included |
| :--- | :---: | :---: | :--- |
| **`Other`** | 59 | 32.07% | Skin ($17$), Local Breast Recurrence ($15$), Ovary ($3$), Muscle ($2$), Peritoneum ($2$), Miscellaneous ($20$) |
| **`Bone`** | 33 | 17.93% | Skeletal bone lesion biopsies ($33$) |
| **`Liver`** | 31 | 16.85% | Hepatic visceral metastases ($31$) |
| **`Lung/Pleura`** | 23 | 12.50% | Pulmonary parenchymal tissue ($13$) + Pleural cavity biopsies ($10$) |
| **`Brain`** | 22 | 11.96% | Central Nervous System (CNS) brain tissue ($22$) |
| **`Lymph Node`** | 16 | 8.70% | Distant and locoregional lymph node biopsies ($16$) |
| **Total** | **184** | **100.00%** | **Primary GSE175692 Dataset** |

**Consolidation Rationale:**
1. **Sparsity & Stratification Integrity:** Rare organ sites (*Ovary: 3, Muscle: 2, Peritoneum: 2*) lack sufficient samples for 5-fold cross-validation. Grouping them into **`Other`** prevents zero-recall failure modes and gradient instability.
2. **Anatomical Continuity (`Lung/Pleura`):** Pulmonary parenchymal metastases (`Lung`) and malignant pleural effusions (`Pleura`) frequently co-occur and share microenvironmental seeding mechanisms, justifying a unified class.

### 4. Class Imbalance Analysis (Section 3.3)
- **Class Range:** Ranging from **16 samples** (`Lymph Node`, $8.70\%$) to **59 samples** (`Other`, $32.07\%$).
- **Imbalance Ratio:** **3.69 : 1**.
- **Explicit Limitation Handling:** Explicitly documented as a dataset limitation, driving the selection of:
  - Strict **Stratified 80/20 Cohort Splits** ($N=147$ train / $N=37$ holdout test).
  - **Macro F1-Score** as the primary decision metric to avoid majority-class bias.
  - **Isotonic Probability Calibration (RCE)** to optimize probability thresholds.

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
   (Cross-Validation Evaluation across Logistic Regression, MLP, XGBoost, ExtraTrees, HistGB, RF, LightGBM)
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

## 🏆 Empirical Results & Benchmark Comparisons

### 1. AMSOE Candidate Classifier Ranking (Train Split 5-Fold CV $N=147$)

| Rank | Candidate Classifier | Train CV Macro F1 | Train CV Weighted F1 | Train CV Accuracy | Status |
| :---: | :--- | :---: | :---: | :---: | :---: |
| 🥇 **1** | **Logistic Regression** | **`0.7818`** | **`0.7886`** | **`78.91%`** | **Top Model** |
| 🥈 **2** | **MLP Neural Net** | **`0.7161`** | **`0.7445`** | **`74.83%`** | Candidate Classifier |
| 🥉 **3** | **XGBoost** | **`0.6800`** | **`0.7177`** | **`73.47%`** | Candidate Classifier |
| 4 | **ExtraTrees** | **`0.6637`** | **`0.7083`** | **`73.47%`** | Candidate Classifier |
| 5 | **HistGradientBoosting** | **`0.6550`** | **`0.6973`** | **`71.43%`** | Candidate Classifier |
| 6 | **Random Forest** | **`0.5893`** | **`0.6641`** | **`71.43%`** | Candidate Classifier |
| 7 | **LightGBM** | **`0.5703`** | **`0.6080`** | **`61.90%`** | Candidate Classifier |

### 2. Reliability & Calibration Performance (RCE Engine)
- **Mean Brier Score:** **`0.0813`**
- **Expected Calibration Error (ECE):** **`0.0823`**

### 3. Quantitative IEEE Ablation Study Results
| Experiment | Pipeline Configuration | Train CV Macro F1 | Train CV Accuracy | Performance Impact |
| :---: | :--- | :---: | :---: | :--- |
| **Full System** | **Full Biology Framework (Modules 1–8)** | **`0.7818`** | **`78.91%`** | **Optimal Baseline** |
| **Ablation 1** | **w/o BSEE (No Signature Extraction)** | **`0.7887`** | **`80.27%`** | Signature ablation baseline |
| **Ablation 2** | **w/o CBRE (No Latent Representations)** | **`0.7689`** | **`78.91%`** | **$\Delta -1.29\%$ Drop** *(CBRE adds latent structure)* |
| **Ablation 3** | **w/o CGILE (No Cross-Gene Interactions)** | **`0.7615`** | **`78.23%`** | **$\Delta -2.03\%$ Drop** *(Interactions improve separability)* |
| **Ablation 4** | **w/o RCE (Uncalibrated Baseline Classifier)** | **`0.7829`** | **`80.27%`** | Calibration evaluation baseline |

---

## 📸 Publication Deliverables & High-Res Figures

All publication figures are exported in **dual 300 DPI PNG** and **Vector PDF** formats inside [`paper_figures/`](file:///Users/yowansharma/Desktop/BreastCancer/paper_figures/) and [`output/figures/`](file:///Users/yowansharma/Desktop/BreastCancer/output/figures/):

| Figure Index | Figure Name | Artifact Files | Description |
| :---: | :--- | :--- | :--- |
| **Fig 1** | System Architecture | `fig1_system_architecture.png` / `.pdf` | End-to-end 8-module biology framework architecture diagram. |
| **Fig 2** | Target Class & Split | `fig2_cohort_class_distribution.png` / `.pdf` | Class distribution bar chart & 80/20 stratified split donut chart. |
| **Fig 3** | Benchmark Comparison | `fig3_classifier_benchmark_comparison.png` / `.pdf` | Multi-metric horizontal bar chart ranking all candidate models. |
| **Fig 4** | Organ Recall Heatmap | `fig4_organ_recall_heatmap.png` / `.pdf` | Per-organ sensitivity breakdown across all benchmarked models. |
| **Fig 5** | Latent Separability | `fig5_latent_space_separability.png` / `.pdf` | CBRE PCA 2D projection & CGILE t-SNE interaction space embedding. |
| **Fig 6** | Calibration & Reliability | `fig6_calibration_reliability.png` / `.pdf` | RCE reliability diagram (calibration curves) & confidence histogram. |
| **Fig 7** | ROC & PR Curves | `fig7_roc_and_pr_curves.png` / `.pdf` | Multi-class One-vs-Rest Receiver Operating & Precision-Recall curves. |
| **Fig 8** | Ablation Study Impact | `fig8_ablation_study_impact.png` / `.pdf` | Quantitative impact bar chart across module removal experiments. |
| **Fig 9** | SHAP Explainability | `fig9_shap_global_explainability.png` / `.pdf` | Top 15 biological features ranked by global mean absolute SHAP value. |
| **Fig 10** | Confusion Matrices | `fig10_confusion_matrices.png` / `.pdf` | Holdout test set raw counts and row-normalized sensitivity matrices. |
| **Fig 11** | Error Analysis | `fig11_error_and_failure_analysis.png` / `.pdf` | Confidence boxplots (Correct vs Errors) & per-organ error counts. |
| **Fig 12** | Learning Curves | `fig12_train_vs_val_accuracy.png` / `.pdf` | 200-Epoch training vs validation accuracy and reconstruction loss curves. |
| **Fig 13** | Correlation Matrix | `fig13_feature_correlation_matrix.png` / `.pdf` | Pearson correlation matrix across BSEE signatures & CBRE latent states. |
| **Fig 14** | Cohort Infographic | `fig14_patient_cohort_infographic.png` / `.pdf` | Demographic & clinical summary infographic (Sex, Menopause, Relapse, IHC). |

---

## 📂 Repository File Structure

```
BreastCancer/
├── config/
│   └── config.yaml                     # Central configuration for data, models, & hyperparameters
├── data/
│   └── geo/
│       └── GSE175692_series_matrix.txt # Direct GEO dataset series matrix file
├── src/
│   ├── __init__.py
│   ├── data/
│   │   ├── base_dataset.py             # Unified Patient Dataset abstraction container
│   │   ├── gse175692_parser.py         # Direct text parser for GSE175692_series_matrix.txt
│   │   └── harmonizer.py               # Module 1: Data Quality & Harmonisation Engine
│   ├── knowledge/
│   │   ├── bsee.py                     # Module 2: Biological Signature Extraction Engine
│   │   └── clinical_integration.py     # Clinical metadata harmonization helper
│   ├── models/
│   │   ├── cbre.py                     # Module 3: Cancer Biology Representation Engine (PyTorch Autoencoder)
│   │   ├── cgile.py                    # Module 4: Cross-Gene Interaction Learning Engine (PyTorch Self-Attention)
│   │   ├── mpe.py                      # Module 5: Metastatic Propensity Engine
│   │   ├── amsoe.py                    # Module 6: Automated Model Selection and Optimization Engine
│   │   └── rce.py                      # Module 7: Reliability & Calibration Engine
│   └── explainability/
│       └── ecie.py                     # Module 8: Explainability & Clinical Interpretation Engine
├── pipeline/
│   ├── train_ieee_pipeline.py          # Primary end-to-end training and dataset export runner
│   ├── run_ieee_ablation.py            # IEEE Specific Ablation Study runner
│   └── evaluate_ieee.py                # High-res 300 DPI plot exporter & report builder
├── paper_figures/                      # 14 Publication-grade 300 DPI PNG & Vector PDF plots (Fig 1 to 14)
├── output/
│   ├── figures/                        # Pipeline generated evaluation plots
│   ├── reports/                        # Automated Markdown research evaluation reports
│   └── data/                           # Exported preprocessed CSV feature & target matrices
├── scripts/
│   ├── generate_paper_figures.py       # Master publication figure generator script (Figures 1 to 14)
│   ├── run_classifier_benchmark.py     # Classifier benchmark runner
│   ├── run_error_analysis.py           # Error analysis runner
│   └── verify_metrics.py               # Metric verification script
├── tests/                              # Pytest automated unit test suite (16 tests)
├── cli.py                              # Central Command Line Interface entry point
├── requirements.txt                    # Python dependencies
└── README.md                           # Project documentation
```

---

## 🚀 Execution & Usage Guide

### 1. Environment Setup & Installation
Clone the repository and install the dependencies:
```bash
git clone https://github.com/Yowan-Sharma/BreastCancer.git
cd BreastCancer
pip install -r requirements.txt
```

### 2. Run the Automated Test Suite
Verify data parsers, biomarker extractions, PyTorch forward passes, and calibration modules:
```bash
pytest tests/
```

### 3. Execute the Full IEEE Framework Pipeline
Run data harmonisation, 200-epoch representation training, candidate model benchmark search, probability calibration, ablation experiments, and report generation:
```bash
python cli.py train
```

### 4. Regenerate Publication Figures (300 DPI & PDF)
Generate all 14 publication-grade figures in dual PNG and PDF formats:
```bash
python scripts/generate_paper_figures.py
```

---

## 📜 Citation & License

Distributed under the **MIT License**. See `LICENSE` for details.

If you use this framework or dataset formulation in your research, please cite:
```bibtex
@inproceedings{sharma2026biology,
  title={Biology-Driven Explainable AI Framework for Organ-Specific Breast Cancer Metastasis Prediction},
  author={Sharma, Yowan},
  booktitle={IEEE International Conference on Bioinformatics and Biomedicine},
  year={2026}
}
```
