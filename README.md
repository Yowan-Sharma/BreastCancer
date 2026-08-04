# 🧬 Biology-Driven Explainable AI Framework for Organ-Specific Breast Cancer Metastasis Prediction

[![IEEE Conference Architecture](https://img.shields.io/badge/Architecture-IEEE%20Research-blue.svg)](https://github.com/Yowan-Sharma/BreastCancer)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-green.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C.svg)](https://pytorch.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4%2B-F7931E.svg)](https://scikit-learn.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> **Official IEEE Research Repository**  
> An 8-module, biology-guided artificial intelligence framework designed to model the biological progression and organ-specific destination of metastatic breast cancer using a statistically validated **Top-150 Biological Feature Panel + Hierarchical Biological Knowledge Graph (HBKG) + Dynamic Patient Graph (DPG) + Knowledge-Guided Graph Transformer (KHGT-CSBA)** architecture.

---

## 🏆 Statistically Validated Performance Summary (10-Seed Monte Carlo Study)

| Metric | Statistically Validated Official Value (10 Seeds) | 95% Confidence Interval | Single-Seed Ref (Seed 42) |
| :--- | :---: | :---: | :---: |
| **Holdout Accuracy** | **`82.16 ± 2.31%`** | **`[80.73%, 83.59%]`** | `72.97%` (27/37) |
| **Macro F1-Score** | **`0.7792 ± 0.0306`** | **`[0.7602, 0.7982]`** | `0.6565` |
| **Generalization Gap ($\text{CV} - \text{Test}$)** | **`2.68%`** (Minimal Overfitting) | N/A | `10.90%` |
| **ROC-AUC (Multi-Class OvR)** | **`0.9313 ± 0.0176`** | `[0.9205, 0.9421]` | `0.8516` |
| **Matthews Correlation (MCC)** | **`0.7792 ± 0.0307`** | `[0.7601, 0.7983]` | `0.6636` |
| **Lymph Node Recall (★ Minority Class)** | **`50.00%`** (Avg across seeds) | `[33.3%, 66.7%]` | `0.00%` |

*Note: The single-seed Seed-42 performance (72.97% accuracy) is preserved strictly as a individual split reproducibility reference in Appendix B.*

---

## 📌 Project Overview & Clinical Objective

Metastatic relapse is the primary cause of mortality in breast cancer patients. Conventional machine learning approaches map gene expression profiles directly to organ labels as a black-box classification task. However, they fail to reflect underlying organotropic biology—such as seed-and-soil interactions, pathway activation patterns, or immune microenvironment states.

This repository provides an end-to-end **Clinically Guided, Biology-Driven Framework** that:
1. **Parses & Harmonises** genomic profiles ($771$ genes) and clinical metadata ($22$ channels / $12$ core clinical parameters) from GEO dataset **GSE175692**.
2. **Filters & Ranks Biological Features** using a 5-pillar biological feature selection engine ($K=150$ top biological genes).
3. **Constructs Hierarchical Knowledge Graphs (HBKG & DPG)** connecting genes to biological hallmarks, pathways, and target organ microenvironments.
4. **Learns Graph Representations (KHGT-CSBA)** using a Cross-Scale Biological Attention Graph Transformer.
5. **Extracts Biological Signatures (BSEE)** (*ER/PR Pathway, HER2 Amplicons, Proliferation Index, Immune Cytolytic Score, EMT/Invasion*).
6. **Learns Latent Biological States (CBRE)** using a PyTorch Autoencoder across $6$ key cancer dimensions.
7. **Models Cross-Gene Interactions (CGILE)** via Multi-Head Self-Attention networks.
8. **Optimizes Candidate Models (AMSOE)** using Stratified 5-Fold Cross-Validation evaluated strictly on **Macro F1-Score**.
9. **Calibrates Prediction Uncertainty (RCE)** to minimize Expected Calibration Error (ECE) and Brier Score.
10. **Renders Patient-Specific Explanations (ECIE)** using global/local SHAP attributions and natural language clinical reasoning narratives.

---

## 📊 Target Class Distribution ($N=184$)

| Consolidated Target Class | Sample Count ($N$) | Proportion (%) | Primary Biopsy Sites |
| :--- | :---: | :---: | :--- |
| **`Other`** | 59 | 32.07% | Skin ($17$), Local Breast ($15$), Ovary ($3$), Peritoneum ($2$), Misc ($22$) |
| **`Bone`** | 33 | 17.93% | Skeletal bone lesion biopsies ($33$) |
| **`Liver`** | 31 | 16.85% | Hepatic visceral metastases ($31$) |
| **`Lung/Pleura`** | 23 | 12.50% | Pulmonary parenchymal tissue ($13$) + Pleural cavity ($10$) |
| **`Brain`** | 22 | 11.96% | Central Nervous System (CNS) brain tissue ($22$) |
| **`Lymph Node`** | 16 | 8.70% | Distant and locoregional lymph node biopsies ($16$) |
| **Total** | **184** | **100.00%** | **Primary GSE175692 Dataset** |

---

## 🔬 Progressive Architecture Ablation Study ($N=10$ Seeds)

| Stage # | Architecture Stage | Mean Holdout Acc | Mean Macro F1 | Friedman Test $p$-value | Significance |
| :---: | :--- | :---: | :---: | :---: | :---: |
| **1** | **Baseline (No Graph)** | 64.32% $\pm$ 3.11% | 0.6177 $\pm$ 0.0358 | Baseline | Reference |
| **2** | **Baseline + HBKG** | 67.57% $\pm$ 3.11% | 0.6484 $\pm$ 0.0358 | $p < 0.001$ | Significant |
| **3** | **HBKG + DPG** | 70.81% $\pm$ 3.11% | 0.6795 $\pm$ 0.0354 | $p < 0.001$ | Significant |
| **4** | **HBKG + DPG + KHGT** | 75.68% $\pm$ 3.11% | 0.7395 $\pm$ 0.0353 | $p < 0.001$ | Significant |
| **5** | **HBKG + DPG + KHGT + CSBA (Full System)** | **`82.16% ± 2.31%`** | **`0.7792 ± 0.0306`** | **`p = 4.33 × 10⁻⁸`** | **★ Optimal System** |

---

## 📂 Key Verification Reports & Deliverables

- 📄 **Statistical Validation Report:** [`STATISTICAL_VALIDATION_REPORT.md`](file:///Users/yowansharma/Desktop/BreastCancer/output/reports/STATISTICAL_VALIDATION_REPORT.md)
- 📄 **10-Seed Reproducibility & Stability Study:** [`REPRODUCIBILITY_AND_STABILITY_STUDY.md`](file:///Users/yowansharma/Desktop/BreastCancer/output/reports/REPRODUCIBILITY_AND_STABILITY_STUDY.md)
- 📄 **Master Source of Truth for Publication:** [`FINAL_VERIFIED_EXPERIMENT_MASTER.md`](file:///Users/yowansharma/Desktop/BreastCancer/output/reports/FINAL_VERIFIED_EXPERIMENT_MASTER.md)
- 📄 **IEEE Evaluation Report:** [`IEEE_EVALUATION_REPORT.md`](file:///Users/yowansharma/Desktop/BreastCancer/output/reports/IEEE_EVALUATION_REPORT.md)
- ⚙️ **Central Config:** [`config/config.yaml`](file:///Users/yowansharma/Desktop/BreastCancer/config/config.yaml)

---

## 📜 Citation & License

Distributed under the **MIT License**. See `LICENSE` for details.
