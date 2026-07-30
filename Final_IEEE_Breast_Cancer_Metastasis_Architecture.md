# Final Research Architecture (IEEE Conference Version)

## Title
**Biology-Driven Explainable AI Framework for Organ-Specific Breast Cancer Metastasis Prediction**

---

# 1. Research Objective

Develop a biology-driven artificial intelligence framework that predicts the metastatic organ of breast cancer by learning biologically meaningful representations from gene-expression profiles and associated clinical metadata, rather than relying solely on conventional classifiers.

---

# 2. Dataset

## Primary Dataset

**GEO GSE175692**

Dataset Link:
https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE175692

### Available Data

- 184 metastatic breast cancer samples
- 771 breast cancer–related genes
- Organ-specific metastatic labels
- Sample metadata
- Menopausal status
- Sex
- Molecular annotations (where available)
- Publicly downloadable

### Target Classes

- Brain
- Bone
- Liver
- Lung/Pleura
- Lymph Node
- Other (Skin, Ovary, Muscle, Peritoneum, Breast)

Rare organs should be merged into **Other** to improve class balance.

---

# 3. Overall Architecture

```text
Gene Expression Matrix (771 Genes)
            +
Clinical Metadata
            +
Organ Labels
            │
            ▼
Data Quality & Harmonisation Engine
            │
            ▼
Biological Signature Extraction Engine (BSEE)
            │
            ▼
Cancer Biology Representation Engine (CBRE)
            │
            ▼
Cross-Gene Interaction Learning Engine (CGILE)
            │
            ▼
Metastatic Propensity Engine (MPE)
            │
            ▼
Adaptive Prediction Engine (APE)
            │
            ▼
Reliability & Calibration Engine (RCE)
            │
            ▼
Explainability & Clinical Interpretation Engine (ECIE)
            │
            ▼
Final Organ-specific Metastasis Prediction
```

---

# Module 1 – Data Quality & Harmonisation Engine

## Objective

Prepare a reliable biological dataset for downstream learning.

### Operations

- Missing-value handling
- Duplicate removal
- Low-variance gene removal
- Gene normalisation
- Metadata validation
- Class balancing
- Train/validation split
- Stratified K-fold preparation

### Output

Clean expression matrix.

---

# Module 2 – Biological Signature Extraction Engine (BSEE)

## Objective

Transform raw gene expression into biologically meaningful signatures.

### Components

- Hallmark gene signatures
- Immune-related signatures
- Hormone receptor signatures (where available)
- Pathway activity scores
- Gene-set aggregation

### Output

Biological signature matrix.

---

# Module 3 – Cancer Biology Representation Engine (CBRE)

## Objective

Learn latent biological representations instead of individual genes.

### Learned Biological States

- Hormonal signalling
- Cell-cycle activity
- Immune activity
- EMT / invasion
- Proliferation
- Metastatic aggressiveness

### Output

Patient Biological State Vector.

---

# Module 4 – Cross-Gene Interaction Learning Engine (CGILE)

## Objective

Learn interactions among biological signatures.

Possible implementations:

- Attention-based interaction learning
- Graph neural network over biological signatures
- Feature interaction network

Output:

Dynamic biological interaction embedding.

---

# Module 5 – Metastatic Propensity Engine (MPE)

## Objective

Estimate organ-specific metastatic tendencies.

Outputs:

- Brain probability
- Bone probability
- Liver probability
- Lung/Pleura probability
- Lymph Node probability
- Other probability

---

# Module 6 – Adaptive Prediction Engine (APE)

## Objective

Predict the metastatic destination using the learned representation.

Candidate models for comparison:

- LightGBM
- HistGradientBoosting
- ExtraTrees
- XGBoost (optional)
- Support Vector Machine

The best-performing model is selected experimentally. The architecture is independent of the classifier.

---

# Module 7 – Reliability & Calibration Engine (RCE)

## Objective

Provide trustworthy predictions.

Components:

- Probability calibration
- Confidence estimation
- Reliability score
- Calibration curves
- Brier score
- Expected Calibration Error

---

# Module 8 – Explainability & Clinical Interpretation Engine (ECIE)

## Objective

Generate biologically interpretable predictions.

Methods:

- SHAP
- Global feature importance
- Local patient explanations
- Pathway-level interpretation

Example:

> Elevated liver metastasis risk is associated with increased proliferation signatures and altered immune-related pathways.

---

# Evaluation

## Performance

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- Macro F1

## Reliability

- Brier Score
- Expected Calibration Error
- Reliability Diagram

## Robustness

- Stratified 5-fold Cross Validation
- Bootstrap confidence intervals
- Sensitivity analysis

## Explainability

- Global SHAP
- Local SHAP
- Stability analysis

## Ablation Studies

Evaluate performance after removing:

1. Biological Signature Extraction Engine
2. Cancer Biology Representation Engine
3. Cross-Gene Interaction Learning Engine
4. Reliability Engine

---

# Novel Contributions

1. Biology-driven representation learning instead of raw gene classification.
2. Cross-gene interaction modelling before prediction.
3. Organ-specific metastatic propensity estimation.
4. Reliability-aware predictions with calibration.
5. Clinically interpretable explanations linked to biological signatures.

---

# Implementation Roadmap

1. Download and preprocess GSE175692.
2. Build the Data Quality & Harmonisation Engine.
3. Extract biological signatures.
4. Train the Cancer Biology Representation Engine.
5. Learn cross-gene interactions.
6. Build the Metastatic Propensity Engine.
7. Compare prediction models.
8. Add calibration and uncertainty estimation.
9. Integrate SHAP-based explanations.
10. Perform evaluation and ablation studies.

---

# Research Philosophy

Rather than learning direct mappings from genes to metastatic organs, the framework first learns biologically meaningful representations, models their interactions, estimates organ-specific metastatic propensity, and finally produces reliable and interpretable predictions suitable for clinical decision support.
