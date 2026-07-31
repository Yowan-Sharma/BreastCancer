# Technical Documentation: Preprocessed Training Features & Target Organ Computation

This document details:
1. **The features used for training after data preprocessing & feature extraction**
2. **How the output target ("organ affected" / metastatic site) is computed, standardized, and stored in data files**

---

## 1. Features Used for Model Training After Preprocessing

The framework converts raw gene expression profiles and clinical metadata into a **multi-layered, biology-driven feature matrix (`X_full`)**. Training does not rely solely on uncurated raw gene counts, but on a four-stage feature transformation pipeline:

```
[Raw GSE175692 Matrix (771 Genes + Metadata)]
                  │
                  ▼
   1. Data Quality & Harmonisation Engine (Module 1) ──► preprocessed_features_matrix.csv
                  │
                  ▼
   2. Biological Signature Extraction Engine (Module 2) ──► extracted_biological_signatures.csv
                  │
                  ▼
   3. Cancer Biology Representation Engine (Module 3) ──► Latent Biological States (6D Autoencoder)
                  │
                  ▼
   4. Cross-Gene Interaction Learning Engine (Module 4) ──► Dynamic Attention Embeddings (6D Multi-Head Attention)
                  │
                  ▼
 [Combined Final Representation Matrix (X_full)] ──► full_combined_representation_matrix.csv
                  │
                  ▼
   [Adaptive Prediction Engine (Module 6: LightGBM / HistGB / ExtraTrees / SVM)]
```

### Stage 1: Data Quality & Harmonisation (`harmonizer.py`)
- **Raw Input**: 771 gene expression features per sample + categorical clinical metadata (e.g., sex, menopausal status, de novo vs. relapsed).
- **Missing Value Imputation**:
  - Numerical gene levels: Imputed using **median** imputation (`SimpleImputer(strategy="median")`).
  - Categorical metadata: Imputed using **most frequent** value imputation (`SimpleImputer(strategy="most_frequent")`).
- **Conditional $\log_2(x+1)$ Distribution Check**:
  - Automatically checks if expression values are raw count data ($\min \ge 0$ and $\max > 50$). If detected, applies $\log_2(x+1)$ transformation to stabilize variance.
- **Low-Variance Gene Filtering**:
  - Drops uninformative genes using `VarianceThreshold(threshold=0.01)`.
- **Gene-Wise Z-Score Normalization**:
  - Scales all numerical features using `StandardScaler` to ensure zero mean ($\mu = 0$) and unit variance ($\sigma = 1$).
- **Categorical Metadata One-Hot Encoding**:
  - Converts clinical metadata into binary dummy columns using `OneHotEncoder(sparse_output=False)`.
- **Saved Output Artifact**: `output/data/preprocessed_features_matrix.csv`

---

### Stage 2: Biological Signature Extraction Engine (BSEE - `bsee.py`)
Rather than relying on individual isolated genes, BSEE calculates **biologically interpretable pathway activity scores** using mean gene-set aggregation across 6 hallmark cancer pathways:

| Pathway Signature | Included Genes | Biological Function |
|---|---|---|
| `BSEE_Hormone_ER_Pathway` | `ESR1`, `PGR`, `FOXA1`, `GATA3`, `XBP1`, `CA12`, `BAG1`, `NAT1` | Estrogen receptor signaling & luminal differentiation |
| `BSEE_HER2_Amplicons` | `ERBB2`, `GRB7`, `MIEN1`, `STARD3`, `PGAP3` | HER2 17q12-21 genomic amplicon activity |
| `BSEE_Proliferation_Signature` | `MKI67`, `AURKA`, `BIRC5`, `CCNB1`, `MYBL2`, `PLK1`, `CDC20` | Mitotic index & tumor growth kinetics |
| `BSEE_Immune_Cytolytic_Score` | `CD8A`, `GZMA`, `PRF1`, `IFNG`, `STAT1`, `CD4`, `PDCD1`, `CD274` | Tumor-infiltrating lymphocyte & immune response |
| `BSEE_EMT_Invasion_Pathway` | `SNAI1`, `SNAI2`, `TWIST1`, `ZEB1`, `ZEB2`, `VIM`, `CDH2`, `FN1` | Epithelial-to-mesenchymal transition & cell motility |
| `BSEE_DNA_Repair_Genomic` | `BRCA1`, `BRCA2`, `ATM`, `CHEK2`, `RAD51`, `TP53` | DNA damage response & genomic stability |

Additionally, BSEE computes two **non-linear crosstalk indices**:
1. `BSEE_ER_x_HER2_Crosstalk` = $\text{ESR1} \times \text{ERBB2}$ (models luminal/HER2 dual signaling)
2. `BSEE_Proliferation_vs_Hormone` = $\text{MKI67} - \text{ESR1}$ (models proliferation relative to hormone dependence)

- **Saved Output Artifact**: `output/data/extracted_biological_signatures.csv`

---

### Stage 3: Cancer Biology Representation Engine (CBRE - `cbre.py`)
- Deep PyTorch Neural Autoencoder (`BiologicalAutoencoder`) trained for 200 epochs to compress the high-dimensional gene space into **6 latent biological states**:
  1. `Hormonal_Signalling`
  2. `Cell_Cycle_Activity`
  3. `Immune_Activity`
  4. `EMT_Invasion`
  5. `Proliferation`
  6. `Metastatic_Aggressiveness`

---

### Stage 4: Cross-Gene Interaction Learning Engine (CGILE - `cgile.py`)
- Employs a **PyTorch Multi-Head Self-Attention network** (`CrossGeneAttentionNetwork`, 2 heads, LayerNorm, Residual Connections) to model dynamic multi-way interactions among the 6 latent biological states.
- Produces 6 dynamic interaction embedding features (`CGILE_0` to `CGILE_5`).

---

### Final Training Matrix (`X_full`)
The downstream classifiers in **Module 6 (AMSOE - Adaptive Prediction Engine)** train on the combined matrix:
$$\mathbf{X}_{\text{full}} = \left[ \mathbf{X}_{\text{harmonized}} \;\parallel\; \mathbf{BSEE}_{\text{signatures}} \;\parallel\; \mathbf{CGILE}_{\text{interactions}} \right]$$

- **Saved Output Artifact**: `output/data/full_combined_representation_matrix.csv`

---

## 2. How Output ("Organ Affected") is Computed in Data Files

The target variable represents the **primary metastatic organ destination** of the breast cancer sample.

### Ingestion & Parsing (`gse175692_parser.py`)
- During ingestion of `GSE175692_series_matrix.txt`, clinical metadata rows beginning with `!Sample_characteristics_ch1` are extracted.
- The raw text attribute `organ: <raw_string>` is parsed for each sample ID (e.g., `GSM5344040`).

### Target Standardization Algorithm (`_standardize_ieee_organ_name`)
Raw metastatic site strings are non-standardized (e.g., "pleural fluid", "cns metastasis", "hepatic lesion", "skeletal biopsy"). The parser applies pattern matching to map all raw strings into **6 target categories**:

```python
def _standardize_ieee_organ_name(raw_name: str) -> str:
    s = str(raw_name).lower().strip()
    if "brain" in s or "cns" in s:
        return "Brain"
    elif "bone" in s or "skeletal" in s:
        return "Bone"
    elif "liver" in s or "hepatic" in s:
        return "Liver"
    elif "lung" in s or "pleura" in s:
        return "Lung/Pleura"
    elif "lymph" in s or "node" in s:
        return "Lymph Node"
    else:
        return "Other"  # Merges rare sites (skin, ovary, peritoneum, soft tissue) for class balance
```

#### 6 Standardized Target Organ Classes:
1. **`Bone`**: Skeletal metastasis
2. **`Brain`**: Central nervous system / brain metastasis
3. **`Liver`**: Hepatic metastasis
4. **`Lung/Pleura`**: Pulmonary & pleural metastasis
5. **`Lymph Node`**: Regional / distant lymph node metastasis
6. **`Other`**: Merged rare organs (skin, ovary, peritoneum, breast primary) to eliminate extreme class imbalance during model training.

---

### Target Representation Formats in Code & Artifacts

1. **Multi-Class Target Label Series (`target_organ`)**:
   - Single categorical target column per sample.
   - Saved directly to `output/data/preprocessed_targets.csv`:
     ```csv
     Patient_ID,Target_Organ_Class
     GSM5344040,Bone
     GSM5344041,Lung/Pleura
     GSM5344042,Lymph Node
     GSM5344043,Bone
     GSM5344052,Liver
     ```

2. **One-Hot / Multi-Label Binary Target Matrix (`target_organ_multi_label`)**:
   - Computed via `pd.get_dummies(target_organ, prefix="Metastasis")`.
   - Generates binary columns used for multi-class ROC-AUC evaluation and Brier score calibration:
     - `Metastasis_Bone` $\in \{0, 1\}$
     - `Metastasis_Brain` $\in \{0, 1\}$
     - `Metastasis_Liver` $\in \{0, 1\}$
     - `Metastasis_Lung/Pleura` $\in \{0, 1\}$
     - `Metastasis_Lymph Node` $\in \{0, 1\}$
     - `Metastasis_Other` $\in \{0, 1\}$

---

### Organ Metastatic Propensity & Calibration Computation

1. **Metastatic Propensity Engine (MPE - `mpe.py`)**:
   - Computes normalized organ propensity risk scores across all 6 target organs:
     $$P(Y = o \mid \mathbf{X}) = \frac{\exp(z_o)}{\sum_{k=1}^{6} \exp(z_k)}$$
2. **Reliability & Calibration Engine (RCE - `rce.py`)**:
   - Calibrates raw probabilities using Platt scaling / Isotonic regression to output true clinical risk confidences, evaluating Expected Calibration Error (ECE) and Brier scores.

---

## 3. Preprocessed Data Output File Directory Structure

All preprocessed feature and target files are automatically generated during pipeline execution and saved under `./output/data/`:

| File Name | Location | Description |
|---|---|---|
| [preprocessed_features_matrix.csv](file:///Users/yowansharma/Desktop/BreastCancer/output/data/preprocessed_features_matrix.csv) | `output/data/` | 771 normalized & variance-filtered genes + encoded clinical metadata |
| [extracted_biological_signatures.csv](file:///Users/yowansharma/Desktop/BreastCancer/output/data/extracted_biological_signatures.csv) | `output/data/` | 8 extracted biological pathway signatures & non-linear crosstalk scores |
| [full_combined_representation_matrix.csv](file:///Users/yowansharma/Desktop/BreastCancer/output/data/full_combined_representation_matrix.csv) | `output/data/` | Combined feature matrix ($X_{\text{harmonized}} + \text{BSEE} + \text{CGILE}$) passed directly into model training |
| [preprocessed_targets.csv](file:///Users/yowansharma/Desktop/BreastCancer/output/data/preprocessed_targets.csv) | `output/data/` | Target labels (`Patient_ID` and standardized `Target_Organ_Class`) |
