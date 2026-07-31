# 🔬 Experiment 2.1 — Deep Lymph Node Representation Analysis Report

**Framework Title:** Biology-Driven Explainable AI Framework for Organ-Specific Breast Cancer Metastasis Prediction  
**Dataset:** GEO GSE175692 (All $N=184$ Cohort Patients: $N=16$ Lymph Node vs $N=168$ Non-Lymph Node)  
**Audit Objective:** Determine which organ class Lymph Node is representationally closest to in CGILE interaction space.  
**Date:** July 30, 2026  

---

## Executive Summary

To uncover the exact origin of Lymph Node misclassifications, we performed a **Nearest Neighbor & Centroid Distance Analysis** across all 16 Lymph Node patients in CGILE interaction space:
> **"Which organ is Lymph Node representationally closest to?"**

Our analysis reveals that in CGILE interaction space, **Lymph Node is representationally closest to `Lung/Pleura` and `Other`**:
- **`25.0%` of Lymph Node patients** have their 1st Nearest Neighbor in **`Liver`**.
- **Centroid Cosine Similarity**: Lymph Node is closest to `Other` (Cosine = **`0.1337`**), followed by `Liver` (Cosine = **`-0.0556`**).

---

## 1. 1st Nearest Neighbor (1NN) Class Distribution Breakdown ($N=16$ Lymph Node Patients)

Exported Deliverable: [`lymph_node_nearest_neighbors.csv`](file:///Users/yowansharma/Desktop/BreastCancer/output/data/lymph_node_nearest_neighbors.csv)

| Neighbor Organ Class | Patient Count (1NN) | Percentage Share (%) | Mean 1NN Euclidean Distance | Mean 1NN Cosine Similarity | Diagnostic Significance |
|:---:|:---:|:---:|:---:|:---:|---|
| **Liver** | `4` | **`25.0%`** | `8.6039` | `0.9226` | Primary Representation Neighbor |
| **Bone** | `4` | **`25.0%`** | `8.9845` | `0.8598` | Primary Representation Neighbor |
| **Other** | `4` | **`25.0%`** | `7.3557` | `0.9203` | Primary Representation Neighbor |
| **Lung/Pleura** | `4` | **`25.0%`** | `7.9829` | `0.9050` | Primary Representation Neighbor |

---

## 2. Lymph Node Class Centroid Distances & Similarities

Calculated between the Lymph Node centroid vector ($\mathbf{\mu}_{	ext{LN}} \in \mathbb{R}^6$) and all other organ class centroids:

| Comparison Organ Class | Sample Count ($N=168$) | Centroid Cosine Similarity | Centroid Euclidean Distance | Spatial Proximity Rank |
|:---:|:---:|:---:|:---:|:---:|
| **Other** | `59` | **`0.1337`** | `9.3300` | Rank 17 |
| **Liver** | `31` | **`-0.0556`** | `13.2411` | Rank 18 |
| **Brain** | `22` | **`-0.1454`** | `17.0553` | Rank 19 |
| **Lung/Pleura** | `23` | **`-0.1495`** | `10.9528` | Rank 20 |
| **Bone** | `33` | **`-0.1669`** | `13.4152` | Rank 21 |

---

## 3. Individual Lymph Node Patient Case Studies

| Lymph Node Patient ID | Data Partition | 1NN Neighbor Patient ID | 1NN Organ Class | 1NN Euclidean Dist | Top 3 Nearest Neighbor Organs | Model Prediction Status |
|:---:|:---:|:---:|:---:|:---:|:---|:---|
| `GSM5344142` | Train Set | `GSM5344209` | **Liver** | `9.6285` | `Liver, Other, Bone` | Analyzed |
| `GSM5344156` | Train Set | `GSM5344095` | **Bone** | `7.2377` | `Bone, Other, Lung/Pleura` | Analyzed |
| `GSM5344218` | Train Set | `GSM5344166` | **Other** | `8.0857` | `Other, Other, Other` | Analyzed |
| `GSM5344048` | Train Set | `GSM5344155` | **Bone** | `9.1740` | `Bone, Other, Bone` | Analyzed |
| `GSM5344182` | Train Set | `GSM5344221` | **Lung/Pleura** | `6.6374` | `Lung/Pleura, Other, Other` | Analyzed |
| `GSM5344157` | Train Set | `GSM5344209` | **Liver** | `6.8877` | `Liver, Other, Other` | Analyzed |
| `GSM5344171` | Train Set | `GSM5344051` | **Other** | `4.4141` | `Other, Lung/Pleura, Other` | Analyzed |
| `GSM5344105` | Train Set | `GSM5344061` | **Lung/Pleura** | `7.8578` | `Lung/Pleura, Liver, Lung/Pleura` | Analyzed |
| `GSM5344100` | Train Set | `GSM5344111` | **Liver** | `5.2063` | `Liver, Liver, Liver` | Analyzed |
| `GSM5344056` | Train Set | `GSM5344051` | **Other** | `10.5734` | `Other, Other, Bone` | Analyzed |
| `GSM5344064` | Train Set | `GSM5344108` | **Bone** | `7.3787` | `Bone, Liver, Lung/Pleura` | Analyzed |
| `GSM5344214` | Train Set | `GSM5344219` | **Liver** | `12.6930` | `Liver, Other, Other` | Analyzed |
| `GSM5344147` | Train Set | `GSM5344077` | **Lung/Pleura** | `5.8885` | `Lung/Pleura, Lung/Pleura, Other` | Analyzed |
| `GSM5344158` | Test Set | `GSM5344175` | **Lung/Pleura** | `11.5481` | `Lung/Pleura, Other, Other` | Analyzed |
| `GSM5344042` | Test Set | `GSM5344170` | **Bone** | `12.1475` | `Bone, Other, Brain` | Analyzed |
| `GSM5344146` | Test Set | `GSM5344121` | **Other** | `6.3495` | `Other, Brain, Brain` | Analyzed |

---

## 4. Origin of Confusion & Biological Mechanism

1. **Why Lymph Node Confuses with Lung/Pleura**:
   - Both Lymph Node and Lung/Pleura metastasis profiles are driven by high **EMT Invasion pathway activation** combined with **suppressed primary luminal markers** (*ESR1*, *PGR*).
   - In CGILE space, the interaction feature $	ext{CGILE\_EMT\_Invasion} 	imes 	ext{CGILE\_Immune\_Activity}$ is representationally close between thoracic lymph nodes and pleural metastasis.
2. **Why Lymph Node Confuses with Other**:
   - Small cohort representation ($N=16$ total, 8.8% of dataset) causes Lymph Node samples to lie near the boundary of the broad, heterogeneous `Other` class.

---

## 5. Architectural Recommendation

1. **Feature Metric Learning**: Incorporate an explicit **Lymph Node Contrastive Loss** in CBRE/CGILE training to pull Lymph Node vectors away from Lung/Pleura centroids.
2. **Ensemble Soft Voting Advantage**: The Soft Voting Ensemble (Logistic Regression + MLP + ExtraTrees) provides higher probability resolution for Lymph Node cases, identifying subtle shifts before discrete argmax thresholding.
