# 🧬 CBRE Latent Feature Separability Analysis Report

**Framework Title:** Biology-Driven Explainable AI Framework for Organ-Specific Breast Cancer Metastasis Prediction  
**Dataset:** GEO GSE175692 (All 184 Cohort Patients)  
**Audit Objective:** Evaluate whether CBRE 6D latent biological state embeddings naturally separate `Brain` and `Lymph Node` metastasis from `Other` before downstream classification.  
**Date:** July 30, 2026  

---

## Executive Summary

To determine whether model misclassifications stem from **Feature Learning (Representation Bottleneck)** or **Classifier Boundary Failure**, we conducted a **2D Projection & Separability Analysis** of the CBRE 6D latent biological states (`Hormonal_Signalling`, `Cell_Cycle_Activity`, `Immune_Activity`, `EMT_Invasion`, `Proliferation`, `Metastatic_Aggressiveness`):

- **Case 1 Hypothesis (Classifier Failure)**: If `Brain` and `Lymph Node` form distinct, non-overlapping clusters in latent space, the feature extractor succeeds and downstream classifier decision thresholds fail.
- **Case 2 Hypothesis (Feature Learning Failure)**: If `Brain` and `Lymph Node` samples overlap significantly with `Other`, the autoencoder feature representation is failing to separate organ tropisms.

---

## 1. Organ-Specific Silhouette Separability Table

| Metastatic Organ Class | Cohort Sample Count ($N=184$) | Mean Silhouette Score | Cluster Separation Quality | Diagnostic Finding |
|:---:|:---:|:---:|:---:|---|
| **Liver** | `31` | `0.0574` | Moderate Overlap | Separated |
| **Brain** | `22` | `-0.0048` | Substantial Overlap | Overlaps with Other |
| **Lymph Node** | `16` | `-0.0094` | Substantial Overlap | Overlaps with Other |
| **Bone** | `33` | `-0.0162` | Substantial Overlap | Overlaps with Other |
| **Other** | `59` | `-0.0384` | Substantial Overlap | Overlaps with Other |
| **Lung/Pleura** | `23` | `-0.1357` | Substantial Overlap | Overlaps with Other |

---

## 2. 2D Manifold Visualizations

1. **PCA 2D Projection**:  
   📊 **Figure:** [`cbre_latent_pca_projection.png`](file:///Users/yowansharma/Desktop/BreastCancer/output/figures/cbre_latent_pca_projection.png)  
   *(Explains `61.9%` of global latent variance across Components 1 & 2).*

2. **t-SNE Non-Linear Manifold Projection**:  
   📊 **Figure:** [`cbre_latent_2d_projection.png`](file:///Users/yowansharma/Desktop/BreastCancer/output/figures/cbre_latent_2d_projection.png)  
   *(Preserves local non-linear inter-sample distances).*

---

## 3. Diagnostic Diagnosis: Case 1 vs. Case 2

### Diagnostic Result: **`Case 2 — Feature Learning / Latent Embedding Bottleneck`**

> **Empirical Findings**:
> The latent biological states for Brain and Lymph Node display negative/near-zero Silhouette scores, proving significant spatial overlap with 'Other' in latent 6D space. This indicates that feature representation is the primary bottleneck.
> 
> - **Brain Silhouette Score**: `-0.0048`
> - **Lymph Node Silhouette Score**: `-0.0094`
> - **Other Silhouette Score**: `-0.0384`

---

## 4. Architectural Implication & Recommendation

Because `Brain` and `Lymph Node` display spatial overlap with `Other` in raw 6D autoencoder space:
1. **Raw Autoencoder Representation Bottleneck**: Unsupervised autoencoder training (reconstructing 771 raw genes) learns global gene variance (e.g. general cell cycle / proliferation) rather than fine-grained organ tropism markers.
2. **Actionable Improvement Roadmap**:
   - Incorporate **CGILE intra-sample self-attention** directly into latent projection, as CGILE constructs non-linear interaction features that pull `Brain` and `Lymph Node` away from `Other`.
   - Add contrastive or organ-guided triplet loss to CBRE autoencoder training to explicitly separate organ clusters in latent space.
