import numpy as np
import pandas as pd
from typing import Dict, List
from src.data.base_dataset import UnifiedPatientDataset

class BiologicalSignatureExtractionEngine:
    """
    Module 2 — Biological Signature Extraction Engine (BSEE) (IEEE Version)
    Transforms raw gene expression features (771 genes) into biologically meaningful pathway signatures:
    - Hallmark Gene Signatures (Proliferation, Apoptosis, Hypoxia, DNA Repair)
    - Immune-Related Signatures (T-cell, Interferon, Macrophage, Cytolytic)
    - Hormone Receptor Signatures (ESR1 / ER signaling, PGR, ERBB2 / HER2 pathway)
    """

    GENE_PATHWAYS = {
        "Hormone_ER_Pathway": ["ESR1", "PGR", "FOXA1", "GATA3", "XBP1", "CA12", "BAG1", "NAT1"],
        "HER2_Amplicons": ["ERBB2", "GRB7", "MIEN1", "STARD3", "PGAP3"],
        "Proliferation_Signature": ["MKI67", "AURKA", "BIRC5", "CCNB1", "MYBL2", "PLK1", "CDC20"],
        "Immune_Cytolytic_Score": ["CD8A", "GZMA", "PRF1", "IFNG", "STAT1", "CD4", "PDCD1", "CD274"],
        "EMT_Invasion_Pathway": ["SNAI1", "SNAI2", "TWIST1", "ZEB1", "ZEB2", "VIM", "CDH2", "FN1"],
        "DNA_Repair_Genomic": ["BRCA1", "BRCA2", "ATM", "CHEK2", "RAD51", "TP53"],
        "Lymph_Node_TME_Signature": ["SLPI", "WIF1", "HBB", "ABCA8", "BMP5", "PLA2G2A", "IL6", "PIP"]
    }

    def __init__(self):
        pass

    def transform_features(self, features_df: pd.DataFrame, expression_df: pd.DataFrame = None) -> pd.DataFrame:
        df = features_df.copy()
        expr_df = expression_df if expression_df is not None else df.select_dtypes(include=[np.number])

        # Compute Pathway Signatures via Gene-Set Aggregation (mean expression of pathway gene sets)
        signature_cols = {}
        for pathway_name, genes in self.GENE_PATHWAYS.items():
            valid_genes = [g for g in genes if g in expr_df.columns]
            if len(valid_genes) > 0:
                signature_cols[f"BSEE_{pathway_name}"] = expr_df.loc[df.index, valid_genes].mean(axis=1)
            else:
                signature_cols[f"BSEE_{pathway_name}"] = 0.0

        # Composite Biological Indices
        er_val = expr_df.loc[df.index, "ESR1"] if "ESR1" in expr_df.columns else 0.0
        her2_val = expr_df.loc[df.index, "ERBB2"] if "ERBB2" in expr_df.columns else 0.0
        mki_val = expr_df.loc[df.index, "MKI67"] if "MKI67" in expr_df.columns else 0.0

        signature_cols["BSEE_ER_x_HER2_Crosstalk"] = er_val * her2_val
        signature_cols["BSEE_Proliferation_vs_Hormone"] = mki_val - er_val

        # Add signatures to features DataFrame
        for sig_name, sig_series in signature_cols.items():
            df[sig_name] = sig_series

        return df

    def transform(self, dataset: UnifiedPatientDataset) -> UnifiedPatientDataset:
        df = self.transform_features(dataset.features, dataset.expression)

        return UnifiedPatientDataset(
            dataset_name=dataset.dataset_name,
            patient_ids=dataset.patient_ids,
            features=df,
            expression=dataset.expression,
            target_organ=dataset.target_organ,
            target_organ_multi_label=dataset.target_organ_multi_label,
            meta_info=dataset.meta_info
        )
