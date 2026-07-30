import pandas as pd
import numpy as np
from typing import Dict, Tuple
from src.data.base_dataset import UnifiedPatientDataset

class ClinicalKnowledgeIntegrationEngine:
    """
    Module 2 — Clinical Knowledge Integration Engine
    Injects oncology domain knowledge before machine learning by engineering
    clinically meaningful composite biomarkers and interaction features.
    """

    def __init__(self):
        pass

    def transform(self, dataset: UnifiedPatientDataset) -> UnifiedPatientDataset:
        df = dataset.features.copy()

        # Extract/Infer Core Features with safe fallback defaults
        age = self._get_numeric_series(df, ["Age", "AGE", "age_at_diagnosis"], default=55.0)
        mut_count = self._get_numeric_series(df, ["Mutation_Count", "MUTATION_COUNT", "Mutation Count", "mutations"], default=5.0)
        fga = self._get_numeric_series(df, ["Fraction_Genome_Altered", "FRACTION_GENOME_ALTERED", "fga"], default=0.25)
        immune_score = self._get_numeric_series(df, ["Immune_Score", "IMMUNE_SCORE", "immune_purity"], default=0.5)

        er_binary = self._get_binary_series(df, ["ER_Status", "ER Status", "ER_STATUS_BY_IHC"], pos_key="Positive")
        pr_binary = self._get_binary_series(df, ["PR_Status", "PR Status", "PR_STATUS_BY_IHC"], pos_key="Positive")
        her2_binary = self._get_binary_series(df, ["HER2_Status", "HER2 Status", "HER2_STATUS"], pos_key="Positive")

        stage_numeric = self._get_stage_numeric(df)

        # 1. Composite Biomarkers
        df["Hormone_Activity_Index"] = (er_binary + pr_binary) / 2.0
        df["Genomic_Instability_Score"] = mut_count * fga
        df["Tumour_Burden_Index"] = stage_numeric * (mut_count + 1.0)
        df["Disease_Progression_Index"] = age * fga
        df["Immune_State_Ratio"] = immune_score / (1.0 + fga)
        df["Metastatic_Aggressiveness_Index"] = (df["Genomic_Instability_Score"] * df["Tumour_Burden_Index"]) / (df["Hormone_Activity_Index"] + 0.1)

        # 2. Clinically Guided Interactions
        df["Interaction_ER_x_HER2"] = er_binary * her2_binary
        df["Interaction_PR_x_HER2"] = pr_binary * her2_binary
        df["Interaction_MutCount_x_FGA"] = mut_count * fga
        df["Interaction_Stage_x_Mutations"] = stage_numeric * mut_count
        df["Interaction_Age_x_Burden"] = age * df["Tumour_Burden_Index"]
        df["Interaction_Hormone_x_GenomicInstability"] = df["Hormone_Activity_Index"] * df["Genomic_Instability_Score"]

        # Return updated dataset
        return UnifiedPatientDataset(
            dataset_name=dataset.dataset_name,
            patient_ids=dataset.patient_ids,
            features=df,
            expression=dataset.expression,
            target_organ=dataset.target_organ,
            target_organ_multi_label=dataset.target_organ_multi_label,
            meta_info=dataset.meta_info
        )

    def _get_numeric_series(self, df: pd.DataFrame, candidates: list, default: float) -> pd.Series:
        for c in candidates:
            if c in df.columns:
                return pd.to_numeric(df[c], errors='coerce').fillna(default)
        return pd.Series(default, index=df.index)

    def _get_binary_series(self, df: pd.DataFrame, candidates: list, pos_key: str = "Positive") -> pd.Series:
        for c in candidates:
            if c in df.columns:
                return df[c].astype(str).str.contains(pos_key, case=False, na=False).astype(float)
        return pd.Series(0.5, index=df.index)

    def _get_stage_numeric(self, df: pd.DataFrame) -> pd.Series:
        stage_map = {"I": 1.0, "II": 2.0, "III": 3.0, "IV": 4.0, "1": 1.0, "2": 2.0, "3": 3.0, "4": 4.0}
        for c in ["Tumour_Stage", "Stage", "CLINICAL_STAGE"]:
            if c in df.columns:
                mapped = df[c].astype(str).str.extract(r'(IV|III|II|I|1|2|3|4)', expand=False).map(stage_map)
                return mapped.fillna(2.0)
        return pd.Series(2.0, index=df.index)
