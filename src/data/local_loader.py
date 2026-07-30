import os
import pandas as pd
from typing import Optional
from src.data.base_dataset import UnifiedPatientDataset

class LocalDatasetLoader:
    """
    Loader for local dataset files (e.g., AURORA dataset at brca_aurora_2023_clinical_data.tsv).
    """

    def __init__(self, file_path: str = "/Users/yowansharma/Desktop/Breast Cancer/brca_aurora_2023_clinical_data.tsv"):
        self.file_path = file_path

    def load(self) -> UnifiedPatientDataset:
        if not os.path.exists(self.file_path):
            raise FileNotFoundError(f"Local file not found at: {self.file_path}")

        sep = "\t" if self.file_path.endswith(".tsv") else ","
        df = pd.read_csv(self.file_path, sep=sep, comment="#")

        # Map common target organ columns in AURORA/cBioPortal TSVs
        target_col = None
        for col in ["Metastatic Site", "Metastatic_Site", "METASTASIS_SITE", "SITE_OF_METASTASIS"]:
            if col in df.columns:
                target_col = col
                break

        patient_col = None
        for col in ["Patient ID", "PATIENT_ID", "Sample ID", "SAMPLE_ID"]:
            if col in df.columns:
                patient_col = col
                break

        patient_ids = df[patient_col].astype(str).tolist() if patient_col else [f"AURORA_{i:04d}" for i in range(len(df))]

        if target_col:
            target_organ = df[target_col].fillna("Other/SoftTissue/Lymph").astype(str)
            # Standardize organ mapping
            target_organ = target_organ.apply(self._standardize_organ_name)
        else:
            target_organ = pd.Series(["Other"] * len(df))

        drop_cols = [c for c in [patient_col, target_col] if c and c in df.columns]
        features = df.drop(columns=drop_cols)

        return UnifiedPatientDataset(
            dataset_name="AURORA 2023 Clinical Data",
            patient_ids=patient_ids,
            features=features,
            target_organ=target_organ,
            target_organ_multi_label=pd.get_dummies(target_organ, prefix="Metastasis"),
            meta_info={"file_path": self.file_path, "n_samples": len(df)}
        )

    @staticmethod
    def _standardize_organ_name(raw_name: str) -> str:
        s = str(raw_name).lower()
        if "brain" in s or "cns" in s or "head" in s:
            return "Brain"
        elif "liver" in s or "hepatic" in s:
            return "Liver"
        elif "lung" in s or "pleura" in s or "pulm" in s:
            return "Lung"
        elif "bone" in s or "skeletal" in s:
            return "Bone"
        elif "lymph" in s or "node" in s:
            return "Lymph Node"
        else:
            return "Other"
