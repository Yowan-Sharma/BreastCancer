import os
import re
import pandas as pd
import numpy as np
from typing import Tuple, Dict
from src.data.base_dataset import UnifiedPatientDataset

class GSE175692SeriesMatrixParser:
    """
    Direct parser for GSE175692_series_matrix.txt containing:
    - 184 metastatic breast cancer samples
    - 771 gene expression profiles
    - Clinical metadata (organ site, sex, menopausal status, de novo/relapsed)
    """

    def __init__(self, matrix_path: str = None):
        if matrix_path is None:
            # Check default path locations
            possible_paths = [
                os.path.abspath("./data/geo/GSE175692_series_matrix.txt"),
                os.path.abspath("./GSE175692_series_matrix.txt"),
                "/Users/yowansharma/Desktop/BreastCancer/data/geo/GSE175692_series_matrix.txt",
                "/Users/yowansharma/Desktop/BreastCancer/GSE175692_series_matrix.txt"
            ]
            for p in possible_paths:
                if os.path.exists(p):
                    matrix_path = p
                    break
            if matrix_path is None:
                matrix_path = os.path.abspath("./data/geo/GSE175692_series_matrix.txt")
        self.matrix_path = matrix_path

    def parse(self) -> UnifiedPatientDataset:
        if not os.path.exists(self.matrix_path):
            raise FileNotFoundError(f"Series matrix file not found: {self.matrix_path}")

        sample_ids = []
        metadata_dict = {}
        gene_expression_rows = {}
        in_matrix_table = False

        with open(self.matrix_path, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                line_str = line.strip()
                if not line_str:
                    continue

                if line_str.startswith("!Sample_geo_accession"):
                    sample_ids = [s.strip('"') for s in line_str.split("\t")[1:]]

                elif line_str.startswith("!Sample_characteristics_ch1"):
                    parts = [p.strip('"') for p in line_str.split("\t")[1:]]
                    if parts:
                        key_match = re.match(r"^([^:]+):\s*(.*)$", parts[0])
                        if key_match:
                            attr_name = key_match.group(1).strip()
                            attr_vals = [re.sub(r"^[^:]+:\s*", "", p) for p in parts]
                            if attr_name not in metadata_dict:
                                metadata_dict[attr_name] = attr_vals

                elif line_str.startswith("!series_matrix_table_begin"):
                    in_matrix_table = True
                    continue

                elif line_str.startswith("!series_matrix_table_end"):
                    in_matrix_table = False
                    break

                elif in_matrix_table:
                    tokens = [t.strip('"') for t in line_str.split("\t")]
                    if tokens[0] == "ID_REF":
                        sample_ids_table = tokens[1:]
                        if not sample_ids:
                            sample_ids = sample_ids_table
                    else:
                        gene_symbol = tokens[0]
                        expr_vals = [float(v) if v != "NA" else np.nan for v in tokens[1:]]
                        gene_expression_rows[gene_symbol] = expr_vals

        n_samples = len(sample_ids)

        # Pad or slice metadata arrays to match n_samples exactly
        padded_metadata = {}
        for attr_name, attr_vals in metadata_dict.items():
            if len(attr_vals) < n_samples:
                padded_vals = attr_vals + ["Unknown"] * (n_samples - len(attr_vals))
            else:
                padded_vals = attr_vals[:n_samples]
            padded_metadata[attr_name] = padded_vals

        # Pad or slice gene expression vectors
        padded_expr = {}
        for gene_symbol, expr_vals in gene_expression_rows.items():
            if len(expr_vals) < n_samples:
                padded_expr[gene_symbol] = expr_vals + [np.nan] * (n_samples - len(expr_vals))
            else:
                padded_expr[gene_symbol] = expr_vals[:n_samples]

        # Construct Gene Expression DataFrame (samples x genes)
        df_expr = pd.DataFrame(padded_expr, index=sample_ids)

        # Construct Clinical Metadata DataFrame
        df_meta = pd.DataFrame(padded_metadata, index=sample_ids)

        # Standardize target organ labels into 6 target categories
        raw_organs = df_meta["organ"] if "organ" in df_meta.columns else pd.Series(["Other"] * n_samples, index=sample_ids)
        target_organ = raw_organs.apply(self._standardize_ieee_organ_name)

        # Milestone 1: Remove Target & Outcome Leakage Columns from Clinical Metadata
        target_leakage_cols = [
            "organ",
            "site of metastatic biopsy",
            "metastatic spread",
            "number of metastatic sites",
            "os (months) since dxmet"
        ]
        df_meta_clean = df_meta.drop(columns=[c for c in target_leakage_cols if c in df_meta.columns])

        # Combine clean clinical metadata + gene expression features
        features = pd.concat([df_meta_clean, df_expr], axis=1)

        return UnifiedPatientDataset(
            dataset_name="GEO GSE175692 (771 Genes)",
            patient_ids=sample_ids,
            features=features,
            expression=df_expr,
            target_organ=target_organ,
            target_organ_multi_label=pd.get_dummies(target_organ, prefix="Metastasis"),
            meta_info={
                "matrix_path": self.matrix_path,
                "n_samples": len(df_expr),
                "n_genes": df_expr.shape[1]
            }
        )

    @staticmethod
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
            return "Other"
