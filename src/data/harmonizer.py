import numpy as np
import pandas as pd
from typing import Dict, Tuple, List
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import VarianceThreshold
from src.data.base_dataset import UnifiedPatientDataset

class DataHarmonisationEngine:
    """
    Module 1 — Data Quality & Harmonisation Engine (IEEE Version)
    Operations:
    - Expression distribution check
    - log2(x+1) (only if raw counts)
    - Low-variance gene filtering
    - Gene-wise Z-score normalization
    - Categorical encoding of metadata
    """

    def __init__(self, variance_threshold: float = 0.01):
        self.variance_threshold = variance_threshold
        self.num_scaler = StandardScaler()
        self.num_imputer = SimpleImputer(strategy="median")
        self.cat_imputer = SimpleImputer(strategy="most_frequent")
        self.encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        self.var_filter = VarianceThreshold(threshold=self.variance_threshold)

        self.gene_cols: List[str] = []
        self.numeric_cols: List[str] = []
        self.categorical_cols: List[str] = []
        self.retained_numeric_cols: List[str] = []
        self.retained_feature_names: List[str] = []
        self.feature_names: List[str] = []
        self.is_fitted: bool = False

    def fit_transform_features(self, features_df: pd.DataFrame, y_array: np.ndarray = None) -> Tuple[np.ndarray, np.ndarray, Dict]:
        """
        Fits harmonizer exclusively on training feature DataFrame and transforms it.
        """
        df = features_df.copy()

        # Step 1: Separate metadata vs gene expression
        self.categorical_cols = df.select_dtypes(exclude=[np.number]).columns.tolist()
        self.numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

        # Step 2: Distribution check & conditional log2 transformation for gene expression
        df_num = df[self.numeric_cols].copy()
        is_raw_counts = False
        if len(df_num) > 0:
            min_val = df_num.min().min()
            max_val = df_num.max().max()
            is_raw_counts = (min_val >= 0) and (max_val > 50)  # Threshold check for raw count data
            
            if is_raw_counts:
                df_num = np.log2(df_num + 1.0)

        # Step 3: Low-variance gene filtering
        X_num_imputed = self.num_imputer.fit_transform(df_num)
        X_num_filtered = self.var_filter.fit_transform(X_num_imputed)
        
        # Track retained numeric column names post variance filtering
        retained_mask = self.var_filter.get_support()
        self.retained_numeric_cols = [col for col, keep in zip(self.numeric_cols, retained_mask) if keep]

        # Step 4: Gene-wise Z-score normalization
        X_num_scaled = self.num_scaler.fit_transform(X_num_filtered)

        # Step 5: Categorical Metadata encoding
        if len(self.categorical_cols) > 0:
            X_cat_imputed = self.cat_imputer.fit_transform(df[self.categorical_cols])
            X_cat_encoded = self.encoder.fit_transform(X_cat_imputed)
            cat_feat_names = list(self.encoder.get_feature_names_out(self.categorical_cols))
        else:
            X_cat_encoded = np.empty((len(df), 0))
            cat_feat_names = []

        self.feature_names = self.retained_numeric_cols + cat_feat_names
        self.retained_feature_names = list(self.feature_names)

        X_harmonized = np.hstack([X_num_scaled, X_cat_encoded])
        y = y_array if y_array is not None else np.array(["Other"] * len(df))

        quality_report = {
            "total_samples": len(df),
            "original_numeric_features": len(self.numeric_cols),
            "retained_after_variance_filter": X_num_filtered.shape[1],
            "total_harmonized_features": X_harmonized.shape[1],
            "is_raw_counts_detected": bool(is_raw_counts)
        }

        self.is_fitted = True
        return X_harmonized, y, quality_report

    def transform_features(self, features_df: pd.DataFrame, y_array: np.ndarray = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        Transforms test or validation feature DataFrame using pre-fitted training transformers.
        """
        if not self.is_fitted:
            raise RuntimeError("DataHarmonisationEngine must be fitted on training data before calling transform.")

        df = features_df.copy()
        
        # Process numeric
        existing_num = [c for c in self.numeric_cols if c in df.columns]
        df_num = df[existing_num] if len(existing_num) == len(self.numeric_cols) else df.reindex(columns=self.numeric_cols, fill_value=0.0)
        
        if len(df_num) > 0 and self.numeric_cols:
            min_val = df_num.min().min()
            max_val = df_num.max().max()
            if (min_val >= 0) and (max_val > 50):
                df_num = np.log2(df_num + 1.0)

        X_num_imputed = self.num_imputer.transform(df_num)
        X_num_filtered = self.var_filter.transform(X_num_imputed)
        X_num_scaled = self.num_scaler.transform(X_num_filtered)

        # Process categorical
        if len(self.categorical_cols) > 0:
            existing_cat = [c for c in self.categorical_cols if c in df.columns]
            df_cat = df[existing_cat] if len(existing_cat) == len(self.categorical_cols) else df.reindex(columns=self.categorical_cols, fill_value="Unknown")
            X_cat_imputed = self.cat_imputer.transform(df_cat)
            X_cat_encoded = self.encoder.transform(X_cat_imputed)
        else:
            X_cat_encoded = np.empty((len(df), 0))

        X_harmonized = np.hstack([X_num_scaled, X_cat_encoded])
        y = y_array if y_array is not None else np.array(["Other"] * len(df))
        return X_harmonized, y

    def fit_transform(self, dataset: UnifiedPatientDataset) -> Tuple[np.ndarray, np.ndarray, Dict]:
        y = dataset.target_organ.values if dataset.target_organ is not None else None
        return self.fit_transform_features(dataset.features, y)

    def transform(self, dataset: UnifiedPatientDataset) -> Tuple[np.ndarray, np.ndarray]:
        y = dataset.target_organ.values if dataset.target_organ is not None else None
        return self.transform_features(dataset.features, y)
