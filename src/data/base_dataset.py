import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple, Union
from dataclasses import dataclass, field

@dataclass
class UnifiedPatientDataset:
    """
    Standardized internal data container for all breast cancer datasets
    (GEO GSE175692, TCGA-BRCA, METABRIC, AURORA).
    """
    dataset_name: str
    patient_ids: List[str]
    features: pd.DataFrame  # Harmonized clinical + genomic features
    expression: Optional[pd.DataFrame] = None  # Gene expression matrix (samples x genes)
    target_organ: Optional[pd.Series] = None  # Multi-class target organ label
    target_organ_multi_label: Optional[pd.DataFrame] = None  # One-hot / multi-label organ binary columns
    meta_info: Dict[str, str] = field(default_factory=dict)

    def __post_init__(self):
        # Validate indices alignment
        if len(self.patient_ids) != len(self.features):
            raise ValueError(f"Patient IDs length ({len(self.patient_ids)}) does not match features length ({len(self.features)})")

    def __len__(self) -> int:
        return len(self.patient_ids)

    def get_summary(self) -> Dict[str, Union[int, List[str], Dict]]:
        summary = {
            "dataset_name": self.dataset_name,
            "n_samples": len(self.patient_ids),
            "n_features": self.features.shape[1],
            "n_expression_genes": self.expression.shape[1] if self.expression is not None else 0,
            "target_distribution": self.target_organ.value_counts().to_dict() if self.target_organ is not None else {}
        }
        return summary
