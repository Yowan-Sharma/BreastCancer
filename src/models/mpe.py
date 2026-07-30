import numpy as np
import pandas as pd
from typing import List

class MetastaticPropensityEngine:
    """
    Module 5 — Metastatic Propensity Engine (MPE) (IEEE Version)
    Estimates organ-specific metastatic risk scores for 6 target organs:
    Brain, Bone, Liver, Lung/Pleura, Lymph Node, Other.
    """

    TARGET_ORGANS = ["Brain", "Bone", "Liver", "Lung/Pleura", "Lymph Node", "Other"]

    def __init__(self, target_organs: List[str] = None):
        self.target_organs = target_organs or self.TARGET_ORGANS

    def compute_propensities(self, dynamic_representations: np.ndarray, base_probabilities: np.ndarray) -> pd.DataFrame:
        n_samples = len(dynamic_representations)
        n_organs = len(self.target_organs)

        if base_probabilities.shape[1] != n_organs:
            prob_matrix = np.zeros((n_samples, n_organs))
            min_cols = min(base_probabilities.shape[1], n_organs)
            prob_matrix[:, :min_cols] = base_probabilities[:, :min_cols]
        else:
            prob_matrix = base_probabilities

        exp_p = np.exp(prob_matrix - np.max(prob_matrix, axis=1, keepdims=True))
        propensities = exp_p / np.sum(exp_p, axis=1, keepdims=True)

        return pd.DataFrame(propensities, columns=[f"Propensity_{o}" for o in self.target_organs])
