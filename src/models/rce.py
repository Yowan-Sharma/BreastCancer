import numpy as np
from typing import Dict, Tuple
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.metrics import brier_score_loss

class ReliabilityCalibrationEngine:
    """
    Module 7 — Reliability & Calibration Engine (RCE) (IEEE Version)
    Provides calibrated probabilities, Expected Calibration Error (ECE),
    Brier Score, confidence estimates, and reliability diagrams.
    """

    def __init__(self, method: str = "isotonic"):
        self.method = method
        self.calibrator: CalibratedClassifierCV = None
        self.is_fitted: bool = False

    def fit(self, base_classifier, X: np.ndarray, y: np.ndarray):
        self.calibrator = CalibratedClassifierCV(estimator=base_classifier, method=self.method, cv="prefit")
        self.calibrator.fit(X, y)
        self.is_fitted = True

    def predict_calibrated(self, X: np.ndarray) -> np.ndarray:
        if not self.is_fitted or self.calibrator is None:
            raise RuntimeError("RCE is not fitted yet.")
        return self.calibrator.predict_proba(X)

    def calculate_ece(self, y_true_binary: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
        bin_boundaries = np.linspace(0, 1, n_bins + 1)
        ece = 0.0

        for i in range(n_bins):
            bin_lower = bin_boundaries[i]
            bin_upper = bin_boundaries[i + 1]

            in_bin = (y_prob > bin_lower) & (y_prob <= bin_upper)
            prop_in_bin = np.mean(in_bin)

            if prop_in_bin > 0:
                accuracy_in_bin = np.mean(y_true_binary[in_bin])
                avg_confidence_in_bin = np.mean(y_prob[in_bin])
                ece += np.abs(accuracy_in_bin - avg_confidence_in_bin) * prop_in_bin

        return float(ece)

    def compute_reliability_metrics(self, y_true: np.ndarray, y_proba: np.ndarray, classes: np.ndarray) -> Dict[str, float]:
        brier_scores = []
        ece_scores = []

        for idx, cls_name in enumerate(classes):
            y_binary = (y_true == cls_name).astype(int)
            prob_cls = y_proba[:, idx]
            
            bs = brier_score_loss(y_binary, prob_cls)
            brier_scores.append(bs)

            ece = self.calculate_ece(y_binary, prob_cls)
            ece_scores.append(ece)

        return {
            "brier_score": float(np.mean(brier_scores)),
            "ece_score": float(np.mean(ece_scores))
        }
