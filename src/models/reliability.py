import numpy as np
from typing import Dict, Tuple
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.metrics import brier_score_loss

class ReliabilityUncertaintyEngine:
    """
    Module 7 — Reliability & Uncertainty Engine
    Provides calibrated probabilities, Expected Calibration Error (ECE),
    Brier Score, confidence estimates, and out-of-distribution (OOD) flags.
    """

    def __init__(self, method: str = "isotonic"):
        self.method = method
        self.calibrator: CalibratedClassifierCV = None
        self.is_fitted: bool = False
        self.train_mean = None
        self.train_cov_inv = None

    def fit(self, base_classifier, X: np.ndarray, y: np.ndarray):
        # Fit calibrator wrapper
        self.calibrator = CalibratedClassifierCV(estimator=base_classifier, method=self.method, cv="prefit")
        self.calibrator.fit(X, y)

        # OOD baseline stats (Mahalanobis distance)
        self.train_mean = np.mean(X, axis=0)
        cov = np.cov(X, rowvar=False) + 1e-5 * np.eye(X.shape[1])
        self.train_cov_inv = np.linalg.pinv(cov)

        self.is_fitted = True

    def predict_calibrated(self, X: np.ndarray) -> np.ndarray:
        if not self.is_fitted or self.calibrator is None:
            raise RuntimeError("Engine is not fitted.")
        return self.calibrator.predict_proba(X)

    def calculate_ece(self, y_true_binary: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
        """Calculates Expected Calibration Error (ECE)."""
        bin_boundaries = np.linspace(0, 1, n_bins + 1)
        ece = 0.0
        n_samples = len(y_prob)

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
        """Calculates Brier Score and ECE across multi-class predictions."""
        brier_scores = []
        ece_scores = []

        for idx, cls_name in enumerate(classes):
            y_binary = (y_true == cls_name).astype(int)
            prob_cls = y_proba[:, idx]
            
            # Brier Score
            bs = brier_score_loss(y_binary, prob_cls)
            brier_scores.append(bs)

            # ECE Score
            ece = self.calculate_ece(y_binary, prob_cls)
            ece_scores.append(ece)

        return {
            "mean_brier_score": float(np.mean(brier_scores)),
            "mean_ece_score": float(np.mean(ece_scores))
        }

    def compute_ood_scores(self, X: np.ndarray) -> np.ndarray:
        """Calculates Mahalanobis distance OOD scores."""
        diff = X - self.train_mean
        ood_distances = np.sqrt(np.sum(np.dot(diff, self.train_cov_inv) * diff, axis=1))
        return ood_distances
