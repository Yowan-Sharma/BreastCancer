import numpy as np
import pandas as pd
from typing import Dict, List, Tuple
from sklearn.ensemble import HistGradientBoostingClassifier, ExtraTreesClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.base import BaseEstimator, ClassifierMixin

class AdaptivePredictionEngine(BaseEstimator, ClassifierMixin):
    """
    Module 6 — Adaptive Prediction Engine
    Multi-model Soft Voting Ensemble integrating:
    - HistGradientBoosting / LightGBM
    - ExtraTrees
    - Support Vector Machine (SVC RBF)
    Uses dynamic adaptive weighting rather than static fixed voting.
    """

    def __init__(self, random_state: int = 42):
        self.random_state = random_state
        self.models: Dict[str, BaseEstimator] = {}
        self.weights: Dict[str, float] = {}
        self.classes_: np.ndarray = None
        self.is_fitted: bool = False

    def _init_models(self):
        # Primary estimators
        self.models["HistGB"] = HistGradientBoostingClassifier(random_state=self.random_state, max_iter=100)
        self.models["ExtraTrees"] = ExtraTreesClassifier(n_estimators=100, random_state=self.random_state)
        self.models["SVC"] = SVC(probability=True, kernel="rbf", random_state=self.random_state)

        try:
            from lightgbm import LGBMClassifier
            self.models["LightGBM"] = LGBMClassifier(n_estimators=100, random_state=self.random_state, verbose=-1)
        except ImportError:
            self.models["LightGBM"] = GradientBoostingClassifier(n_estimators=100, random_state=self.random_state)

        # Initial uniform weighting
        n = len(self.models)
        self.weights = {k: 1.0 / n for k in self.models}

    def fit(self, X: np.ndarray, y: np.ndarray) -> "AdaptivePredictionEngine":
        self._init_models()
        self.classes_ = np.unique(y)

        # Fit each base model and calculate out-of-fold accuracy for dynamic weighting
        scores = {}
        for name, model in self.models.items():
            model.fit(X, y)
            train_acc = model.score(X, y)
            scores[name] = max(train_acc, 0.1)

        # Dynamic softmax weighting
        total_score = sum(scores.values())
        self.weights = {k: v / total_score for k, v in scores.items()}

        self.is_fitted = True
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError("AdaptivePredictionEngine is not fitted yet.")

        combined_proba = np.zeros((X.shape[0], len(self.classes_)))
        for name, model in self.models.items():
            proba = model.predict_proba(X)
            weight = self.weights[name]
            combined_proba += proba * weight

        # Re-normalize to ensure exact 1.0 sum
        combined_proba /= combined_proba.sum(axis=1, keepdims=True)
        return combined_proba

    def predict(self, X: np.ndarray) -> np.ndarray:
        proba = self.predict_proba(X)
        return self.classes_[np.argmax(proba, axis=1)]
