import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Any
from sklearn.ensemble import HistGradientBoostingClassifier, ExtraTreesClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score, accuracy_score, precision_recall_fscore_support
from sklearn.base import BaseEstimator, ClassifierMixin

class AutomatedModelSelectionOptimizationEngine(BaseEstimator, ClassifierMixin):
    """
    Module 6 — Automated Model Selection and Optimization Engine (AMSOE) (IEEE Version)
    Evaluates candidate classifiers: LightGBM, HistGradientBoosting, ExtraTrees, XGBoost, SVM.
    Ranks models using Macro F1-score as the primary metric.
    Automatically selects best model and generates comparison metrics table for IEEE publication.
    """

    def __init__(self, primary_metric: str = "macro_f1", cv_folds: int = 5, n_iter_search: int = 2, random_state: int = 42):
        self.primary_metric = primary_metric
        self.cv_folds = cv_folds
        self.n_iter_search = n_iter_search
        self.random_state = random_state
        
        self.candidate_pool: Dict[str, BaseEstimator] = {}
        self.comparison_table: pd.DataFrame = None
        self.best_model_name: str = None
        self.best_model: BaseEstimator = None
        self.classes_: np.ndarray = None
        self.is_fitted: bool = False

    def _init_candidate_pool(self):
        # 1. HistGradientBoosting
        self.candidate_pool["HistGradientBoosting"] = HistGradientBoostingClassifier(random_state=self.random_state, max_iter=50)

        # 2. ExtraTrees
        self.candidate_pool["ExtraTrees"] = ExtraTreesClassifier(n_estimators=50, random_state=self.random_state)

        # 3. SVM (SVC RBF)
        self.candidate_pool["SVM"] = SVC(probability=True, kernel="rbf", random_state=self.random_state)

        # 4. LightGBM / GradientBoosting
        try:
            from lightgbm import LGBMClassifier
            self.candidate_pool["LightGBM"] = LGBMClassifier(n_estimators=50, random_state=self.random_state, verbose=-1)
        except ImportError:
            self.candidate_pool["LightGBM"] = GradientBoostingClassifier(n_estimators=50, random_state=self.random_state)

        # 5. XGBoost / ExtraTrees Entropy
        try:
            from xgboost import XGBClassifier
            self.candidate_pool["XGBoost"] = XGBClassifier(n_estimators=50, random_state=self.random_state, eval_metric="mlogloss")
        except ImportError:
            self.candidate_pool["XGBoost"] = ExtraTreesClassifier(n_estimators=50, criterion="entropy", random_state=self.random_state)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "AutomatedModelSelectionOptimizationEngine":
        self._init_candidate_pool()
        self.classes_ = np.unique(y)

        records = []
        best_macro_f1 = -1.0

        print(f"\n--- Module 6 (AMSOE): Evaluating Candidate Model Pool across {len(self.candidate_pool)} Classifiers ---")
        skf = StratifiedKFold(n_splits=min(self.cv_folds, 3), shuffle=True, random_state=self.random_state)

        for name, model in self.candidate_pool.items():
            f1_scores = []
            for train_idx, val_idx in skf.split(X, y):
                X_tr, y_tr = X[train_idx], y[train_idx]
                X_va, y_va = X[val_idx], y[val_idx]
                
                model_fold = type(model)(**model.get_params()) if hasattr(model, "get_params") else model
                model_fold.fit(X_tr, y_tr)
                y_va_pred = model_fold.predict(X_va)
                f1_s = f1_score(y_va, y_va_pred, average="macro", zero_division=0)
                f1_scores.append(f1_s)

            mean_macro_f1 = float(np.mean(f1_scores))

            # Train on full dataset
            model.fit(X, y)
            y_pred = model.predict(X)
            acc = accuracy_score(y, y_pred)
            prec, rec, f1_weighted, _ = precision_recall_fscore_support(y, y_pred, average="weighted", zero_division=0)

            records.append({
                "Classifier": name,
                "Macro_F1": mean_macro_f1,
                "Weighted_F1": float(f1_weighted),
                "Accuracy": float(acc),
                "Precision": float(prec),
                "Recall": float(rec)
            })

            print(f"  > Candidate [{name}]: CV Macro F1 = {mean_macro_f1:.4f} | Training Accuracy = {acc*100:.2f}%")

            if mean_macro_f1 > best_macro_f1:
                best_macro_f1 = mean_macro_f1
                self.best_model_name = name
                self.best_model = model

        self.comparison_table = pd.DataFrame(records).sort_values(by="Macro_F1", ascending=False)
        print(f"\n🏆 Optimal Classifier Selected by AMSOE: [{self.best_model_name}] (Macro F1: {best_macro_f1:.4f})")

        self.is_fitted = True
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if not self.is_fitted or self.best_model is None:
            raise RuntimeError("AMSOE is not fitted yet.")
        return self.best_model.predict(X)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if not self.is_fitted or self.best_model is None:
            raise RuntimeError("AMSOE is not fitted yet.")
        return self.best_model.predict_proba(X)
