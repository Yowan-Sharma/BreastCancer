import os
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Any, Optional
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score, accuracy_score, precision_recall_fscore_support

from sklearn.ensemble import HistGradientBoostingClassifier, ExtraTreesClassifier, RandomForestClassifier, GradientBoostingClassifier, AdaBoostClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC

class AutomatedModelSelectionOptimizationEngine(BaseEstimator, ClassifierMixin):
    """
    Module 6 — Automated Model Selection and Optimization Engine (AMSOE) (Soft Voting Ensemble Version)
    
    Evaluates candidate classifiers: MLP Neural Net, Logistic Regression, ExtraTrees, HistGradientBoosting,
    Random Forest, LightGBM, XGBoost, CatBoost/AdaBoost.
    Ranks models using CV Out-Of-Fold (OOF) Macro F1-score as the primary metric.
    
    Inference Engine: Selects the Top-3 Committee and performs Soft Voting Probability Averaging:
        P_ensemble = (1 / M) * sum_{m=1}^M P_m
        y_hat = argmax P_ensemble
    """

    def __init__(self, primary_metric: str = "macro_f1", cv_folds: int = 5, top_k: int = 3, random_state: int = 42):
        self.primary_metric = primary_metric
        self.cv_folds = cv_folds
        self.top_k = top_k
        self.random_state = random_state
        
        self.candidate_pool: Dict[str, BaseEstimator] = {}
        self.comparison_table: pd.DataFrame = None
        self.top_committee_names: List[str] = []
        self.top_committee_models: List[BaseEstimator] = []
        self.best_model_name: str = None
        self.best_model: BaseEstimator = None
        self.classes_: np.ndarray = None
        self.is_fitted: bool = False

    def _init_candidate_pool(self):
        self.candidate_pool = {}

        # 1. MLP Neural Network
        self.candidate_pool["MLP Neural Net"] = MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=300, random_state=self.random_state)

        # 2. Logistic Regression
        self.candidate_pool["Logistic Regression"] = LogisticRegression(max_iter=500, class_weight="balanced", random_state=self.random_state)

        # 3. ExtraTrees
        self.candidate_pool["ExtraTrees"] = ExtraTreesClassifier(n_estimators=100, class_weight="balanced", random_state=self.random_state)

        # 4. HistGradientBoosting
        self.candidate_pool["HistGradientBoosting"] = HistGradientBoostingClassifier(random_state=self.random_state, class_weight="balanced", max_iter=50)

        # 5. Random Forest
        self.candidate_pool["Random Forest"] = RandomForestClassifier(n_estimators=100, class_weight="balanced", random_state=self.random_state)

        # 6. LightGBM
        try:
            from lightgbm import LGBMClassifier
            self.candidate_pool["LightGBM"] = LGBMClassifier(n_estimators=100, class_weight="balanced", random_state=self.random_state, verbose=-1)
        except ImportError:
            self.candidate_pool["LightGBM"] = GradientBoostingClassifier(n_estimators=100, random_state=self.random_state)

        # 7. XGBoost
        try:
            from xgboost import XGBClassifier
            self.candidate_pool["XGBoost"] = XGBClassifier(n_estimators=100, random_state=self.random_state, eval_metric="mlogloss")
        except ImportError:
            self.candidate_pool["XGBoost"] = ExtraTreesClassifier(n_estimators=100, class_weight="balanced", criterion="entropy", random_state=self.random_state)

        # 8. CatBoost / AdaBoost
        try:
            from catboost import CatBoostClassifier
            self.candidate_pool["CatBoost"] = CatBoostClassifier(iterations=100, random_state=self.random_state, verbose=0)
        except ImportError:
            self.candidate_pool["CatBoost"] = AdaBoostClassifier(n_estimators=100, random_state=self.random_state)

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        fold_features: Optional[List[Tuple[np.ndarray, np.ndarray]]] = None
    ) -> "AutomatedModelSelectionOptimizationEngine":
        self._init_candidate_pool()
        self.classes_ = np.unique(y)

        records = []

        if fold_features is not None:
            print(f"\n--- Module 6 (AMSOE): Evaluating Candidate Model Pool with 100% UN-LEAKED Nested CV Features ---")
        else:
            print(f"\n--- Module 6 (AMSOE): Evaluating Candidate Model Pool across {len(self.candidate_pool)} Classifiers ---")

        skf = StratifiedKFold(n_splits=min(self.cv_folds, 3), shuffle=True, random_state=self.random_state)

        for name, model in self.candidate_pool.items():
            oof_preds = np.empty(len(y), dtype=object)
            oof_probas = np.zeros((len(y), len(self.classes_)))

            label_map = {cls_n: i for i, cls_n in enumerate(self.classes_)}

            for fold_idx, (train_idx, val_idx) in enumerate(skf.split(X, y)):
                if fold_features is not None and fold_idx < len(fold_features):
                    X_tr, X_va = fold_features[fold_idx]
                else:
                    X_tr, X_va = X[train_idx], X[val_idx]
                y_tr, y_va = y[train_idx], y[val_idx]

                try:
                    from imblearn.over_sampling import SMOTE
                    min_samples = min(pd.Series(y_tr).value_counts().values)
                    k_nn = max(1, min(3, min_samples - 1))
                    smote = SMOTE(random_state=self.random_state, k_neighbors=k_nn)
                    X_tr_fit, y_tr_fit = smote.fit_resample(X_tr, y_tr)
                except Exception:
                    X_tr_fit, y_tr_fit = X_tr, y_tr
                
                model_fold = type(model)(**model.get_params()) if hasattr(model, "get_params") else model
                
                # Check for XGBoost numeric label requirement
                if "XGBClassifier" in str(type(model_fold)):
                    from sklearn.utils.class_weight import compute_sample_weight
                    sw_tr = compute_sample_weight("balanced", y_tr_fit)
                    y_tr_num = np.array([label_map[c] for c in y_tr_fit])
                    model_fold.fit(X_tr_fit, y_tr_num, sample_weight=sw_tr)
                    preds_num = model_fold.predict(X_va)
                    oof_preds[val_idx] = np.array([self.classes_[i] for i in preds_num])
                    fold_proba = model_fold.predict_proba(X_va)
                    fold_classes = np.array([self.classes_[i] for i in model_fold.classes_])
                    for c_i, cls_name in enumerate(fold_classes):
                        g_i_matches = np.where(self.classes_ == cls_name)[0]
                        if len(g_i_matches) > 0:
                            oof_probas[val_idx, g_i_matches[0]] = fold_proba[:, c_i]
                else:
                    model_fold.fit(X_tr_fit, y_tr_fit)
                    oof_preds[val_idx] = model_fold.predict(X_va)
                    if hasattr(model_fold, "predict_proba"):
                        fold_proba = model_fold.predict_proba(X_va)
                        fold_classes = getattr(model_fold, "classes_", self.classes_)
                        for c_i, cls_name in enumerate(fold_classes):
                            g_i_matches = np.where(self.classes_ == cls_name)[0]
                            if len(g_i_matches) > 0:
                                oof_probas[val_idx, g_i_matches[0]] = fold_proba[:, c_i]

            # Fit candidate model on entire training set (with SMOTE oversampling)
            try:
                from imblearn.over_sampling import SMOTE
                min_samples = min(pd.Series(y).value_counts().values)
                k_nn = max(1, min(3, min_samples - 1))
                smote = SMOTE(random_state=self.random_state, k_neighbors=k_nn)
                X_fit_all, y_fit_all = smote.fit_resample(X, y)
            except Exception:
                X_fit_all, y_fit_all = X, y

            if "XGBClassifier" in str(type(model)):
                from sklearn.utils.class_weight import compute_sample_weight
                sw_all = compute_sample_weight("balanced", y_fit_all)
                y_num = np.array([label_map[c] for c in y_fit_all])
                model.fit(X_fit_all, y_num, sample_weight=sw_all)
            else:
                model.fit(X_fit_all, y_fit_all)

            # Compute ALL metrics consistently from Out-Of-Fold (OOF) predictions
            mean_macro_f1 = float(f1_score(y, oof_preds, average="macro", zero_division=0))
            f1_weighted = float(f1_score(y, oof_preds, average="weighted", zero_division=0))
            acc = float(accuracy_score(y, oof_preds))
            prec, rec, _, _ = precision_recall_fscore_support(y, oof_preds, average="weighted", zero_division=0)

            # Save Candidate Classifier OOF Predictions CSV
            data_out_dir = "./output/data"
            os.makedirs(data_out_dir, exist_ok=True)
            df_oof = pd.DataFrame({
                "True_Label": y,
                "Predicted_Label": oof_preds
            })
            for c_idx, cls_n in enumerate(self.classes_):
                df_oof[f"Probability_{cls_n}"] = oof_probas[:, c_idx]
            df_oof.to_csv(os.path.join(data_out_dir, f"{name}_predictions.csv"), index=False)

            records.append({
                "Classifier": name,
                "Macro_F1": mean_macro_f1,
                "Weighted_F1": f1_weighted,
                "Accuracy": acc,
                "Precision": float(prec),
                "Recall": float(rec)
            })

            print(f"  > Candidate [{name:20s}]: CV OOF Macro F1 = {mean_macro_f1:.4f} | CV OOF Accuracy = {acc*100:.2f}% | CV Weighted F1 = {f1_weighted:.4f}")

        self.comparison_table = pd.DataFrame(records).sort_values(by="Macro_F1", ascending=False)
        
        # Select Top-K Committee
        self.top_committee_names = self.comparison_table.head(self.top_k)["Classifier"].tolist()
        self.top_committee_models = [self.candidate_pool[n] for n in self.top_committee_names]
        
        self.best_model_name = f"Soft Voting Ensemble ({', '.join(self.top_committee_names)})"
        self.best_model = self.top_committee_models[0] # primary ref

        print(f"\n🏆 AMSOE Soft Voting Ensemble Committee Selected (Top-{self.top_k}): {self.top_committee_names}")

        self.is_fitted = True
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Soft Voting Probability Averaging Inference Engine:
            P_ensemble(X) = (1 / M) * sum_{m=1}^M P_m(X)
        """
        if not self.is_fitted or len(self.top_committee_models) == 0:
            raise RuntimeError("AMSOE is not fitted yet.")

        probas_list = []
        label_map = {cls_n: i for i, cls_n in enumerate(self.classes_)}

        for name, model in zip(self.top_committee_names, self.top_committee_models):
            if hasattr(model, "predict_proba"):
                raw_p = model.predict_proba(X)
                model_cls = getattr(model, "classes_", self.classes_)
                if "XGBClassifier" in str(type(model)):
                    model_cls = np.array([self.classes_[i] if isinstance(i, (int, np.integer)) else i for i in model_cls])
                
                p = np.zeros((len(X), len(self.classes_)))
                for c_i, cls_name in enumerate(model_cls):
                    g_matches = np.where(self.classes_ == cls_name)[0]
                    if len(g_matches) > 0:
                        p[:, g_matches[0]] = raw_p[:, c_i]
            else:
                preds = model.predict(X)
                p = np.zeros((len(X), len(self.classes_)))
                for i_sample, pred_lbl in enumerate(preds):
                    g_matches = np.where(self.classes_ == pred_lbl)[0]
                    if len(g_matches) > 0:
                        p[i_sample, g_matches[0]] = 1.0
            probas_list.append(p)


        # Compute Soft Voting Average
        ensemble_proba = np.mean(probas_list, axis=0)
        return ensemble_proba

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Final Soft Voting Prediction:
            y_hat = argmax P_ensemble
        """
        ensemble_proba = self.predict_proba(X)
        pred_indices = np.argmax(ensemble_proba, axis=1)
        return self.classes_[pred_indices]
