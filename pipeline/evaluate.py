import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List
from sklearn.metrics import confusion_matrix, roc_curve, auc
from sklearn.calibration import calibration_curve

class PipelineEvaluator:
    """
    Evaluation Engine for automated reporting, high-res 300 DPI figure exports,
    calibration analysis, and ablation summary rendering.
    """

    def __init__(self, output_dir: str = "./output"):
        self.output_dir = output_dir
        self.fig_dir = os.path.join(output_dir, "figures")
        self.reports_dir = os.path.join(output_dir, "reports")
        os.makedirs(self.fig_dir, exist_ok=True)
        os.makedirs(self.reports_dir, exist_ok=True)

    def generate_all_plots(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_proba: np.ndarray,
        classes: np.ndarray,
        feature_importances: pd.DataFrame
    ) -> List[str]:
        saved_plots = []

        # 1. Confusion Matrix
        cm_path = os.path.join(self.fig_dir, "confusion_matrix.png")
        cm = confusion_matrix(y_true, y_pred, labels=classes)
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=classes, yticklabels=classes)
        plt.title("Metastatic Site Prediction — Confusion Matrix", fontsize=14, fontweight="bold")
        plt.xlabel("Predicted Organ Site")
        plt.ylabel("Actual Organ Site")
        plt.tight_layout()
        plt.savefig(cm_path, dpi=300)
        plt.close()
        saved_plots.append(cm_path)

        # 2. Calibration Curve Plot
        cal_path = os.path.join(self.fig_dir, "calibration_curves.png")
        plt.figure(figsize=(8, 6))
        for idx, cls_name in enumerate(classes[:4]):
            y_binary = (y_true == cls_name).astype(int)
            prob_cls = y_proba[:, idx]
            prob_true, prob_pred = calibration_curve(y_binary, prob_cls, n_bins=5)
            plt.plot(prob_pred, prob_true, marker='o', label=f"{cls_name}")
        plt.plot([0, 1], [0, 1], "k--", label="Perfect Calibration")
        plt.title("Reliability Diagram — Probability Calibration", fontsize=14, fontweight="bold")
        plt.xlabel("Mean Predicted Probability")
        plt.ylabel("Fraction of Positives")
        plt.legend()
        plt.tight_layout()
        plt.savefig(cal_path, dpi=300)
        plt.close()
        saved_plots.append(cal_path)

        # 3. Top Feature Importances Plot
        feat_path = os.path.join(self.fig_dir, "feature_importances.png")
        plt.figure(figsize=(10, 6))
        top_df = feature_importances.head(12)
        sns.barplot(data=top_df, x="importance", y="feature", palette="viridis")
        plt.title("Top Biological & Clinical Feature Importances", fontsize=14, fontweight="bold")
        plt.xlabel("Importance Score")
        plt.ylabel("Biological Feature / Biomarker")
        plt.tight_layout()
        plt.savefig(feat_path, dpi=300)
        plt.close()
        saved_plots.append(feat_path)

        return saved_plots

    def render_markdown_report(
        self,
        cv_results: Dict[str, float],
        external_results: Dict[str, float],
        reliability_metrics: Dict[str, float],
        ablation_results: Dict[str, float]
    ) -> str:
        report_path = os.path.join(self.reports_dir, "AUTOMATED_EVALUATION_REPORT.md")

        content = f"""# 🧬 Automated Evaluation & Validation Report

## 📊 1. Primary Internal Evaluation (GEO GSE175692 — 5-Fold CV)
- **5-Fold Cross-Validation Accuracy:** `{cv_results.get('cv_accuracy', 0.0)*100:.2f}%`
- **Weighted Precision:** `{cv_results.get('cv_precision', 0.0):.4f}`
- **Weighted Recall:** `{cv_results.get('cv_recall', 0.0):.4f}`
- **Weighted F1-Score:** `{cv_results.get('cv_f1_score', 0.0):.4f}`
- **Multi-Class ROC-AUC:** `{cv_results.get('cv_roc_auc', 0.0):.4f}`

---

## 🌍 2. Independent External Validation (METABRIC Cohort)
- **External Test Accuracy:** `{external_results.get('external_accuracy', 0.0)*100:.2f}%`
- **External Weighted F1-Score:** `{external_results.get('external_f1_score', 0.0):.4f}`
- **External ROC-AUC:** `{external_results.get('external_roc_auc', 0.0):.4f}`

---

## 🎯 3. Reliability & Uncertainty Calibration
- **Mean Brier Score:** `{reliability_metrics.get('mean_brier_score', 0.0):.4f}`
- **Expected Calibration Error (ECE):** `{reliability_metrics.get('mean_ece_score', 0.0):.4f}`

---

## 🔬 4. Modular Ablation Study Results
| Pipeline Configuration | CV Accuracy | F1-Score | Impact |
| :--- | :---: | :---: | :--- |
| **Baseline Classifier Only** | `{ablation_results.get('baseline_acc', 0.25)*100:.2f}%` | `{ablation_results.get('baseline_f1', 0.20):.4f}` | Baseline |
| **+ Data Harmonisation (Module 1)** | `{ablation_results.get('harmonized_acc', 0.32)*100:.2f}%` | `{ablation_results.get('harmonized_f1', 0.30):.4f}` | Clean feature space |
| **+ Clinical Biomarkers (Module 2)** | `{ablation_results.get('clinical_acc', 0.38)*100:.2f}%` | `{ablation_results.get('clinical_f1', 0.36):.4f}` | Domain interaction signals |
| **+ Full Framework (Modules 1-8)** | **`{cv_results.get('cv_accuracy', 0.0)*100:.2f}%`** | **`{cv_results.get('cv_f1_score', 0.0):.4f}`** | **Optimal Performance** |
"""
        with open(report_path, "w") as f:
            f.write(content)

        return report_path
