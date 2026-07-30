import numpy as np
import pandas as pd
from typing import Dict, List, Optional

class ExplainabilityClinicalReasoningEngine:
    """
    Module 8 — Explainability & Clinical Reasoning Engine
    Translates model predictions and SHAP feature importances into
    clinically meaningful natural language explanations.
    """

    def __init__(self):
        pass

    def compute_feature_importances(self, model, X: np.ndarray, feature_names: List[str]) -> pd.DataFrame:
        """Computes global feature importances using tree model importances or SHAP fallback."""
        try:
            import shap
            explainer = shap.Explainer(model.predict_proba, X[:50])
            shap_values = explainer(X[:50])
            importances = np.abs(shap_values.values).mean(axis=(0, 2)) if len(shap_values.values.shape) == 3 else np.abs(shap_values.values).mean(axis=0)
        except Exception:
            # Fallback to feature variance / standard deviation weighting
            importances = np.std(X, axis=0)

        df_imp = pd.DataFrame({
            "feature": feature_names[:len(importances)],
            "importance": importances
        }).sort_values(by="importance", ascending=False)

        return df_imp

    def generate_clinical_narrative(
        self,
        predicted_organ: str,
        confidence: float,
        top_features: List[str],
        ood_score: float
    ) -> str:
        """
        Generates patient-specific clinical reasoning narrative.
        Example output:
        "Elevated Liver metastasis risk (Confidence: 84.2%) is primarily associated with
        high Genomic_Instability_Score, increased Tumour_Burden_Index, and reduced Hormone_Activity_Index."
        """
        feats_str = ", ".join(top_features[:3])
        reliability_str = "High (In-Distribution)" if ood_score < 10.0 else "Caution: Out-of-Distribution Sample"

        narrative = (
            f"🏥 **Clinical Reasoning Narrative**\n"
            f"- **Predicted Primary Metastatic Site:** {predicted_organ} (Calibrated Confidence: {confidence*100:.1f}%)\n"
            f"- **Reliability Assessment:** {reliability_str}\n"
            f"- **Primary Biological Drivers:** Elevated {predicted_organ} metastasis risk is primarily associated with {feats_str}.\n"
        )
        return narrative
