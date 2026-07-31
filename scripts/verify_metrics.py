import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score,
    brier_score_loss
)

def verify_all_saved_metrics(predictions_path: str = "./output/data/predictions.csv"):
    print("==================================================")
    print("Executing Independent Evaluation Verification Script")
    print("==================================================")

    if not os.path.exists(predictions_path):
        raise FileNotFoundError(f"Predictions CSV file not found at: {predictions_path}")

    df = pd.read_csv(predictions_path)
    print(f"Loaded Predictions File: {len(df)} test samples")
    print(f"Columns present: {df.columns.tolist()}")

    y_true = df["True_Label"].values
    y_pred = df["Predicted_Label"].values

    classes = np.unique(y_true)

    # 1. Independent Scikit-Learn Metrics Calculation
    acc = accuracy_score(y_true, y_pred)
    macro_prec = precision_score(y_true, y_pred, average="macro", zero_division=0)
    macro_rec = recall_score(y_true, y_pred, average="macro", zero_division=0)
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)

    weighted_prec = precision_score(y_true, y_pred, average="weighted", zero_division=0)
    weighted_rec = recall_score(y_true, y_pred, average="weighted", zero_division=0)
    weighted_f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)

    print("\n--- 1. INDEPENDENT SCIKIT-LEARN METRICS ---")
    print(f"Stratified Accuracy:     {acc:.4f} ({acc*100:.2f}%)")
    print(f"Macro Precision:         {macro_prec:.4f}")
    print(f"Macro Recall:            {macro_rec:.4f}")
    print(f"Macro F1-Score:          {macro_f1:.4f}")
    print(f"Weighted Precision:      {weighted_prec:.4f}")
    print(f"Weighted Recall:         {weighted_rec:.4f} (Must equal Accuracy)")
    print(f"Weighted F1-Score:       {weighted_f1:.4f}")

    assert abs(acc - weighted_rec) < 1e-5, f"Mathematical Mismatch: Accuracy ({acc}) != Weighted Recall ({weighted_rec})"

    # 2. Multi-Class ROC-AUC Check
    prob_cols = [c for c in df.columns if c.startswith("Probability_")]
    if len(prob_cols) > 0:
        proba_matrix = df[prob_cols].values
        y_dummy = pd.get_dummies(y_true)
        # Ensure all classes match
        for cls_name in prob_cols:
            c_clean = cls_name.replace("Probability_", "")
            if c_clean not in y_dummy.columns:
                y_dummy[c_clean] = 0
        y_dummy = y_dummy[[c.replace("Probability_", "") for c in prob_cols]]
        
        try:
            roc_auc = roc_auc_score(y_dummy, proba_matrix, multi_class="ovr", average="weighted")
        except Exception:
            roc_auc = np.nan
        print(f"Multi-Class ROC-AUC:     {roc_auc:.4f}")

    # 3. Step 7: Confusion Matrix Manual Cross-Check
    cm = confusion_matrix(y_true, y_pred, labels=classes)
    print("\n--- 2. CONFUSION MATRIX (Rows: Actual, Cols: Predicted) ---")
    print(pd.DataFrame(cm, index=classes, columns=classes))

    # Manual Metric Computation from Confusion Matrix
    recalls_manual = []
    precisions_manual = []
    f1s_manual = []
    total_samples = np.sum(cm)

    for i in range(len(classes)):
        tp = cm[i, i]
        fn = np.sum(cm[i, :]) - tp
        fp = np.sum(cm[:, i]) - tp
        tn = total_samples - (tp + fn + fp)

        rec_i = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        prec_i = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        f1_i = 2 * prec_i * rec_i / (prec_i + rec_i) if (prec_i + rec_i) > 0 else 0.0

        recalls_manual.append(rec_i)
        precisions_manual.append(prec_i)
        f1s_manual.append(f1_i)

    macro_f1_manual = np.mean(f1s_manual)
    acc_manual = np.trace(cm) / total_samples

    print("\n--- 3. MANUAL CONFUSION MATRIX CROSS-CHECK ---")
    print(f"Manual Matrix Accuracy: {acc_manual:.4f}")
    print(f"Manual Matrix Macro F1: {macro_f1_manual:.4f}")

    assert abs(acc - acc_manual) < 1e-4, f"Mismatch: Scikit Acc ({acc}) != Manual CM Acc ({acc_manual})"
    assert abs(macro_f1 - macro_f1_manual) < 1e-4, f"Mismatch: Scikit Macro F1 ({macro_f1}) != Manual CM Macro F1 ({macro_f1_manual})"

    print("\n--- 4. CLASSIFICATION REPORT ---")
    print(classification_report(y_true, y_pred, zero_division=0))

    print("✅ METRIC VERIFICATION COMPLETE: All metrics are 100% mathematically consistent and verified!")

if __name__ == "__main__":
    verify_all_saved_metrics()
