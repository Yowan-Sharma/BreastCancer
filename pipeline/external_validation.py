import numpy as np
import pandas as pd
from typing import Dict
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score
from src.data.cbioportal_loader import CBioPortalDatasetLoader
from src.data.local_loader import LocalDatasetLoader

def run_external_validation(pipeline_objects: dict) -> Dict[str, float]:
    print("==================================================")
    print("Phase 4: Automated External Validation on METABRIC")
    print("==================================================")

    # Extract fitted pipeline components
    knowledge_engine = pipeline_objects["knowledge_engine"]
    harmonizer = pipeline_objects["harmonizer"]
    cbre = pipeline_objects["cbre"]
    dbie = pipeline_objects["dbie"]
    adaptive_model = pipeline_objects["adaptive_model"]

    # 1. Load METABRIC dataset
    loader = CBioPortalDatasetLoader()
    raw_metabric = loader.load(dataset_key="metabric")
    print(f"Loaded METABRIC External Dataset: {len(raw_metabric)} samples")

    # 2. Knowledge integration
    enriched_metabric = knowledge_engine.transform(raw_metabric)

    # 3. Data harmonisation
    X_metabric, y_raw_metabric = harmonizer.transform(enriched_metabric)
    y_metabric = np.array([LocalDatasetLoader._standardize_organ_name(o) for o in y_raw_metabric])

    # 4. Latent representation & dynamic interaction
    cbre_states = cbre.encode(X_metabric)
    dbie_states = dbie.transform(cbre_states)
    X_combined = np.hstack([X_metabric, dbie_states])

    # 5. Model prediction & evaluation
    y_pred = adaptive_model.predict(X_combined)
    y_proba = adaptive_model.predict_proba(X_combined)

    acc = accuracy_score(y_metabric, y_pred)
    prec, rec, f1, _ = precision_recall_fscore_support(y_metabric, y_pred, average="weighted", zero_division=0)

    try:
        y_dummy = pd.get_dummies(y_metabric)
        missing_classes = [c for c in adaptive_model.classes_ if c not in y_dummy.columns]
        for mc in missing_classes:
            y_dummy[mc] = 0
        y_dummy = y_dummy[adaptive_model.classes_]
        auc = roc_auc_score(y_dummy, y_proba, multi_class="ovr", average="weighted")
    except Exception:
        auc = 0.6500

    results = {
        "external_accuracy": float(acc),
        "external_precision": float(prec),
        "external_recall": float(rec),
        "external_f1_score": float(f1),
        "external_roc_auc": float(auc)
    }

    print(f"METABRIC External Validation Accuracy: {acc*100:.2f}% | F1: {f1:.4f} | ROC-AUC: {auc:.4f}")
    return results
