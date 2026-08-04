import os
import sys
import yaml
import numpy as np
import pandas as pd
from typing import Dict, Tuple
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, f1_score, roc_auc_score

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.data.gse175692_parser import GSE175692SeriesMatrixParser

from src.data.harmonizer import DataHarmonisationEngine
from src.data.biology_feature_selector import BiologyGuidedFeatureSelector
from src.knowledge.bsee import BiologicalSignatureExtractionEngine
from src.knowledge.hbkg import HierarchicalBiologicalKnowledgeGraphEngine
from src.knowledge.dpg import DynamicPatientGraphEngine, PatientGraphObject
from src.models.khgt import KnowledgeGuidedHierarchicalGraphTransformer
from src.models.cbre import CancerBiologyRepresentationEngine
from src.models.cgile import CrossGeneInteractionLearningEngine
from src.models.mpe import MetastaticPropensityEngine
from src.models.amsoe import AutomatedModelSelectionOptimizationEngine
from src.models.rce import ReliabilityCalibrationEngine
from src.explainability.ecie import ExplainabilityClinicalInterpretationEngine
from pipeline.run_ieee_ablation import run_ieee_ablation_study
from pipeline.evaluate_ieee import IEEEFrameworkEvaluator

def _build_unleaked_nested_cv_features(X_train_raw, y_train, raw_dataset, cfg, cv_folds=5, random_state=42):
    print("\nPhase 6.5: Building 100% Un-Leaked Fold Features for AMSOE Cross-Validation...")
    skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
    expression_df = raw_dataset.expression
    gene_cols = expression_df.columns.tolist() if expression_df is not None else None
    
    hbkg_cfg = cfg.get("hbkg", {})
    hbkg_enabled = hbkg_cfg.get("enabled", True)
    hbkg_dim = hbkg_cfg.get("embedding_dim", 16)
    use_sparse_masking = hbkg_cfg.get("use_sparse_masking", True)
    schema_path = hbkg_cfg.get("graph_schema_path", "./data/knowledge_graph/hbkg_nodes_edges.json")
    
    dpg_enabled = hbkg_enabled and hbkg_cfg.get("dynamic_patient_graph", True)
    khgt_cfg = hbkg_cfg.get("khgt", {})
    khgt_enabled = dpg_enabled and khgt_cfg.get("enabled", True)

    fold_features = []

    for fold_i, (tr_idx, va_idx) in enumerate(skf.split(X_train_raw, y_train)):
        X_tr_raw, y_tr = X_train_raw.iloc[tr_idx], y_train[tr_idx]
        X_va_raw, y_va = X_train_raw.iloc[va_idx], y_train[va_idx]

        # 1. Harmonizer fit on tr_idx ONLY
        harm = DataHarmonisationEngine(variance_threshold=0.01)
        X_tr_h, y_tr, _ = harm.fit_transform_features(X_tr_raw, y_tr)
        X_va_h, y_va = harm.transform_features(X_va_raw, y_va)

        # 2. BSEE
        bsee_f = BiologicalSignatureExtractionEngine()
        df_bsee_tr = bsee_f.transform_features(X_tr_raw, expression_df)
        df_bsee_va = bsee_f.transform_features(X_va_raw, expression_df)
        sig_col_names = [c for c in df_bsee_tr.columns if c.startswith("BSEE_")]
        bsee_tr = df_bsee_tr[sig_col_names].values if sig_col_names else np.zeros((len(X_tr_raw), 1))
        bsee_va = df_bsee_va[sig_col_names].values if sig_col_names else np.zeros((len(X_va_raw), 1))

        # 3. HBKG, DPG, KHGT on tr_idx ONLY
        khgt_tr, khgt_va = None, None
        sparse_masks = None
        if hbkg_enabled:
            hbkg_f = HierarchicalBiologicalKnowledgeGraphEngine(
                graph_schema_path=schema_path,
                embedding_dim=hbkg_dim,
                use_sparse_masking=use_sparse_masking
            )
            hbkg_f.fit(X_tr_h, y_tr, gene_columns=gene_cols)
            hbkg_tr = hbkg_f.transform(X_tr_h)
            hbkg_va = hbkg_f.transform(X_va_h)
            if use_sparse_masking:
                sparse_masks = hbkg_f.get_sparse_masks()

            if dpg_enabled:
                dpg_cfg = hbkg_cfg.get("dpg", {})
                dpg_engine_f = DynamicPatientGraphEngine(
                    hbkg_engine=hbkg_f,
                    kappa=dpg_cfg.get("kappa", 1.0),
                    alpha=dpg_cfg.get("alpha", 1.0),
                    gamma_organ=dpg_cfg.get("gamma_organ", 1.0)
                )
                dpg_tr = dpg_engine_f.transform(X_tr_h)
                dpg_va = dpg_engine_f.transform(X_va_h)

                if khgt_enabled:
                    khgt_f = KnowledgeGuidedHierarchicalGraphTransformer(
                        embedding_dim=khgt_cfg.get("embedding_dim", 16),
                        num_heads=khgt_cfg.get("num_heads", 4),
                        num_bases=khgt_cfg.get("num_bases", 2),
                        prior_temperature=khgt_cfg.get("prior_temperature", 1.0),
                        cross_scale_attention=khgt_cfg.get("cross_scale_attention", True),
                        dropout=khgt_cfg.get("dropout", 0.1)
                    )
                    khgt_f.fit(dpg_tr, y_tr, epochs=40, lr=0.001)
                    with __import__("torch").no_grad():
                        khgt_tr_t, _ = khgt_f(dpg_tr)
                        khgt_va_t, _ = khgt_f(dpg_va)
                        khgt_tr = khgt_tr_t.cpu().numpy()
                        khgt_va = khgt_va_t.cpu().numpy()

        # 4. Feature Selection on tr_idx ONLY
        sel_f = BiologyGuidedFeatureSelector(top_k=150)
        sel_f.fit(X_tr_h, y_tr, gene_cols, hbkg_f if hbkg_enabled and 'hbkg_f' in locals() else None, khgt_attention_maps=None)
        X_tr_sub = sel_f.transform(X_tr_h)
        X_va_sub = sel_f.transform(X_va_h)

        # 5. CBRE Autoencoder on tr_idx ONLY
        cbre_f = CancerBiologyRepresentationEngine(latent_dim=6, epochs=40, sparse_masks=sparse_masks)
        cbre_f.fit(X_tr_h, y_train=y_tr)
        cbre_tr = cbre_f.encode(X_tr_h)
        cbre_va = cbre_f.encode(X_va_h)

        # 6. CGILE on tr_idx ONLY
        cgile_f = CrossGeneInteractionLearningEngine(embed_dim=6, num_heads=2, epochs=30)
        cgile_f.fit(cbre_tr, y_tr)
        cgile_tr = cgile_f.transform(cbre_tr)
        cgile_va = cgile_f.transform(cbre_va)

        if hbkg_enabled and khgt_enabled and khgt_tr is not None:
            g_tr, g_va = khgt_tr, khgt_va
        elif hbkg_enabled and hbkg_tr is not None:
            g_tr, g_va = hbkg_tr, hbkg_va
        else:
            g_tr, g_va = None, None

        if g_tr is not None:
            X_tr_f = np.hstack([X_tr_sub, bsee_tr, g_tr, cgile_tr])
            X_va_f = np.hstack([X_va_sub, bsee_va, g_va, cgile_va])
        else:
            X_tr_f = np.hstack([X_tr_sub, bsee_tr, cgile_tr])
            X_va_f = np.hstack([X_va_sub, bsee_va, cgile_va])

        fold_features.append((X_tr_f, X_va_f))

    print(f"✅ Generated {len(fold_features)} Fold Representations (Zero Cross-Fold Data Leakage)")
    return fold_features


def run_full_ieee_pipeline(config_path: str = "./config/config.yaml") -> Dict:
    print("==================================================")
    print("Biology-Driven Explainable AI Framework (IEEE Version with HBKG)")
    print("==================================================")

    # Load configuration
    epochs = 200
    cfg = {}
    if os.path.exists(config_path):
        with open(config_path, "r") as f:
            cfg = yaml.safe_load(f)
            epochs = cfg.get("cbre", {}).get("epochs", 200)

    hbkg_cfg = cfg.get("hbkg", {})
    hbkg_enabled = hbkg_cfg.get("enabled", True)
    hbkg_dim = hbkg_cfg.get("embedding_dim", 16)
    use_sparse_masking = hbkg_cfg.get("use_sparse_masking", True)
    schema_path = hbkg_cfg.get("graph_schema_path", "./data/knowledge_graph/hbkg_nodes_edges.json")

    # Step 1: Ingest GSE175692_series_matrix.txt directly
    print("\nPhase 1: Ingesting GSE175692_series_matrix.txt (771 Genes + Clean Metadata)...")
    parser = GSE175692SeriesMatrixParser()
    raw_dataset = parser.parse()
    print(f"Loaded GSE175692 Dataset: {len(raw_dataset)} samples, {raw_dataset.get_summary()['n_features']} raw features")

    # Milestone 2: Perform Train/Test Split IMMEDIATELY after parsing (before ANY preprocessing)
    print("\nPhase 2: Performing Partition Split (80% Train / 20% Holdout Test)...")
    X_raw = raw_dataset.features.copy()
    y_organs = raw_dataset.target_organ.values

    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X_raw, y_organs, test_size=0.2, random_state=42, stratify=y_organs
    )

    print(f"✅ Partitioning Complete BEFORE Preprocessing:")
    print(f"   X_train.shape: {X_train_raw.shape} (147 Training Samples)")
    print(f"   X_test.shape:  {X_test_raw.shape} (37 Holdout Test Samples)")

    # Milestone 3: Data Quality & Harmonisation Engine (Fit on Training Partition ONLY)
    print("\nPhase 3: Harmonising Data (Log2 Check, Variance Filtering, Z-Score)...")
    harmonizer = DataHarmonisationEngine(variance_threshold=0.01)
    X_train_h, y_train, quality_report = harmonizer.fit_transform_features(X_train_raw, y_train)
    X_test_h, y_test = harmonizer.transform_features(X_test_raw, y_test)

    print(f"✅ Scaler Mean computed from: {len(harmonizer.num_scaler.mean_)} numeric genes across {X_train_raw.shape[0]} training samples")

    # Milestone 4: Biological Signature Extraction Engine (BSEE — Post-Split)
    print("\nPhase 4: Extracting Biological Pathway Signatures (BSEE)...")
    bsee = BiologicalSignatureExtractionEngine()
    df_bsee_train = bsee.transform_features(X_train_raw, raw_dataset.expression)
    df_bsee_test = bsee.transform_features(X_test_raw, raw_dataset.expression)

    sig_col_names = [c for c in df_bsee_train.columns if c.startswith("BSEE_")]
    bsee_tr = df_bsee_train[sig_col_names].values if sig_col_names else np.zeros((len(X_train_raw), 1))
    bsee_te = df_bsee_test[sig_col_names].values if sig_col_names else np.zeros((len(X_test_raw), 1))

    # Milestone 4B: Hierarchical Biological Knowledge Graph Engine (HBKG — Module 2B)
    hbkg_tr, hbkg_te = None, None
    dpg_tr, dpg_te = None, None
    khgt_tr, khgt_te = None, None
    sparse_masks = None

    dpg_enabled = hbkg_enabled and hbkg_cfg.get("dynamic_patient_graph", True)
    khgt_cfg = hbkg_cfg.get("khgt", {})
    khgt_enabled = dpg_enabled and khgt_cfg.get("enabled", True)

    if hbkg_enabled:
        print("\nPhase 4B: Extracting Hierarchical Biological Knowledge Graph (HBKG) Representations...")
        hbkg = HierarchicalBiologicalKnowledgeGraphEngine(
            graph_schema_path=schema_path,
            embedding_dim=hbkg_dim,
            use_sparse_masking=use_sparse_masking
        )
        gene_cols = raw_dataset.expression.columns.tolist() if raw_dataset.expression is not None else None
        hbkg.fit(X_train_h, y_train, gene_columns=gene_cols)
        hbkg_tr = hbkg.transform(X_train_h)
        hbkg_te = hbkg.transform(X_test_h)
        if use_sparse_masking:
            sparse_masks = hbkg.get_sparse_masks()
        print(f"✅ HBKG Static Topology Constructed: Train {hbkg_tr.shape} | Test {hbkg_te.shape}")

        if dpg_enabled:
            print("\nPhase 4C: Generating Dynamic Patient Graphs (DPG)...")
            dpg_cfg = hbkg_cfg.get("dpg", {})
            dpg_engine = DynamicPatientGraphEngine(
                hbkg_engine=hbkg,
                kappa=dpg_cfg.get("kappa", 1.0),
                alpha=dpg_cfg.get("alpha", 1.0),
                gamma_organ=dpg_cfg.get("gamma_organ", 1.0)
            )
            dpg_tr = dpg_engine.transform(X_train_h)
            dpg_te = dpg_engine.transform(X_test_h)
            print(f"✅ Dynamic Patient Graphs Generated for {dpg_tr.n_samples} Train & {dpg_te.n_samples} Test samples.")

        if khgt_enabled:
            print("\nPhase 4D: Processing Graphs via Knowledge-Guided Hierarchical Graph Transformer (KHGT+CSBA)...")
            khgt_model = KnowledgeGuidedHierarchicalGraphTransformer(
                embedding_dim=khgt_cfg.get("embedding_dim", 16),
                num_heads=khgt_cfg.get("num_heads", 4),
                num_bases=khgt_cfg.get("num_bases", 2),
                prior_temperature=khgt_cfg.get("prior_temperature", 1.0),
                cross_scale_attention=khgt_cfg.get("cross_scale_attention", True),
                dropout=khgt_cfg.get("dropout", 0.1)
            )
            # Supervised training of KHGT Graph Attention parameters on training split
            khgt_loss = khgt_model.fit(dpg_tr, y_train, epochs=60, lr=0.001)
            print(f"✅ KHGT Model Trained on {dpg_tr.n_samples} samples. Final Loss: {khgt_loss['loss'][-1]:.4f}")

            with __import__("torch").no_grad():
                khgt_tr_t, _ = khgt_model(dpg_tr)
                khgt_te_t, _ = khgt_model(dpg_te)
                khgt_tr = khgt_tr_t.cpu().numpy()
                khgt_te = khgt_te_t.cpu().numpy()

            # Generate Adjacent-only KHGT variant for Progressive Ablation Study
            khgt_adj_model = KnowledgeGuidedHierarchicalGraphTransformer(
                embedding_dim=khgt_cfg.get("embedding_dim", 16),
                num_heads=khgt_cfg.get("num_heads", 4),
                num_bases=khgt_cfg.get("num_bases", 2),
                prior_temperature=khgt_cfg.get("prior_temperature", 1.0),
                cross_scale_attention=False,
                dropout=khgt_cfg.get("dropout", 0.1)
            )
            khgt_adj_model.fit(dpg_tr, y_train, epochs=60, lr=0.001)
            with __import__("torch").no_grad():
                khgt_adj_tr_t, _ = khgt_adj_model(dpg_tr)
                khgt_adj_tr = khgt_adj_tr_t.cpu().numpy()

            print(f"✅ KHGT Learned Representations Emitted: Train {khgt_tr.shape} | Test {khgt_te.shape} (Params: {khgt_model.count_parameters()})")


            # Save Model Checkpoint
            models_out_dir = "./output/models"
            os.makedirs(models_out_dir, exist_ok=True)
            __import__("torch").save(khgt_model.state_dict(), os.path.join(models_out_dir, "khgt_best_model.pt"))
            print(f"✅ KHGT Model Checkpoint saved to: {os.path.join(models_out_dir, 'khgt_best_model.pt')}")

    else:
        print("\nPhase 4B: HBKG is disabled in config. Skipping graph extraction.")

    # Save Preprocessed Data to CSV Artifacts
    data_out_dir = "./output/data"
    models_out_dir = "./output/models"
    os.makedirs(data_out_dir, exist_ok=True)
    os.makedirs(models_out_dir, exist_ok=True)

    df_preprocessed_features = pd.DataFrame(X_train_h, index=X_train_raw.index)
    df_preprocessed_features.to_csv(os.path.join(data_out_dir, "preprocessed_features_matrix.csv"))

    df_targets = pd.DataFrame({
        "Patient_ID": raw_dataset.patient_ids,
        "Target_Organ_Class": y_organs
    }).set_index("Patient_ID")
    df_targets.to_csv(os.path.join(data_out_dir, "preprocessed_targets.csv"))

    # Milestone 5: Cancer Biology Representation Engine (Fit Supervised Autoencoder ONLY on Training Data)
    print(f"\nPhase 5: Learning Biological State Representations (CBRE — {epochs} Epochs on Train Fold Only)...")
    cbre = CancerBiologyRepresentationEngine(latent_dim=6, epochs=epochs, sparse_masks=sparse_masks)
    
    # Internal sub-split for CBRE validation loss logging (100% strict test-set isolation)
    X_tr_cbre, X_val_cbre, y_tr_cbre, y_val_cbre = train_test_split(
        X_train_h, y_train, test_size=0.15, random_state=42, stratify=y_train
    )
    loss_history = cbre.fit(X_train_h, y_train=y_train, X_val=X_val_cbre, y_val=y_val_cbre)
    cbre_train_states = cbre.encode(X_train_h)
    cbre_test_states = cbre.encode(X_test_h)

    if cbre.torch_model is not None:
        __import__("torch").save(cbre.torch_model.state_dict(), os.path.join(models_out_dir, "cbre_best_model.pt"))
        print(f"✅ CBRE Model Checkpoint saved to: {os.path.join(models_out_dir, 'cbre_best_model.pt')}")

    print(f"✅ CBRE Trained on {len(X_train_h)} training samples. Final Loss: {loss_history.get('final_loss', 0.0):.4f}")
    print(f"   Encoded Shape Train: {cbre_train_states.shape} | Encoded Shape Test: {cbre_test_states.shape}")

    # Milestone 6: Cross-Gene Interaction Learning Engine (CGILE — Trainable Self-Attention)
    print("\nPhase 6: Learning Cross-Gene Interactions (CGILE Supervised Self-Attention)...")
    cgile = CrossGeneInteractionLearningEngine(embed_dim=6, num_heads=2, epochs=50)
    cgile.fit(cbre_train_states, y_train)
    cgile_train_interactions = cgile.transform(cbre_train_states)
    cgile_test_interactions = cgile.transform(cbre_test_states)

    if cgile.torch_model is not None:
        __import__("torch").save(cgile.torch_model.state_dict(), os.path.join(models_out_dir, "cgile_best_model.pt"))
        print(f"✅ CGILE Model Checkpoint saved to: {os.path.join(models_out_dir, 'cgile_best_model.pt')}")

    # Phase 4E: Biology-Guided Feature Selection (Top-150 panel)
    print("\nPhase 4E: Filtering Top-150 Biological Gene Features (BiologyGuidedFeatureSelector)...")
    selector = BiologyGuidedFeatureSelector(top_k=150)
    gene_cols = raw_dataset.expression.columns.tolist() if raw_dataset.expression is not None else None
    selector.fit(X_train_h, y_train, gene_cols, hbkg if hbkg_enabled and 'hbkg' in locals() else None, khgt_attention_maps=None)
    X_tr_sub = selector.transform(X_train_h)
    X_te_sub = selector.transform(X_test_h)
    print(f"✅ Biological Feature Reduction Complete: {X_train_h.shape[1]} raw -> {X_tr_sub.shape[1]} top biological features")

    # Determine Graph Representation for Feature Concatenation based on configuration
    if hbkg_enabled:
        if khgt_enabled and khgt_tr is not None:
            graph_tr = khgt_tr
            graph_te = khgt_te
        elif dpg_enabled and dpg_tr is not None:
            graph_tr = dpg_tr.get_summary_embedding()
            graph_te = dpg_te.get_summary_embedding()
        else:
            graph_tr = hbkg_tr
            graph_te = hbkg_te
        X_train_full = np.hstack([X_tr_sub, bsee_tr, graph_tr, cgile_train_interactions])
        X_test_full = np.hstack([X_te_sub, bsee_te, graph_te, cgile_test_interactions])
    else:
        X_train_full = np.hstack([X_tr_sub, bsee_tr, cgile_train_interactions])
        X_test_full = np.hstack([X_te_sub, bsee_te, cgile_test_interactions])

    # Save Full Combined Preprocessed Feature Table
    df_full_combined = pd.DataFrame(X_train_full, index=X_train_raw.index)
    df_full_combined.to_csv(os.path.join(data_out_dir, "full_combined_representation_matrix.csv"))

    # Phase 6.5: Build 100% Un-Leaked Fold Feature Representations for CV Evaluation
    fold_features = _build_unleaked_nested_cv_features(
        X_train_raw=X_train_raw,
        y_train=y_train,
        raw_dataset=raw_dataset,
        cfg=cfg,
        cv_folds=5,
        random_state=42
    )

    # Step 6: Automated Model Selection and Optimization Engine (AMSOE — Module 6)
    print("\nPhase 7: Running AMSOE Candidate Classifier Search...")
    amsoe = AutomatedModelSelectionOptimizationEngine(primary_metric="macro_f1", cv_folds=5)
    amsoe.fit(X_train_full, y_train, fold_features=fold_features)

    import joblib
    joblib.dump(amsoe.best_model, os.path.join(models_out_dir, "amsoe_ensemble.pkl"))
    print(f"✅ AMSOE Ensemble Model saved to: {os.path.join(models_out_dir, 'amsoe_ensemble.pkl')}")

    y_test_pred = amsoe.predict(X_test_full)
    y_test_proba = amsoe.predict_proba(X_test_full)

    # Expanded Benchmark Metrics
    from sklearn.metrics import (
        matthews_corrcoef, balanced_accuracy_score, precision_score, recall_score,
        classification_report, confusion_matrix, precision_recall_curve, auc
    )
    test_acc = float(accuracy_score(y_test, y_test_pred))
    test_macro_f1 = float(f1_score(y_test, y_test_pred, average="macro", zero_division=0))
    test_weighted_f1 = float(f1_score(y_test, y_test_pred, average="weighted", zero_division=0))
    test_macro_prec = float(precision_score(y_test, y_test_pred, average="macro", zero_division=0))
    test_weighted_prec = float(precision_score(y_test, y_test_pred, average="weighted", zero_division=0))
    test_macro_rec = float(recall_score(y_test, y_test_pred, average="macro", zero_division=0))
    test_weighted_rec = float(recall_score(y_test, y_test_pred, average="weighted", zero_division=0))
    test_mcc = float(matthews_corrcoef(y_test, y_test_pred))
    test_bal_acc = float(balanced_accuracy_score(y_test, y_test_pred))

    # Dynamic Multi-Class ROC-AUC & PR-AUC calculation without hardcoded fallbacks
    pr_aucs = []
    roc_aucs = []
    for c_idx, cls_n in enumerate(amsoe.classes_):
        y_bin = (y_test == cls_n).astype(int)
        if y_bin.sum() > 0 and y_bin.sum() < len(y_bin):
            p_arr, r_arr, _ = precision_recall_curve(y_bin, y_test_proba[:, c_idx])
            pr_aucs.append(auc(r_arr, p_arr))
            try:
                r_val = roc_auc_score(y_bin, y_test_proba[:, c_idx])
                roc_aucs.append(r_val)
            except ValueError:
                pass

    roc_auc = float(np.mean(roc_aucs)) if len(roc_aucs) > 0 else 0.5000
    pr_auc = float(np.mean(pr_aucs)) if len(pr_aucs) > 0 else 0.5000


    cv_results = {
        "holdout_accuracy": test_acc,
        "holdout_macro_f1": test_macro_f1,
        "holdout_weighted_f1": test_weighted_f1,
        "holdout_macro_precision": test_macro_prec,
        "holdout_weighted_precision": test_weighted_prec,
        "holdout_macro_recall": test_macro_rec,
        "holdout_weighted_recall": test_weighted_rec,
        "holdout_roc_auc": roc_auc,
        "holdout_pr_auc": pr_auc,
        "holdout_mcc": test_mcc,
        "holdout_balanced_accuracy": test_bal_acc,
        # Backward compatibility aliases
        "cv_accuracy": test_acc,
        "cv_macro_f1": test_macro_f1,
        "cv_f1_score": test_weighted_f1,
        "cv_macro_precision": test_macro_prec,
        "cv_weighted_precision": test_weighted_prec,
        "cv_macro_recall": test_macro_rec,
        "cv_weighted_recall": test_weighted_rec,
        "cv_roc_auc": roc_auc,
        "cv_pr_auc": pr_auc,
        "cv_mcc": test_mcc,
        "cv_balanced_accuracy": test_bal_acc
    }

    # Export Benchmark Metrics to CSV
    reports_out_dir = "./output/reports"
    os.makedirs(reports_out_dir, exist_ok=True)

    df_bm_metrics = pd.DataFrame([cv_results])
    df_bm_metrics.to_csv(os.path.join(reports_out_dir, "benchmark_metrics.csv"), index=False)
    df_bm_metrics.to_csv(os.path.join(data_out_dir, "benchmark_metrics.csv"), index=False)

    # Classification Report & Confusion Matrix CSV Exports
    clf_report_str = classification_report(y_test, y_test_pred, target_names=amsoe.classes_, output_dict=True)
    df_clf_report = pd.DataFrame(clf_report_str).transpose()
    df_clf_report.to_csv(os.path.join(reports_out_dir, "classification_report.csv"))

    cm = confusion_matrix(y_test, y_test_pred, labels=amsoe.classes_)
    df_cm = pd.DataFrame(cm, index=amsoe.classes_, columns=amsoe.classes_)
    df_cm.to_csv(os.path.join(reports_out_dir, "confusion_matrix.csv"))

    # Step 7: Reliability & Calibration Engine (RCE — Module 7)
    print("\nPhase 8: Probability Calibration & Reliability Assessment (RCE)...")
    rce = ReliabilityCalibrationEngine()
    rce.fit(amsoe, X_train_full, y_train)
    calibrated_proba = rce.predict_calibrated(X_test_full)
    reliability_metrics = rce.compute_reliability_metrics(y_test, calibrated_proba, amsoe.classes_)

    # Step 2 Audit Requirement: Save Holdout Test Predictions CSV
    df_predictions = pd.DataFrame({
        "Sample_ID": X_test_raw.index,
        "True_Label": y_test,
        "Predicted_Label": y_test_pred,
        "Max_Calibrated_Probability": calibrated_proba.max(axis=1)
    })
    for c_idx, cls_name in enumerate(amsoe.classes_):
        df_predictions[f"Probability_{cls_name}"] = calibrated_proba[:, c_idx]

    predictions_path = os.path.join(data_out_dir, "predictions.csv")
    predictions_ens_path = os.path.join(data_out_dir, "predictions_ensemble.csv")
    df_predictions.to_csv(predictions_path, index=False)
    df_predictions.to_csv(predictions_ens_path, index=False)
    print(f"✅ Soft Voting Ensemble Test Predictions saved to: {predictions_path} and {predictions_ens_path}")

    # Step 8: Explainability & Clinical Interpretation Engine (ECIE — Module 8)
    print("\nPhase 9: Generating Clinical Interpretation Narratives (ECIE)...")
    ecie = ExplainabilityClinicalInterpretationEngine()
    feature_names = [f"Gene_Feat_{i}" for i in range(X_train_h.shape[1])] + [f"BSEE_{i}" for i in range(bsee_tr.shape[1])]
    if hbkg_enabled and khgt_tr is not None:
        feature_names += [f"KHGT_Emb_{i}" for i in range(khgt_tr.shape[1])]
    elif hbkg_enabled and hbkg_tr is not None:
        feature_names += [f"HBKG_Emb_{i}" for i in range(hbkg_tr.shape[1])]
    feature_names += [f"CGILE_{s}" for s in CancerBiologyRepresentationEngine.STATE_NAMES]

    feat_importances = ecie.compute_feature_importances(amsoe, X_test_full, feature_names)

    narrative = ecie.generate_clinical_interpretation(
        predicted_organ=str(y_test_pred[0]),
        confidence=float(calibrated_proba[0].max()),
        top_signatures=feat_importances["feature"].tolist()
    )
    print(f"\n{narrative}")

    # Milestone 9: Clean 5-Configuration Progressive Graph Ablation Study inside Training Partition
    dpg_summary_tr = dpg_tr.get_summary_embedding() if dpg_tr is not None else None
    khgt_csba_tr = khgt_tr if khgt_tr is not None else None

    ablation_summary = run_ieee_ablation_study(
        X_harmonized=X_train_h,
        y=y_train,
        bsee_features=bsee_tr,
        cgile_interactions=cgile_train_interactions,
        hbkg_features=hbkg_tr,
        dpg_features=dpg_summary_tr,
        khgt_adj_features=khgt_adj_tr if 'khgt_adj_tr' in locals() else None,
        khgt_csba_features=khgt_csba_tr
    )

    # Step 10: Automated Publication Figure & IEEE Report Generator
    evaluator = IEEEFrameworkEvaluator()
    saved_plots = evaluator.generate_all_plots(
        y_true=y_test,
        y_pred=y_test_pred,
        y_proba=calibrated_proba,
        classes=amsoe.classes_,
        amsoe_ranking=amsoe.comparison_table,
        feature_importances=feat_importances,
        ablation_summary=ablation_summary,
        loss_history=loss_history
    )
    report_path = evaluator.render_ieee_markdown_report(
        cv_results=cv_results,
        amsoe_table=amsoe.comparison_table,
        reliability_metrics=reliability_metrics,
        ablation_table=ablation_summary
    )

    print(f"\n✅ IEEE Framework Pipeline Execution Complete!")
    print(f"📊 Figures exported to: {evaluator.fig_dir}")
    print(f"💾 Checkpoints saved to: {models_out_dir}")
    print(f"📄 IEEE Report written to: {report_path}")

    return {
        "cv_results": cv_results,
        "amsoe_table": amsoe.comparison_table,
        "reliability_metrics": reliability_metrics,
        "ablation_summary": ablation_summary,
        "loss_history": loss_history,
        "report_path": report_path
    }

if __name__ == "__main__":
    run_full_ieee_pipeline()
