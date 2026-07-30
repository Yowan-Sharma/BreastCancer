import pytest
import numpy as np
from src.models.cbre import CancerBiologyRepresentationEngine
from src.models.cgile import CrossGeneInteractionLearningEngine
from src.models.amsoe import AutomatedModelSelectionOptimizationEngine
from src.models.rce import ReliabilityCalibrationEngine

def test_cbre_state_encoder():
    X = np.random.randn(32, 50)
    cbre = CancerBiologyRepresentationEngine(latent_dim=6, epochs=5)
    cbre.fit(X)
    states = cbre.encode(X)
    assert states.shape == (32, 6)

def test_cgile_attention():
    states = np.random.randn(16, 6)
    cgile = CrossGeneInteractionLearningEngine(embed_dim=6, num_heads=2)
    interactions = cgile.transform(states)
    assert interactions.shape == (16, 6)

def test_amsoe_classifier_comparison():
    X = np.random.randn(60, 20)
    y = np.random.choice(["Brain", "Bone", "Liver", "Lung/Pleura", "Lymph Node", "Other"], 60)
    
    amsoe = AutomatedModelSelectionOptimizationEngine(cv_folds=2, n_iter_search=2)
    amsoe.fit(X, y)
    
    assert amsoe.best_model_name is not None
    assert amsoe.comparison_table is not None
    assert len(amsoe.comparison_table) >= 3

def test_rce_calibration():
    rce = ReliabilityCalibrationEngine()
    y_true = np.array([1, 0, 1, 0, 1])
    y_prob = np.array([0.85, 0.15, 0.75, 0.20, 0.90])
    ece = rce.calculate_ece(y_true, y_prob)
    assert 0.0 <= ece <= 1.0
