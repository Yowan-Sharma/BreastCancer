import pytest
import numpy as np
from src.models.cbre import CancerBiologyRepresentationEngine
from src.models.dbie import DynamicBiologicalInteractionEngine
from src.models.adaptive_ensemble import AdaptivePredictionEngine
from src.models.reliability import ReliabilityUncertaintyEngine

def test_cbre_autoencoder():
    X_mock = np.random.randn(32, 20)
    cbre = CancerBiologyRepresentationEngine(latent_dim=6, epochs=5, batch_size=16)
    history = cbre.fit(X_mock)
    latent = cbre.encode(X_mock)
    
    assert latent.shape == (32, 6)
    assert history["final_loss"] <= history["initial_loss"]

def test_dbie_attention():
    latent_mock = np.random.randn(16, 6)
    dbie = DynamicBiologicalInteractionEngine(embed_dim=6, num_heads=2)
    dynamic_out = dbie.transform(latent_mock)
    
    assert dynamic_out.shape == (16, 6)

def test_adaptive_ensemble():
    X_tr = np.random.randn(50, 10)
    y_tr = np.random.choice(["Brain", "Liver", "Lung", "Bone"], 50)
    
    model = AdaptivePredictionEngine()
    model.fit(X_tr, y_tr)
    
    y_pred = model.predict(X_tr)
    y_proba = model.predict_proba(X_tr)
    
    assert len(y_pred) == 50
    assert y_proba.shape == (50, 4)
    assert np.allclose(y_proba.sum(axis=1), 1.0)

def test_reliability_ece():
    rel = ReliabilityUncertaintyEngine()
    y_true = np.array([1, 1, 0, 0, 1])
    y_prob = np.array([0.9, 0.8, 0.1, 0.2, 0.7])
    ece = rel.calculate_ece(y_true, y_prob, n_bins=5)
    assert 0.0 <= ece <= 1.0
