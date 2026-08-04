import os
import pytest
import yaml
import numpy as np
import pandas as pd
from src.knowledge.hbkg import HierarchicalBiologicalKnowledgeGraphEngine
from src.models.cbre import CancerBiologyRepresentationEngine
from pipeline.train_ieee_pipeline import run_full_ieee_pipeline

def test_hbkg_initialization():
    hbkg = HierarchicalBiologicalKnowledgeGraphEngine(
        graph_schema_path="./data/knowledge_graph/hbkg_nodes_edges.json",
        embedding_dim=16
    )
    struct = hbkg.get_graph_structure()
    assert struct["n_genes"] == 771
    assert struct["n_pathways"] == 35
    assert struct["n_hallmarks"] == 6
    assert struct["n_organs"] == 6
    assert struct["embedding_dim"] == 16

def test_hbkg_matrices():
    hbkg = HierarchicalBiologicalKnowledgeGraphEngine(
        graph_schema_path="./data/knowledge_graph/hbkg_nodes_edges.json"
    )
    M_GP, M_PH, W_HO, A_PPI = hbkg.build_matrices()
    assert M_GP.shape == (771, 35)
    assert M_PH.shape == (35, 6)
    assert W_HO.shape == (6, 6)
    assert A_PPI.shape == (771, 771)

def test_hbkg_full_graph_tensors():
    hbkg = HierarchicalBiologicalKnowledgeGraphEngine(
        graph_schema_path="./data/knowledge_graph/hbkg_nodes_edges.json"
    )
    tensors = hbkg.get_full_graph_tensors()
    assert tensors["B_GH"].shape == (771, 6)
    assert tensors["B_PO"].shape == (35, 6)
    assert tensors["B_GO"].shape == (771, 6)

def test_hbkg_serialization(tmp_path):
    hbkg = HierarchicalBiologicalKnowledgeGraphEngine(
        graph_schema_path="./data/knowledge_graph/hbkg_nodes_edges.json"
    )
    hbkg.build_matrices()
    save_file = str(tmp_path / "hbkg_cache.npz")
    hbkg.save_graph(save_file)

    hbkg2 = HierarchicalBiologicalKnowledgeGraphEngine(
        graph_schema_path="./data/knowledge_graph/hbkg_nodes_edges.json"
    )
    hbkg2.load_graph(save_file)
    assert np.allclose(hbkg.M_GP, hbkg2.M_GP)
    assert np.allclose(hbkg.W_HO, hbkg2.W_HO)


def test_hbkg_transform():
    hbkg = HierarchicalBiologicalKnowledgeGraphEngine(
        graph_schema_path="./data/knowledge_graph/hbkg_nodes_edges.json",
        embedding_dim=16
    )
    dummy_x = np.random.randn(20, 771).astype(np.float32)
    H_hbkg = hbkg.fit_transform(dummy_x)
    assert H_hbkg.shape == (20, 16)
    assert not np.isnan(H_hbkg).any()

def test_cbre_sparse_masking():
    hbkg = HierarchicalBiologicalKnowledgeGraphEngine(
        graph_schema_path="./data/knowledge_graph/hbkg_nodes_edges.json"
    )
    sparse_masks = hbkg.get_sparse_masks()
    cbre = CancerBiologyRepresentationEngine(latent_dim=6, epochs=5, sparse_masks=sparse_masks)
    
    dummy_x = np.random.randn(30, 771).astype(np.float32)
    dummy_y = np.array(["Bone"] * 10 + ["Liver"] * 10 + ["Brain"] * 10)
    
    history = cbre.fit(dummy_x, dummy_y)
    encoded = cbre.encode(dummy_x)
    assert encoded.shape == (30, 6)
    assert not np.isnan(encoded).any()
    assert "final_loss" in history

def test_pipeline_integration_hbkg_enabled(tmp_path):
    cfg_fast_path = str(tmp_path / "config_fast.yaml")
    with open("./config/config.yaml", "r") as f:
        cfg = yaml.safe_load(f)
    
    cfg["hbkg"]["enabled"] = True
    cfg["cbre"]["epochs"] = 10  # Fast test execution
    
    with open(cfg_fast_path, "w") as f:
        yaml.dump(cfg, f)
        
    res = run_full_ieee_pipeline(config_path=cfg_fast_path)
    assert "cv_results" in res
    assert res["cv_results"]["cv_macro_f1"] > 0.50
    assert "report_path" in res

def test_pipeline_backward_compatibility_toggle(tmp_path):
    cfg_disabled_path = str(tmp_path / "config_disabled.yaml")
    with open("./config/config.yaml", "r") as f:
        cfg = yaml.safe_load(f)
    
    cfg["hbkg"]["enabled"] = False
    cfg["cbre"]["epochs"] = 10  # Fast test execution
    
    with open(cfg_disabled_path, "w") as f:
        yaml.dump(cfg, f)
        
    res = run_full_ieee_pipeline(config_path=cfg_disabled_path)
    assert "cv_results" in res
    assert res["cv_results"]["cv_macro_f1"] > 0.50
