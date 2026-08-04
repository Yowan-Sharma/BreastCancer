import pytest
import numpy as np
import torch
from src.knowledge.hbkg import HierarchicalBiologicalKnowledgeGraphEngine
from src.knowledge.dpg import DynamicPatientGraphEngine
from src.models.khgt import KnowledgeGuidedHierarchicalGraphTransformer


@pytest.fixture
def sample_patient_graph():
    hbkg = HierarchicalBiologicalKnowledgeGraphEngine(
        graph_schema_path="./data/knowledge_graph/hbkg_nodes_edges.json",
        embedding_dim=16
    )
    dummy_x = np.random.randn(8, 771).astype(np.float32)
    hbkg.fit(dummy_x)
    dpg = DynamicPatientGraphEngine(hbkg)
    return dpg.transform(dummy_x)


def test_khgt_initialization():
    model = KnowledgeGuidedHierarchicalGraphTransformer(
        embedding_dim=16,
        num_heads=4,
        num_bases=2,
        prior_temperature=1.0,
        cross_scale_attention=True
    )
    params = model.count_parameters()
    print(f"KHGT Total Parameters: {params}")
    # Enforce parameter efficiency constraint (< 15,000 parameters)
    assert params <= 15000
    assert params >= 5000



def test_khgt_forward_pass(sample_patient_graph):
    model = KnowledgeGuidedHierarchicalGraphTransformer(
        embedding_dim=16,
        num_heads=4,
        num_bases=2,
        prior_temperature=1.0,
        cross_scale_attention=True
    )
    model.eval()

    with torch.no_grad():
        Z_khgt, attn_maps = model(sample_patient_graph)

    assert Z_khgt.shape == (8, 16)
    assert not torch.isnan(Z_khgt).any()

    # Verify 7 attention maps
    assert len(attn_maps) == 7
    for r in ["R_GG", "R_GP", "R_PH", "R_HO", "R_GH", "R_PO", "R_GO"]:
        assert r in attn_maps
        assert not torch.isnan(attn_maps[r]).any()


def test_khgt_backward_pass(sample_patient_graph):
    model = KnowledgeGuidedHierarchicalGraphTransformer(
        embedding_dim=16,
        num_heads=4,
        num_bases=2,
        prior_temperature=1.0,
        cross_scale_attention=True
    )
    model.train()

    Z_khgt, _ = model(sample_patient_graph)
    loss = Z_khgt.sum()
    loss.backward()

    # Check gradients exist and are not NaN for active parameters
    grad_count = 0
    for name, param in model.named_parameters():
        if param.requires_grad and param.grad is not None:
            assert not torch.isnan(param.grad).any(), f"Parameter {name} gradient contains NaNs."
            grad_count += 1
    assert grad_count > 0, "No model parameters received gradients."



def test_khgt_adjacent_only_mode(sample_patient_graph):
    model = KnowledgeGuidedHierarchicalGraphTransformer(
        embedding_dim=16,
        num_heads=4,
        num_bases=2,
        cross_scale_attention=False
    )
    model.eval()

    with torch.no_grad():
        Z_khgt, attn_maps = model(sample_patient_graph)

    assert Z_khgt.shape == (8, 16)
    assert len(attn_maps) == 4  # Adjacent relations only


def test_khgt_fit_method(sample_patient_graph):
    model = KnowledgeGuidedHierarchicalGraphTransformer(
        embedding_dim=16,
        num_heads=4,
        num_bases=2,
        cross_scale_attention=True
    )
    y_dummy = np.array(["Bone", "Brain", "Liver", "Lung/Pleura", "Lymph Node", "Other", "Bone", "Brain"])
    
    # Capture initial basis parameters
    init_basis_k = model.basis_K.clone().detach()

    history = model.fit(sample_patient_graph, y_dummy, epochs=10, lr=0.01)

    assert "loss" in history
    assert len(history["loss"]) == 10
    # Verify loss decreases
    assert history["loss"][-1] < history["loss"][0]

    # Verify basis parameters updated
    assert not torch.equal(init_basis_k, model.basis_K)

