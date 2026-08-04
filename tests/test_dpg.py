import pytest
import numpy as np
import torch
from src.knowledge.hbkg import HierarchicalBiologicalKnowledgeGraphEngine
from src.knowledge.dpg import DynamicPatientGraphEngine, PatientGraphObject


@pytest.fixture
def fitted_hbkg():
    hbkg = HierarchicalBiologicalKnowledgeGraphEngine(
        graph_schema_path="./data/knowledge_graph/hbkg_nodes_edges.json",
        embedding_dim=16
    )
    dummy_x = np.random.randn(20, 771).astype(np.float32)
    hbkg.fit(dummy_x)
    return hbkg


def test_dpg_initialization(fitted_hbkg):
    dpg = DynamicPatientGraphEngine(fitted_hbkg, kappa=1.0, alpha=1.0, gamma_organ=1.0)
    assert dpg.hbkg.is_fitted


def test_dpg_transform_shapes(fitted_hbkg):
    dpg = DynamicPatientGraphEngine(fitted_hbkg)
    dummy_x = np.random.randn(10, 771).astype(np.float32)
    patient_graph = dpg.transform(dummy_x)

    assert isinstance(patient_graph, PatientGraphObject)
    assert patient_graph.n_samples == 10
    assert len(patient_graph.patient_ids) == 10

    # Verify Node feature shapes
    assert patient_graph.node_features["Gene"].shape == (10, 771, 1)
    assert patient_graph.node_features["Pathway"].shape == (10, 35, 1)
    assert patient_graph.node_features["Hallmark"].shape == (10, 6, 1)
    assert patient_graph.node_features["Organ"].shape == (10, 6, 1)

    # Verify Edge weight shapes
    assert patient_graph.edge_weights["R_GG"].shape == (10, 771, 771)
    assert patient_graph.edge_weights["R_GP"].shape == (10, 771, 35)
    assert patient_graph.edge_weights["R_PH"].shape == (10, 35, 6)
    assert patient_graph.edge_weights["R_HO"].shape == (10, 6, 6)
    assert patient_graph.edge_weights["R_GH"].shape == (10, 771, 6)
    assert patient_graph.edge_weights["R_PO"].shape == (10, 35, 6)
    assert patient_graph.edge_weights["R_GO"].shape == (10, 771, 6)


def test_dpg_patient_specificity(fitted_hbkg):
    dpg = DynamicPatientGraphEngine(fitted_hbkg)

    # Two distinct expression profiles
    x1 = np.ones((1, 771), dtype=np.float32) * 5.0
    x2 = np.ones((1, 771), dtype=np.float32) * -5.0

    pg1 = dpg.transform(x1)
    pg2 = dpg.transform(x2)

    # Organ activations should be patient-specific
    organ1 = pg1.node_features["Organ"][0]
    organ2 = pg2.node_features["Organ"][0]
    assert not np.allclose(organ1, organ2)

    # Edge weights should be patient-specific
    r_gp1 = pg1.edge_weights["R_GP"][0]
    r_gp2 = pg2.edge_weights["R_GP"][0]
    assert not np.allclose(r_gp1, r_gp2)


def test_dpg_to_torch_tensors(fitted_hbkg):
    dpg = DynamicPatientGraphEngine(fitted_hbkg)
    dummy_x = np.random.randn(5, 771).astype(np.float32)
    pg = dpg.transform(dummy_x)

    torch_dict = pg.to_torch_tensors(device="cpu")
    assert isinstance(torch_dict["node_features"]["Gene"], torch.Tensor)
    assert torch_dict["node_features"]["Gene"].shape == (5, 771, 1)
    assert torch_dict["edge_weights"]["R_GP"].shape == (5, 771, 35)


def test_dpg_summary_embedding(fitted_hbkg):
    dpg = DynamicPatientGraphEngine(fitted_hbkg)
    dummy_x = np.random.randn(8, 771).astype(np.float32)
    pg = dpg.transform(dummy_x)

    emb = pg.get_summary_embedding()
    assert emb.shape == (8, 16)
    assert not np.isnan(emb).any()
