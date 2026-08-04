import numpy as np
from dataclasses import dataclass, field
from typing import Dict, List, Any, Optional

try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


@dataclass
class PatientGraphObject:
    """
    Central Data Structure representing sample-wise or batch-wise 
    Dynamic Patient Graphs generated from HBKG + Patient Expression.
    """
    n_samples: int
    patient_ids: List[str]

    # 1. Patient-Specific Node Feature Tensors
    # Dict mapping node_type -> array of shape (N, n_nodes, d_feat)
    node_features: Dict[str, np.ndarray] = field(default_factory=dict)

    # 2. 4-Factor Patient-Specific Edge Weight Tensors
    # Dict mapping relation_type -> array of shape (N, n_src, n_tgt)
    edge_weights: Dict[str, np.ndarray] = field(default_factory=dict)

    # 3. Static Biological Prior Topology (HBKG Schemas)
    # Dict mapping relation_type -> binary or weighted prior matrix
    prior_topology: Dict[str, np.ndarray] = field(default_factory=dict)

    # 4. Cross-Scale Biological Masks (for CSBA)
    # Dict mapping cross_scale_relation -> binary mask matrix
    cross_scale_masks: Dict[str, np.ndarray] = field(default_factory=dict)

    # 5. Graph Metadata & Node Catalog
    node_names: Dict[str, List[str]] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def get_summary_embedding(self) -> np.ndarray:
        """
        Lightweight fallback pooler for transition/backward-compatibility 
        modes when KHGT is disabled in config.
        Summarises patient graph into (N, 16) representation.
        """
        v_hallmark = self.node_features["Hallmark"].squeeze(-1) if self.node_features["Hallmark"].ndim == 3 else self.node_features["Hallmark"] # (N, 6)
        v_pathway = self.node_features["Pathway"].squeeze(-1) if self.node_features["Pathway"].ndim == 3 else self.node_features["Pathway"]   # (N, 35)
        
        # Concatenate 6 Hallmark states + top 10 Pathway activations -> (N, 16)
        return np.hstack([v_hallmark, v_pathway[:, :10]]).astype(np.float32)

    def to_torch_tensors(self, device: Optional[str] = None) -> Dict[str, Any]:
        """
        Converts all NumPy arrays in PatientGraphObject into PyTorch float32 Tensors.
        """
        if not HAS_TORCH:
            raise ImportError("PyTorch is required for to_torch_tensors().")

        dev = torch.device(device) if device else torch.device("cpu")

        torch_nodes = {k: torch.tensor(v, dtype=torch.float32, device=dev) for k, v in self.node_features.items()}
        torch_edges = {k: torch.tensor(v, dtype=torch.float32, device=dev) for k, v in self.edge_weights.items()}
        torch_priors = {k: torch.tensor(v, dtype=torch.float32, device=dev) for k, v in self.prior_topology.items()}
        torch_masks = {k: torch.tensor(v, dtype=torch.float32, device=dev) for k, v in self.cross_scale_masks.items()}

        return {
            "n_samples": self.n_samples,
            "patient_ids": self.patient_ids,
            "node_features": torch_nodes,
            "edge_weights": torch_edges,
            "prior_topology": torch_priors,
            "cross_scale_masks": torch_masks,
            "node_names": self.node_names,
            "metadata": self.metadata
        }


class DynamicPatientGraphEngine:
    """
    Module 2C — Dynamic Patient Graph Engine (DPG)
    Generates a sample-specific biological graph representation (PatientGraphObject)
    by adapting static HBKG priors using patient gene expression profiles.
    """

    def __init__(
        self,
        hbkg_engine: Any,
        kappa: float = 1.0,
        alpha: float = 1.0,
        gamma_organ: float = 1.0
    ):
        self.hbkg = hbkg_engine
        self.kappa = kappa
        self.alpha = alpha
        self.gamma_organ = gamma_organ

        if not getattr(self.hbkg, "is_fitted", False):
            self.hbkg.build_matrices()

    @staticmethod
    def _sigmoid(x: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-np.clip(x, -15.0, 15.0)))

    @staticmethod
    def _softplus(x: np.ndarray) -> np.ndarray:
        return np.log1p(np.exp(np.clip(x, -15.0, 15.0)))

    def transform(self, X: np.ndarray, patient_ids: Optional[List[str]] = None) -> PatientGraphObject:
        """
        Transforms gene expression matrix X (N x n_genes) into a PatientGraphObject.
        """
        N, n_features = X.shape
        n_g = len(self.hbkg.genes)
        n_p = len(self.hbkg.pathways)
        n_h = len(self.hbkg.hallmarks)
        n_o = len(self.hbkg.organs)

        # Slice gene expression subset matching HBKG genes
        X_gene = X[:, :n_g] if n_features >= n_g else np.hstack([X, np.zeros((N, n_g - n_features), dtype=np.float32)])
        p_ids = patient_ids if patient_ids is not None else [f"P_{i:03d}" for i in range(N)]

        # 1. Dynamic Patient Node Activations
        # Gene activation: Softplus perturbation
        v_Gene = self._softplus(X_gene).astype(np.float32)  # (N, n_g)

        # Pathway activation: M_GP_norm^T aggregation
        v_Pathway = (v_Gene @ self.hbkg.M_GP_norm).astype(np.float32)  # (N, n_p)

        # Hallmark activation: M_PH_norm^T aggregation
        v_Hallmark = (v_Pathway @ self.hbkg.M_PH_norm).astype(np.float32)  # (N, n_h)

        # Organ activation: Dynamic patient-specific organ niche susceptibility
        v_Organ_base = np.ones((N, n_o), dtype=np.float32)  # (N, 6) baseline prior
        hallmark_to_organ_prop = v_Hallmark @ self.hbkg.W_HO_norm  # (N, 6)
        v_Organ = v_Organ_base * (1.0 + np.tanh(self.gamma_organ * hallmark_to_organ_prop)).astype(np.float32)

        # Reshape node features to (N, n_nodes, 1)
        node_features = {
            "Gene": v_Gene[:, :, None],
            "Pathway": v_Pathway[:, :, None],
            "Hallmark": v_Hallmark[:, :, None],
            "Organ": v_Organ[:, :, None]
        }

        # 2. 4-Factor Patient Edge Weight Computation
        edge_weights = {}

        # R_GG: PPI Edges (N, n_g, n_g)
        # Vectorized calculation for efficiency
        R_GG = np.zeros((N, n_g, n_g), dtype=np.float32)
        for i in range(N):
            z_i = X_gene[i]
            coact = self._sigmoid(self.kappa * np.outer(z_i, z_i))
            node_act = np.outer(v_Gene[i], v_Gene[i])
            R_GG[i] = self.hbkg.A_PPI * node_act * coact
        edge_weights["R_GG"] = R_GG

        # R_GP: Gene -> Pathway (N, n_g, n_p)
        R_GP = np.zeros((N, n_g, n_p), dtype=np.float32)
        for i in range(N):
            expr_gate = self._sigmoid(self.alpha * X_gene[i])[:, None]
            R_GP[i] = self.hbkg.M_GP * np.outer(v_Gene[i], v_Pathway[i]) * expr_gate
        edge_weights["R_GP"] = R_GP

        # R_PH: Pathway -> Hallmark (N, n_p, n_h)
        R_PH = np.zeros((N, n_p, n_h), dtype=np.float32)
        for i in range(N):
            path_max = np.max(v_Pathway[i]) + 1e-8
            rel_act = (v_Pathway[i] / path_max)[:, None]
            R_PH[i] = self.hbkg.M_PH * np.outer(v_Pathway[i], v_Hallmark[i]) * rel_act
        edge_weights["R_PH"] = R_PH

        # R_HO: Hallmark -> Organ (N, n_h, n_o)
        R_HO = np.zeros((N, n_h, n_o), dtype=np.float32)
        for i in range(N):
            R_HO[i] = self.hbkg.W_HO * np.outer(v_Hallmark[i], v_Organ[i])
        edge_weights["R_HO"] = R_HO

        # Cross-Scale Edges (R_GH, R_PO, R_GO)
        # R_GH: Gene -> Hallmark (N, n_g, n_h)
        R_GH = np.zeros((N, n_g, n_h), dtype=np.float32)
        for i in range(N):
            expr_gate = self._sigmoid(self.alpha * X_gene[i])[:, None]
            R_GH[i] = self.hbkg.B_GH * np.outer(v_Gene[i], v_Hallmark[i]) * expr_gate
        edge_weights["R_GH"] = R_GH

        # R_PO: Pathway -> Organ (N, n_p, n_o)
        R_PO = np.zeros((N, n_p, n_o), dtype=np.float32)
        for i in range(N):
            R_PO[i] = self.hbkg.B_PO * np.outer(v_Pathway[i], v_Organ[i])
        edge_weights["R_PO"] = R_PO

        # R_GO: Gene -> Organ (N, n_g, n_o)
        R_GO = np.zeros((N, n_g, n_o), dtype=np.float32)
        for i in range(N):
            expr_gate = self._sigmoid(self.alpha * X_gene[i])[:, None]
            R_GO[i] = self.hbkg.B_GO * np.outer(v_Gene[i], v_Organ[i]) * expr_gate
        edge_weights["R_GO"] = R_GO

        # Prior topology & cross scale masks
        prior_topology = {
            "R_GG": self.hbkg.A_PPI,
            "R_GP": self.hbkg.M_GP,
            "R_PH": self.hbkg.M_PH,
            "R_HO": self.hbkg.W_HO
        }

        cross_scale_masks = {
            "R_GH": self.hbkg.B_GH,
            "R_PO": self.hbkg.B_PO,
            "R_GO": self.hbkg.B_GO
        }

        node_names = {
            "Gene": self.hbkg.genes,
            "Pathway": self.hbkg.pathways,
            "Hallmark": self.hbkg.hallmarks,
            "Organ": self.hbkg.organs
        }

        return PatientGraphObject(
            n_samples=N,
            patient_ids=p_ids,
            node_features=node_features,
            edge_weights=edge_weights,
            prior_topology=prior_topology,
            cross_scale_masks=cross_scale_masks,
            node_names=node_names,
            metadata={"kappa": self.kappa, "alpha": self.alpha, "gamma_organ": self.gamma_organ}
        )
