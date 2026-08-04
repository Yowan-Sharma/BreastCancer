import os
import json
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Any, Optional

try:
    import torch
    import torch.nn as nn
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


class HierarchicalBiologicalKnowledgeGraphEngine:
    """
    Module 2B — Hierarchical Biological Knowledge Graph Engine (HBKG)
    Constructs a 4-tier biological hierarchy:
    Gene (771) -> Pathway (~35) -> Cancer Hallmark (6) -> Organ Niche (6)

    Integrates knowledge from STRING (PPI network), KEGG, Reactome, GO, and MSigDB.
    Emits:
    1. Graph Embeddings H_HBKG (N x embedding_dim)
    2. Sparse Biological Masks M_GP (771 x 35) and M_PH (35 x 6) for CBRE
    3. Pathway Activity Matrix P_act (N x 35)
    """

    def __init__(
        self,
        graph_schema_path: str = "./data/knowledge_graph/hbkg_nodes_edges.json",
        embedding_dim: int = 16,
        ppi_threshold: float = 0.400,
        use_sparse_masking: bool = True
    ):
        self.graph_schema_path = os.path.abspath(graph_schema_path)
        self.embedding_dim = embedding_dim
        self.ppi_threshold = ppi_threshold
        self.use_sparse_masking = use_sparse_masking

        self.schema: Dict[str, Any] = {}
        self.genes: List[str] = []
        self.pathways: List[str] = []
        self.hallmarks: List[str] = []
        self.organs: List[str] = []

        self.M_GP: np.ndarray = None  # Shape: (n_genes, n_pathways)
        self.M_PH: np.ndarray = None  # Shape: (n_pathways, n_hallmarks)
        self.W_HO: np.ndarray = None  # Shape: (n_hallmarks, n_organs)
        self.A_PPI: np.ndarray = None # Shape: (n_genes, n_genes)

        self.M_GP_norm: np.ndarray = None
        self.M_PH_norm: np.ndarray = None
        self.W_HO_norm: np.ndarray = None
        self.A_PPI_norm: np.ndarray = None

        # Cross-Scale Biological Masks
        self.B_GH: np.ndarray = None  # Shape: (n_genes, n_hallmarks)
        self.B_PO: np.ndarray = None  # Shape: (n_pathways, n_organs)
        self.B_GO: np.ndarray = None  # Shape: (n_genes, n_organs)

        self.is_fitted: bool = False
        self._load_schema()

    def _load_schema(self):
        if os.path.exists(self.graph_schema_path):
            with open(self.graph_schema_path, "r") as f:
                self.schema = json.load(f)
        else:
            # Fallback default taxonomy schema if JSON file missing
            self._create_fallback_schema()

        node_types = self.schema.get("node_types", {})
        self.genes = node_types.get("Gene", [])
        self.pathways = node_types.get("Pathway", [])
        self.hallmarks = node_types.get("Hallmark", [
            "Hormonal_Signalling", "Cell_Cycle_Activity", "Immune_Activity",
            "EMT_Invasion", "Proliferation", "Metastatic_Aggressiveness"
        ])
        self.organs = node_types.get("Organ", ["Bone", "Liver", "Lung/Pleura", "Brain", "Lymph Node", "Other"])

    def _create_fallback_schema(self):
        self.schema = {
            "metadata": {"version": "fallback"},
            "node_types": {
                "Gene": [f"Gene_{i}" for i in range(771)],
                "Pathway": [f"Pathway_{i}" for i in range(35)],
                "Hallmark": ["Hormonal_Signalling", "Cell_Cycle_Activity", "Immune_Activity", "EMT_Invasion", "Proliferation", "Metastatic_Aggressiveness"],
                "Organ": ["Bone", "Liver", "Lung/Pleura", "Brain", "Lymph Node", "Other"]
            },
            "edges": {"gene_pathway_edges": [], "pathway_hallmark_edges": [], "ppi_edges": []}
        }

    def build_matrices(self, gene_columns: Optional[List[str]] = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Constructs M_GP (Gene -> Pathway), M_PH (Pathway -> Hallmark), W_HO (Hallmark -> Organ),
        and A_PPI (Gene <-> Gene). Matches gene_columns if provided; otherwise uses self.genes.
        """
        target_genes = gene_columns if gene_columns is not None else self.genes
        n_g = len(target_genes)
        n_p = len(self.pathways)
        n_h = len(self.hallmarks)
        n_o = len(self.organs)

        gene_to_idx = {g: i for i, g in enumerate(target_genes)}
        pathway_to_idx = {p: i for i, p in enumerate(self.pathways)}
        hallmark_to_idx = {h: i for i, h in enumerate(self.hallmarks)}
        organ_to_idx = {o: i for i, o in enumerate(self.organs)}

        self.M_GP = np.zeros((n_g, n_p), dtype=np.float32)
        self.M_PH = np.zeros((n_p, n_h), dtype=np.float32)
        self.W_HO = np.zeros((n_h, n_o), dtype=np.float32)
        self.A_PPI = np.eye(n_g, dtype=np.float32)  # Self-loops included

        edges = self.schema.get("edges", {})

        # Populate M_GP
        for e in edges.get("gene_pathway_edges", []):
            g_name = e.get("source")
            p_name = e.get("target")
            w = float(e.get("weight", 1.0))
            if g_name in gene_to_idx and p_name in pathway_to_idx:
                self.M_GP[gene_to_idx[g_name], pathway_to_idx[p_name]] = w

        # Populate M_PH
        for e in edges.get("pathway_hallmark_edges", []):
            p_name = e.get("source")
            h_name = e.get("target")
            w = float(e.get("weight", 1.0))
            if p_name in pathway_to_idx and h_name in hallmark_to_idx:
                self.M_PH[pathway_to_idx[p_name], hallmark_to_idx[h_name]] = w

        # Populate W_HO
        for e in edges.get("hallmark_organ_edges", []):
            h_name = e.get("source")
            o_name = e.get("target")
            w = float(e.get("weight", 0.5))
            if h_name in hallmark_to_idx and o_name in organ_to_idx:
                self.W_HO[hallmark_to_idx[h_name], organ_to_idx[o_name]] = w

        # Populate A_PPI
        for e in edges.get("ppi_edges", []):
            g1 = e.get("source")
            g2 = e.get("target")
            score = float(e.get("string_combined_score", 0.5))
            if score >= self.ppi_threshold and g1 in gene_to_idx and g2 in gene_to_idx:
                i1, i2 = gene_to_idx[g1], gene_to_idx[g2]
                self.A_PPI[i1, i2] = score
                self.A_PPI[i2, i1] = score

        # Compute Normalized Matrices for Message Passing
        # M_GP_norm: Degree-normalized column-wise (mean aggregation per pathway)
        p_deg = np.sum(self.M_GP, axis=0, keepdims=True)
        p_deg[p_deg == 0] = 1.0
        self.M_GP_norm = self.M_GP / p_deg

        # M_PH_norm: Degree-normalized column-wise
        h_deg = np.sum(self.M_PH, axis=0, keepdims=True)
        h_deg[h_deg == 0] = 1.0
        self.M_PH_norm = self.M_PH / h_deg

        # W_HO_norm: Degree-normalized column-wise
        o_deg = np.sum(self.W_HO, axis=0, keepdims=True)
        o_deg[o_deg == 0] = 1.0
        self.W_HO_norm = self.W_HO / o_deg

        # A_PPI_norm: Symmetric GCN normalization D^{-1/2} A D^{-1/2}
        deg_ppi = np.sum(self.A_PPI, axis=1)
        deg_inv_sqrt = np.power(deg_ppi, -0.5, where=deg_ppi > 0)
        deg_inv_sqrt[deg_ppi == 0] = 0.0
        D_mat = np.diag(deg_inv_sqrt)
        self.A_PPI_norm = D_mat @ self.A_PPI @ D_mat

        # Compute Cross-Scale Virtual Adjacency Masks
        self.B_GH = (self.M_GP @ self.M_PH > 0).astype(np.float32)
        self.B_PO = (self.M_PH @ self.W_HO > 0).astype(np.float32)
        self.B_GO = (self.M_GP @ self.M_PH @ self.W_HO > 0).astype(np.float32)

        return self.M_GP, self.M_PH, self.W_HO, self.A_PPI

    def fit(self, X_train: np.ndarray, y_train: np.ndarray = None, gene_columns: Optional[List[str]] = None) -> "HierarchicalBiologicalKnowledgeGraphEngine":
        """
        Fits graph matrices and normalizations on feature columns.
        """
        self.build_matrices(gene_columns=gene_columns)
        self.is_fitted = True
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        """
        Transforms input gene features X (N x n_genes) into HBKG Graph Embeddings H_HBKG (N x embedding_dim).
        """
        if not self.is_fitted or self.M_GP_norm is None:
            n_g = X.shape[1]
            dummy_genes = [f"G_{i}" for i in range(n_g)] if len(self.genes) != n_g else self.genes
            self.fit(X, gene_columns=dummy_genes)

        n_samples, n_features = X.shape
        n_g = self.M_GP.shape[0]

        # Extract gene expression subset matching n_g
        if n_features >= n_g:
            X_gene = X[:, :n_g]
        else:
            pad = np.zeros((n_samples, n_g - n_features), dtype=np.float32)
            X_gene = np.hstack([X, pad])

        # Step 1: PPI Graph Convolution smoothing
        X_ppi_smoothed = X_gene @ self.A_PPI_norm  # (N x n_g)

        # Step 2: Gene -> Pathway Aggregation
        P_activity = X_ppi_smoothed @ self.M_GP_norm  # (N x 35)

        # Step 3: Pathway -> Hallmark Aggregation
        H_hallmarks = P_activity @ self.M_PH_norm  # (N x 6)

        # Step 4: Construct Embedding Matrix H_HBKG (N x embedding_dim)
        # Combines 6 Hallmark states + top 10 Pathway activity scores -> total 16 dimensions
        if P_activity.shape[1] >= (self.embedding_dim - H_hallmarks.shape[1]):
            top_pathways = P_activity[:, :(self.embedding_dim - H_hallmarks.shape[1])]
            H_hbkg = np.hstack([H_hallmarks, top_pathways])
        else:
            pad_dim = self.embedding_dim - H_hallmarks.shape[1] - P_activity.shape[1]
            pad_mat = np.zeros((n_samples, max(0, pad_dim)), dtype=np.float32)
            H_hbkg = np.hstack([H_hallmarks, P_activity, pad_mat])[:, :self.embedding_dim]

        return H_hbkg.astype(np.float32)

    def fit_transform(self, X_train: np.ndarray, y_train: np.ndarray = None, gene_columns: Optional[List[str]] = None) -> np.ndarray:
        self.fit(X_train, y_train, gene_columns=gene_columns)
        return self.transform(X_train)

    def get_full_graph_tensors(self) -> Dict[str, Any]:
        """
        Returns all static biological prior topology matrices and cross-scale masks.
        Canonical input for Dynamic Patient Graph Engine.
        """
        if self.M_GP is None:
            self.build_matrices()

        return {
            "A_PPI": self.A_PPI,
            "M_GP": self.M_GP,
            "M_PH": self.M_PH,
            "W_HO": self.W_HO,
            "A_PPI_norm": self.A_PPI_norm,
            "M_GP_norm": self.M_GP_norm,
            "M_PH_norm": self.M_PH_norm,
            "W_HO_norm": self.W_HO_norm,
            "B_GH": self.B_GH,
            "B_PO": self.B_PO,
            "B_GO": self.B_GO,
            "node_names": {
                "Gene": self.genes,
                "Pathway": self.pathways,
                "Hallmark": self.hallmarks,
                "Organ": self.organs
            }
        }

    def save_graph(self, filepath: str):
        """Serializes fitted graph matrices to a NumPy .npz file."""
        if not self.is_fitted:
            self.build_matrices()
        np.savez_compressed(
            filepath,
            A_PPI=self.A_PPI,
            M_GP=self.M_GP,
            M_PH=self.M_PH,
            W_HO=self.W_HO,
            A_PPI_norm=self.A_PPI_norm,
            M_GP_norm=self.M_GP_norm,
            M_PH_norm=self.M_PH_norm,
            W_HO_norm=self.W_HO_norm,
            B_GH=self.B_GH,
            B_PO=self.B_PO,
            B_GO=self.B_GO,
            genes=np.array(self.genes),
            pathways=np.array(self.pathways),
            hallmarks=np.array(self.hallmarks),
            organs=np.array(self.organs)
        )

    def load_graph(self, filepath: str):
        """Loads cached graph matrices from a NumPy .npz file."""
        data = np.load(filepath, allow_pickle=True)
        self.A_PPI = data["A_PPI"]
        self.M_GP = data["M_GP"]
        self.M_PH = data["M_PH"]
        self.W_HO = data["W_HO"]
        self.A_PPI_norm = data["A_PPI_norm"]
        self.M_GP_norm = data["M_GP_norm"]
        self.M_PH_norm = data["M_PH_norm"]
        self.W_HO_norm = data["W_HO_norm"]
        self.B_GH = data["B_GH"]
        self.B_PO = data["B_PO"]
        self.B_GO = data["B_GO"]
        self.genes = list(data["genes"])
        self.pathways = list(data["pathways"])
        self.hallmarks = list(data["hallmarks"])
        self.organs = list(data["organs"])
        self.is_fitted = True

    def get_sparse_masks(self) -> Dict[str, Any]:
        """
        Returns M_GP, M_PH, W_HO, and cross-scale sparse mask matrices as PyTorch tensors or NumPy arrays.
        """
        if self.M_GP is None or self.M_PH is None:
            self.build_matrices()

        if HAS_TORCH:
            return {
                "M_GP": torch.tensor(self.M_GP, dtype=torch.float32),
                "M_PH": torch.tensor(self.M_PH, dtype=torch.float32),
                "W_HO": torch.tensor(self.W_HO, dtype=torch.float32),
                "A_PPI": torch.tensor(self.A_PPI_norm, dtype=torch.float32),
                "B_GH": torch.tensor(self.B_GH, dtype=torch.float32),
                "B_PO": torch.tensor(self.B_PO, dtype=torch.float32),
                "B_GO": torch.tensor(self.B_GO, dtype=torch.float32)
            }
        else:
            return {
                "M_GP": self.M_GP,
                "M_PH": self.M_PH,
                "W_HO": self.W_HO,
                "A_PPI": self.A_PPI_norm,
                "B_GH": self.B_GH,
                "B_PO": self.B_PO,
                "B_GO": self.B_GO
            }

    def get_graph_structure(self) -> Dict[str, Any]:
        return {
            "n_genes": len(self.genes),
            "n_pathways": len(self.pathways),
            "n_hallmarks": len(self.hallmarks),
            "n_organs": len(self.organs),
            "is_fitted": self.is_fitted,
            "embedding_dim": self.embedding_dim
        }

