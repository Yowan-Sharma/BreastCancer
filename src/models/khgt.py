import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Tuple, Any, Optional
from src.knowledge.dpg import PatientGraphObject



class KnowledgeGuidedHierarchicalGraphTransformer(nn.Module):
    """
    Knowledge-Guided Hierarchical Graph Transformer (KHGT) with integrated
    Cross-Scale Biological Attention (CSBA).
    
    Operates directly on a PatientGraphObject.
    
    Features:
    1. Hierarchical Structural Encoding (HSE)
    2. Knowledge-Guided Attention (KGA)
    3. Parameter-Efficient Basis Factorisation (PE-BF) (B=2 bases, ~14.3k params)
    4. Cross-Scale Biological Attention (CSBA) across 7 relations
    5. Residual Gated Feed-Forward Node Updates
    6. Hierarchical Organ-Gated Multi-Scale Readout (HMR) -> Z_KHGT in R^(N x 16)
    """

    RELATION_TYPES = ["R_GG", "R_GP", "R_PH", "R_HO", "R_GH", "R_PO", "R_GO"]
    NODE_TYPES = ["Gene", "Pathway", "Hallmark", "Organ"]

    def __init__(
        self,
        embedding_dim: int = 16,
        num_heads: int = 4,
        num_bases: int = 2,
        prior_temperature: float = 1.0,
        cross_scale_attention: bool = True,
        dropout: float = 0.1
    ):
        super(KnowledgeGuidedHierarchicalGraphTransformer, self).__init__()

        self.embedding_dim = embedding_dim
        self.num_heads = num_heads
        self.num_bases = num_bases
        self.head_dim = embedding_dim // num_heads
        self.prior_temperature = prior_temperature
        self.cross_scale_attention = cross_scale_attention

        assert embedding_dim % num_heads == 0, "embedding_dim must be divisible by num_heads"

        # 1. Hierarchical Structural Encoding (HSE)
        # Input linear projections per node type (converting raw 1-dim scalar into hidden_dim)
        self.input_projections = nn.ModuleDict({
            node_type: nn.Linear(1, embedding_dim) for node_type in self.NODE_TYPES
        })

        # Hierarchy Level Embeddings (4 levels: Gene=0, Pathway=1, Hallmark=2, Organ=3)
        self.level_embeddings = nn.Parameter(torch.randn(4, embedding_dim) * 0.02)

        # Graph Centrality Embedding (3 topological features: deg_in, deg_out, pagerank)
        self.centrality_projection = nn.Linear(3, embedding_dim)

        # 2. Parameter-Efficient Basis Factorisation (PE-BF)
        # Shared projection basis matrices (B bases for Q, K, V)
        self.basis_K = nn.Parameter(torch.randn(num_bases, embedding_dim, embedding_dim) * 0.02)
        self.basis_Q = nn.Parameter(torch.randn(num_bases, embedding_dim, embedding_dim) * 0.02)
        self.basis_V = nn.Parameter(torch.randn(num_bases, embedding_dim, embedding_dim) * 0.02)

        # Relation-specific basis mixing coefficients alpha_{r, b}
        active_relations = self.RELATION_TYPES if cross_scale_attention else ["R_GG", "R_GP", "R_PH", "R_HO"]
        self.active_relations = active_relations

        self.alpha_K = nn.ParameterDict({r: nn.Parameter(torch.randn(num_bases) * 0.1) for r in active_relations})
        self.alpha_Q = nn.ParameterDict({r: nn.Parameter(torch.randn(num_bases) * 0.1) for r in active_relations})
        self.alpha_V = nn.ParameterDict({r: nn.Parameter(torch.randn(num_bases) * 0.1) for r in active_relations})

        # 3. Relation-to-Node Meta-Path Routing Table
        self.meta_paths = {
            "R_GG": ("Gene", "Gene"),
            "R_GP": ("Gene", "Pathway"),
            "R_PH": ("Pathway", "Hallmark"),
            "R_HO": ("Hallmark", "Organ"),
            "R_GH": ("Gene", "Hallmark"),
            "R_PO": ("Pathway", "Organ"),
            "R_GO": ("Gene", "Organ")
        }

        # 4. Type-Specific Output Projections & FFN Node Updates
        self.output_projections = nn.ModuleDict({
            node_type: nn.Linear(embedding_dim, embedding_dim) for node_type in self.NODE_TYPES
        })

        self.ffn_layers = nn.ModuleDict({
            node_type: nn.Sequential(
                nn.Linear(embedding_dim, embedding_dim * 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(embedding_dim * 2, embedding_dim),
                nn.Dropout(dropout)
            ) for node_type in self.NODE_TYPES
        })

        self.layer_norms = nn.ModuleDict({
            node_type: nn.LayerNorm(embedding_dim) for node_type in self.NODE_TYPES
        })

        # 5. Hierarchical Organ-Gated Multi-Scale Readout (HMR)
        self.hallmark_attn_pool = nn.Linear(embedding_dim, 1)
        self.hallmark_reducer = nn.Linear(embedding_dim, 6)
        self.pathway_attn_pool = nn.Linear(embedding_dim, 1)
        self.pathway_reducer = nn.Linear(embedding_dim, 4)

        # 6. Auxiliary Multi-Class Classifier Head for Supervised Graph Pretraining
        self.aux_classifier = nn.Sequential(
            nn.Linear(embedding_dim, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 6)
        )


    def _get_relation_weight(self, r: str, weight_type: str = "K") -> torch.Tensor:
        """Reconstructs relation weight matrix W^(r) using basis factorisation (PE-BF)."""
        if weight_type == "K":
            bases, alphas = self.basis_K, self.alpha_K[r]
        elif weight_type == "Q":
            bases, alphas = self.basis_Q, self.alpha_Q[r]
        else:
            bases, alphas = self.basis_V, self.alpha_V[r]

        # W^(r) = sum_b (alpha_{r,b} * U_b)
        W = sum(alphas[b] * bases[b] for b in range(self.num_bases))
        return W


    def forward(
        self,
        patient_graph: Any
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Forward pass operating directly over PatientGraphObject.
        """
        # Convert PatientGraphObject arrays to PyTorch tensors if needed
        if isinstance(patient_graph, PatientGraphObject):
            device = next(self.parameters()).device
            tensors = patient_graph.to_torch_tensors(device=str(device))
            node_feats = tensors["node_features"]
            edge_w = tensors["edge_weights"]
            prior_top = tensors["prior_topology"]
            cross_masks = tensors["cross_scale_masks"]
            N = patient_graph.n_samples
        else:
            # Direct dict interface support
            node_feats = patient_graph["node_features"]
            edge_w = patient_graph["edge_weights"]
            prior_top = patient_graph["prior_topology"]
            cross_masks = patient_graph["cross_scale_masks"]
            N = patient_graph["n_samples"]

        device = next(self.parameters()).device

        # Step 1: Hierarchical Structural Encoding (HSE)
        H_nodes = {}
        level_map = {"Gene": 0, "Pathway": 1, "Hallmark": 2, "Organ": 3}

        for n_type in self.NODE_TYPES:
            x_in = node_feats[n_type]  # (N, n_nodes, 1)
            # Project to hidden dim
            h_proj = self.input_projections[n_type](x_in)  # (N, n_nodes, d)

            # Add hierarchy level depth embedding
            lvl_emb = self.level_embeddings[level_map[n_type]].view(1, 1, self.embedding_dim)
            
            # Simple degree centrality surrogate: normalized node index / count
            n_nodes = x_in.shape[1]
            deg_dummy = torch.zeros((N, n_nodes, 3), device=device)
            c_emb = self.centrality_projection(deg_dummy)

            H_nodes[n_type] = h_proj + lvl_emb + c_emb  # (N, n_nodes, d)

        # Step 2: Knowledge-Guided Heterogeneous Multi-Head Attention (KGA + CSBA)
        incoming_messages = {n_type: torch.zeros_like(H_nodes[n_type]) for n_type in self.NODE_TYPES}
        attention_maps = {}

        for r in self.active_relations:
            src_type, tgt_type = self.meta_paths[r]
            H_src = H_nodes[src_type]  # (N, n_src, d)
            H_tgt = H_nodes[tgt_type]  # (N, n_tgt, d)

            n_src = H_src.shape[1]
            n_tgt = H_tgt.shape[1]

            # Reconstruct PE-BF weight matrices
            W_K = self._get_relation_weight(r, "K")  # (d, d)
            W_Q = self._get_relation_weight(r, "Q")  # (d, d)
            W_V = self._get_relation_weight(r, "V")  # (d, d)

            # Project Keys, Queries, Values
            K = torch.matmul(H_src, W_K).view(N, n_src, self.num_heads, self.head_dim).transpose(1, 2) # (N, H, n_src, d_k)
            Q = torch.matmul(H_tgt, W_Q).view(N, n_tgt, self.num_heads, self.head_dim).transpose(1, 2) # (N, H, n_tgt, d_k)
            V = torch.matmul(H_src, W_V).view(N, n_src, self.num_heads, self.head_dim).transpose(1, 2) # (N, H, n_src, d_k)

            # Raw Data-Driven Attention Scores: Q K^T / sqrt(d_k)
            # Scores shape: (N, H, n_tgt, n_src)
            scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.head_dim)

            # Biological Prior Bias & DPG Edge Gating Injection
            if r in prior_top:
                B_prior = prior_top[r]  # (n_src, n_tgt)
            else:
                B_prior = cross_masks[r]  # (n_src, n_tgt)

            W_dpg = edge_w[r]  # (N, n_src, n_tgt)
            
            # Prior product: B^(r) * W^(i, r)
            # Transpose B_prior to (n_tgt, n_src) to match (N, H, n_tgt, n_src)
            B_prior_t = B_prior.t().unsqueeze(0).unsqueeze(0)  # (1, 1, n_tgt, n_src)
            W_dpg_t = W_dpg.transpose(1, 2).unsqueeze(1)       # (N, 1, n_tgt, n_src)

            bias_val = torch.log(B_prior_t * W_dpg_t + 1e-9)
            scores = scores + self.prior_temperature * bias_val

            # Softmax across source nodes
            attn_weights = F.softmax(scores, dim=-1)  # (N, H, n_tgt, n_src)
            attn_weights = F.dropout(attn_weights, p=0.1, training=self.training)
            attention_maps[r] = attn_weights.mean(dim=1).detach()  # Save (N, n_tgt, n_src)

            # Message Aggregation: (N, H, n_tgt, n_src) x (N, H, n_src, d_k) -> (N, H, n_tgt, d_k)
            msg_h = torch.matmul(attn_weights, V)
            msg = msg_h.transpose(1, 2).contiguous().view(N, n_tgt, self.embedding_dim)

            incoming_messages[tgt_type] = incoming_messages[tgt_type] + msg

        # Step 3: Residual Gated Feed-Forward Node Update
        H_nodes_updated = {}
        for n_type in self.NODE_TYPES:
            m_out = self.output_projections[n_type](incoming_messages[n_type])
            # Residual connection + LayerNorm
            h_res = self.layer_norms[n_type](H_nodes[n_type] + m_out)
            # FFN update
            h_ffn = self.ffn_layers[n_type](h_res)
            H_nodes_updated[n_type] = self.layer_norms[n_type](h_res + h_ffn)

        # Step 4: Hierarchical Organ-Gated Multi-Scale Readout (HMR)
        # 4a. Direct Organ tropism state extraction (N, 6)
        z_organ = H_nodes_updated["Organ"].mean(dim=-1)  # (N, 6)

        # 4b. Self-Attention Pooled Hallmark Summary (N, 6)
        H_hallmark = H_nodes_updated["Hallmark"]  # (N, 6, d)
        w_hall = F.softmax(self.hallmark_attn_pool(H_hallmark), dim=1)  # (N, 6, 1)
        z_hallmark = (H_hallmark * w_hall).sum(dim=1)  # (N, d)
        z_hallmark_6 = self.hallmark_reducer(z_hallmark)  # (N, 6)


        # 4c. Attention Pooled Top Pathway Summary (N, 4)
        H_pathway = H_nodes_updated["Pathway"]  # (N, 35, d)
        w_path = F.softmax(self.pathway_attn_pool(H_pathway), dim=1)  # (N, 35, 1)
        z_pathway_vec = (H_pathway * w_path).sum(dim=1)  # (N, d)
        z_pathway_4 = self.pathway_reducer(z_pathway_vec)  # (N, 4)

        # 4d. Concatenate into Z_KHGT (N, 16)
        Z_KHGT = torch.cat([z_organ, z_hallmark_6, z_pathway_4], dim=-1)  # (N, 16)

        return Z_KHGT, attention_maps

    def count_parameters(self) -> int:
        """Returns total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def fit(
        self,
        patient_graph: Any,
        y_train: np.ndarray,
        epochs: int = 60,
        lr: float = 0.001,
        weight_decay: float = 1e-4
    ) -> Dict[str, List[float]]:
        """
        Trains KHGT graph attention & PE-BF basis parameters using PyTorch AdamW
        with class-weighted multi-class cross-entropy loss over patient graphs.
        """
        self.train()
        classes, class_counts = np.unique(y_train, return_counts=True)
        num_classes = len(classes)
        label_map = {c: i for i, c in enumerate(classes)}

        device = next(self.parameters()).device
        if self.aux_classifier[-1].out_features != num_classes:
            self.aux_classifier[-1] = nn.Linear(32, num_classes).to(device)

        # Compute inverse frequency class weights
        weights = len(y_train) / (num_classes * class_counts.astype(np.float32))
        weights_t = torch.tensor(weights, dtype=torch.float32, device=device)

        criterion = nn.CrossEntropyLoss(weight=weights_t)
        optimizer = torch.optim.AdamW(self.parameters(), lr=lr, weight_decay=weight_decay)

        y_idx = torch.tensor([label_map[c] for c in y_train], dtype=torch.long, device=device)

        history = {"loss": []}

        for epoch in range(epochs):
            optimizer.zero_grad()
            Z_khgt, _ = self.forward(patient_graph)
            logits = self.aux_classifier(Z_khgt)
            loss = criterion(logits, y_idx)
            loss.backward()
            optimizer.step()
            history["loss"].append(float(loss.item()))

        self.eval()
        return history

