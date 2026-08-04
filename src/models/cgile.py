import numpy as np
from typing import Tuple, Dict, List, Optional


try:
    import torch
    import torch.nn as nn
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

if HAS_TORCH:
    class CrossGeneAttentionNetwork(nn.Module):
        def __init__(self, embed_dim: int = 6, num_heads: int = 2, d_model: int = 16, num_classes: int = None):
            super(CrossGeneAttentionNetwork, self).__init__()
            self.embed_dim = embed_dim
            self.d_model = d_model
            # Project each of the 6 features to d_model embedding -> Sequence Length L=6
            self.feature_proj = nn.Linear(1, self.d_model)
            self.attn = nn.MultiheadAttention(embed_dim=self.d_model, num_heads=num_heads, batch_first=True)
            self.norm1 = nn.LayerNorm(self.d_model)
            self.mlp = nn.Sequential(
                nn.Linear(self.d_model, self.d_model * 2),
                nn.ReLU(),
                nn.Linear(self.d_model * 2, self.d_model)
            )
            self.norm2 = nn.LayerNorm(self.d_model)
            self.out_proj = nn.Linear(self.d_model, 1)

            if num_classes is not None and num_classes > 0:
                self.aux_classifier = nn.Linear(embed_dim, num_classes)
            else:
                self.aux_classifier = None

        def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
            # x shape: (batch_size, 6)
            x_seq = x.unsqueeze(2)  # (batch_size, 6, 1)
            x_tokens = self.feature_proj(x_seq)  # (batch_size, 6, d_model) -> L=6 tokens

            attn_out, _ = self.attn(x_tokens, x_tokens, x_tokens)
            x_tokens = self.norm1(x_tokens + attn_out)

            mlp_out = self.mlp(x_tokens)
            x_tokens = self.norm2(x_tokens + mlp_out)

            out = self.out_proj(x_tokens).squeeze(2)  # (batch_size, 6)
            interacted = (x + out) / 2.0

            logits = self.aux_classifier(interacted) if self.aux_classifier is not None else None
            return interacted, logits


class CrossGeneInteractionLearningEngine:
    """
    Module 4 — Cross-Gene Interaction Learning Engine (CGILE) (IEEE Version)
    Learns dynamic interactions among biological state representations using
    PyTorch Multi-Head Self-Attention (or Softmax Self-Attention fallback).
    """

    def __init__(self, embed_dim: int = 6, num_heads: int = 2, lr: float = 0.001, epochs: int = 50):
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.lr = lr
        self.epochs = epochs
        self.torch_model = None
        self.classes_ = None
        self.is_trained = False

    def fit(self, latent_states: np.ndarray, y_train: np.ndarray = None) -> "CrossGeneInteractionLearningEngine":
        if HAS_TORCH:
            num_classes = None
            if y_train is not None:
                self.classes_ = np.unique(y_train)
                num_classes = len(self.classes_)
                label_map = {cls_n: i for i, cls_n in enumerate(self.classes_)}
                y_idx = torch.tensor([label_map[c] for c in y_train], dtype=torch.long)
            else:
                y_idx = None

            self.torch_model = CrossGeneAttentionNetwork(
                embed_dim=self.embed_dim,
                num_heads=self.num_heads,
                num_classes=num_classes
            )

            if y_idx is not None:
                optimizer = torch.optim.Adam(self.torch_model.parameters(), lr=self.lr)
                criterion = nn.CrossEntropyLoss()
                x_tensor = torch.tensor(latent_states, dtype=torch.float32)

                self.torch_model.train()
                for epoch in range(self.epochs):
                    optimizer.zero_grad()
                    interacted, logits = self.torch_model(x_tensor)
                    loss = criterion(logits, y_idx)
                    loss.backward()
                    optimizer.step()

            self.torch_model.eval()
            self.is_trained = True
        return self

    def transform(self, latent_states: np.ndarray) -> np.ndarray:
        if HAS_TORCH:
            if self.torch_model is None:
                self.torch_model = CrossGeneAttentionNetwork(embed_dim=self.embed_dim, num_heads=self.num_heads)
                self.torch_model.eval()

            tensor_in = torch.tensor(latent_states, dtype=torch.float32)
            with torch.no_grad():
                tensor_out, _ = self.torch_model(tensor_in)
                return tensor_out.numpy()
        else:
            # Intra-sample feature-level self-attention (6 x 6 per sample feature interaction)
            # Guarantees zero inter-sample leakage (no N x N matrix is generated)
            output = np.zeros_like(latent_states)
            for i in range(len(latent_states)):
                v = latent_states[i]  # Shape: (embed_dim,)
                # Feature outer product score matrix (embed_dim x embed_dim)
                feat_matrix = np.outer(v, v) / np.sqrt(self.embed_dim)
                attn_weights = np.exp(feat_matrix - np.max(feat_matrix, axis=1, keepdims=True))
                attn_weights /= np.sum(attn_weights, axis=1, keepdims=True)
                v_interacted = np.dot(attn_weights, v)
                output[i] = (v + v_interacted) / 2.0
            return output
