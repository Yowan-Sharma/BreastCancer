import numpy as np

try:
    import torch
    import torch.nn as nn
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

if HAS_TORCH:
    class MultiHeadStateAttention(nn.Module):
        def __init__(self, embed_dim: int = 6, num_heads: int = 2):
            super(MultiHeadStateAttention, self).__init__()
            self.attn = nn.MultiheadAttention(embed_dim=embed_dim, num_heads=num_heads, batch_first=True)
            self.norm = nn.LayerNorm(embed_dim)
            self.mlp = nn.Sequential(
                nn.Linear(embed_dim, embed_dim * 2),
                nn.ReLU(),
                nn.Linear(embed_dim * 2, embed_dim)
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            attn_out, _ = self.attn(x, x, x)
            x = self.norm(x + attn_out)
            mlp_out = self.mlp(x)
            output = self.norm(x + mlp_out)
            return output.squeeze(1)


class DynamicBiologicalInteractionEngine:
    """
    Module 4 — Dynamic Biological Interaction Engine (DBIE)
    Models non-linear interactions among biological states using PyTorch Multi-Head Self-Attention
    (or NumPy Softmax Self-Attention fallback).
    """

    def __init__(self, embed_dim: int = 6, num_heads: int = 2):
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        if HAS_TORCH:
            self.torch_model = MultiHeadStateAttention(embed_dim=embed_dim, num_heads=num_heads)
            self.torch_model.eval()
        else:
            self.torch_model = None

    def transform(self, latent_states: np.ndarray) -> np.ndarray:
        if HAS_TORCH and self.torch_model is not None:
            tensor_in = torch.tensor(latent_states, dtype=torch.float32).unsqueeze(1)
            with torch.no_grad():
                tensor_out = self.torch_model(tensor_in)
                return tensor_out.numpy()
        else:
            # Self-Attention via Softmax Matrix Multiplication in NumPy
            # Q, K, V projections
            scores = np.dot(latent_states, latent_states.T) / np.sqrt(self.embed_dim)
            attn_weights = np.exp(scores - np.max(scores, axis=1, keepdims=True))
            attn_weights /= np.sum(attn_weights, axis=1, keepdims=True)
            output = np.dot(attn_weights, latent_states)
            return (latent_states + output) / 2.0
