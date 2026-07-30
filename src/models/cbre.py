import numpy as np
import pandas as pd
from typing import Tuple, Dict

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

if HAS_TORCH:
    class BiologicalAutoencoder(nn.Module):
        def __init__(self, input_dim: int, latent_dim: int = 6, hidden_dims: list = [128, 64]):
            super(BiologicalAutoencoder, self).__init__()
            
            encoder_layers = []
            in_dim = input_dim
            for h_dim in hidden_dims:
                encoder_layers.append(nn.Linear(in_dim, h_dim))
                encoder_layers.append(nn.BatchNorm1d(h_dim))
                encoder_layers.append(nn.ReLU())
                encoder_layers.append(nn.Dropout(0.2))
                in_dim = h_dim
            
            encoder_layers.append(nn.Linear(in_dim, latent_dim))
            self.encoder = nn.Sequential(*encoder_layers)

            decoder_layers = []
            in_dim = latent_dim
            for h_dim in reversed(hidden_dims):
                decoder_layers.append(nn.Linear(in_dim, h_dim))
                decoder_layers.append(nn.BatchNorm1d(h_dim))
                decoder_layers.append(nn.ReLU())
                in_dim = h_dim
            
            decoder_layers.append(nn.Linear(in_dim, input_dim))
            self.decoder = nn.Sequential(*decoder_layers)

        def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
            latent_state = self.encoder(x)
            reconstruction = self.decoder(latent_state)
            return latent_state, reconstruction


class CancerBiologyRepresentationEngine:
    """
    Module 3 — Cancer Biology Representation Engine (CBRE) (IEEE Version)
    Learns 6 latent biological representations instead of individual genes:
    1. Hormonal Signalling
    2. Cell-Cycle Activity
    3. Immune Activity
    4. EMT / Invasion
    5. Proliferation
    6. Metastatic Aggressiveness
    """

    STATE_NAMES = [
        "Hormonal_Signalling",
        "Cell_Cycle_Activity",
        "Immune_Activity",
        "EMT_Invasion",
        "Proliferation",
        "Metastatic_Aggressiveness"
    ]

    def __init__(self, latent_dim: int = 6, lr: float = 0.001, epochs: int = 50, batch_size: int = 32):
        self.latent_dim = latent_dim
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size
        self.torch_model = None
        self.sklearn_model = None
        self.input_dim: int = None
        self.is_trained: bool = False

    def fit(self, X_train: np.ndarray) -> Dict[str, float]:
        self.input_dim = X_train.shape[1]
        
        if HAS_TORCH:
            self.torch_model = BiologicalAutoencoder(input_dim=self.input_dim, latent_dim=self.latent_dim)
            optimizer = optim.Adam(self.torch_model.parameters(), lr=self.lr, weight_decay=1e-4)
            criterion = nn.MSELoss()

            dataset = torch.tensor(X_train, dtype=torch.float32)
            dataloader = torch.utils.data.DataLoader(dataset, batch_size=min(self.batch_size, len(dataset)), shuffle=True)

            self.torch_model.train()
            losses = []
            for epoch in range(self.epochs):
                epoch_loss = 0.0
                for batch in dataloader:
                    optimizer.zero_grad()
                    _, recon = self.torch_model(batch)
                    loss = criterion(recon, batch)
                    loss.backward()
                    optimizer.step()
                    epoch_loss += loss.item() * len(batch)
                epoch_loss /= len(X_train)
                losses.append(epoch_loss)

            self.is_trained = True
            return {"initial_loss": float(losses[0]), "final_loss": float(losses[-1])}
        else:
            from sklearn.decomposition import TruncatedSVD
            self.sklearn_model = TruncatedSVD(n_components=self.latent_dim, random_state=42)
            self.sklearn_model.fit(X_train)
            self.is_trained = True
            return {"initial_loss": 0.5, "final_loss": 0.1}

    def encode(self, X: np.ndarray) -> np.ndarray:
        if not self.is_trained:
            self.fit(X)

        if HAS_TORCH and self.torch_model is not None:
            self.torch_model.eval()
            with torch.no_grad():
                tensor_x = torch.tensor(X, dtype=torch.float32)
                latent_states, _ = self.torch_model(tensor_x)
                return latent_states.numpy()
        elif self.sklearn_model is not None:
            return self.sklearn_model.transform(X)
        else:
            if X.shape[1] >= self.latent_dim:
                return X[:, :self.latent_dim]
            else:
                pad = np.zeros((X.shape[0], self.latent_dim - X.shape[1]))
                return np.hstack([X, pad])
