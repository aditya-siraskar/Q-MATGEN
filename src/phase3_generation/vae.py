"""
Crystal VAE: encodes crystal graph embeddings into a continuous latent space
and decodes latent vectors back into property predictions.

The latent space is navigated by Bayesian Optimization to find
regions of high predicted quantum coherence.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class CrystalEncoder(nn.Module):
    def __init__(self, input_dim: int = 128, latent_dim: int = 64):
        super().__init__()
        self.mu_layer     = nn.Linear(input_dim, latent_dim)
        self.logvar_layer = nn.Linear(input_dim, latent_dim)

    def forward(self, h: torch.Tensor):
        return self.mu_layer(h), self.logvar_layer(h)


class CrystalDecoder(nn.Module):
    def __init__(self, latent_dim: int = 64, output_dim: int = 4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, 128), nn.SiLU(),
            nn.Linear(128, 256),        nn.SiLU(),
            nn.Linear(256, output_dim),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


class CrystalVAE(nn.Module):
    def __init__(self, input_dim: int = 128, latent_dim: int = 64):
        super().__init__()
        self.latent_dim = latent_dim
        self.encoder = CrystalEncoder(input_dim, latent_dim)
        self.decoder = CrystalDecoder(latent_dim, output_dim=4)

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        if self.training:
            std = torch.exp(0.5 * logvar)
            return mu + torch.randn_like(std) * std
        return mu

    def forward(self, h: torch.Tensor):
        mu, logvar = self.encoder(h)
        z = self.reparameterize(mu, logvar)
        return self.decoder(z), mu, logvar, z

    def vae_loss(
        self,
        recon: torch.Tensor,
        target: torch.Tensor,
        mu: torch.Tensor,
        logvar: torch.Tensor,
        beta: float = 1.0,
    ) -> torch.Tensor:
        recon_loss = F.mse_loss(recon, target)
        kl_div = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
        return recon_loss + beta * kl_div
