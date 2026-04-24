"""
Multi-task property prediction head.
Maps the 128-dim invariant graph embedding to multiple material properties.
"""

import torch
import torch.nn as nn
from typing import Dict, List


class PropertyHead(nn.Module):
    """
    Shared trunk → task-specific output branches.

    Each property gets its own 2-layer MLP branch to prevent negative transfer
    between tasks with different scales (e.g., bandgap in eV vs E_hull in eV/atom).
    """

    def __init__(
        self,
        input_dim: int = 128,
        hidden_dim: int = 256,
        output_keys: List[str] = None,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.output_keys = output_keys or [
            "band_gap", "e_hull", "formation_energy", "t2_proxy"
        ]

        # Shared trunk
        self.trunk = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
        )

        # Per-task heads
        self.heads = nn.ModuleDict({
            key: nn.Linear(hidden_dim, 1)
            for key in self.output_keys
        })

        # Output activations: bandgap ≥ 0, e_hull ≥ 0, t2 ∈ (0,1)
        self.activations = {
            "band_gap": nn.Softplus(),
            "e_hull": nn.Softplus(),
            "formation_energy": nn.Identity(),
            "t2_proxy": nn.Sigmoid(),
        }

    def forward(self, embedding: torch.Tensor) -> Dict[str, torch.Tensor]:
        h = self.trunk(embedding)
        out = {}
        for key in self.output_keys:
            raw = self.heads[key](h).squeeze(-1)
            act = self.activations.get(key, nn.Identity())
            out[key] = act(raw)
        return out
