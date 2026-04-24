"""
Graph Integrated Gradients for atom-importance visualization (Phase 5 XAI).

Integrated Gradients (Sundararajan et al. 2017) computes the attribution
of each atom's features to the final property prediction by integrating
gradients along a straight path from a baseline (zero features) to the input.

For crystal graphs: attribution per atom → heatmap over the crystal structure.
"""

import torch
import torch.nn as nn
import numpy as np
from torch_geometric.data import Data
from typing import Dict, List, Optional


class GraphIntegratedGradients:
    """
    Computes atom-level attributions for a crystal graph GNN.

    The attribution for atom i w.r.t. output y is:
        A_i = (x_i - x̂_i) ⊙ ∫₀¹ ∂y/∂x_i(x̂ + α(x-x̂)) dα

    Approximated via Riemann sum with n_steps interpolations.
    """

    def __init__(
        self,
        model: nn.Module,
        head: nn.Module,
        target_key: str = "t2_proxy",
        n_steps: int = 50,
        device: str = "cpu",
    ):
        self.model      = model
        self.head       = head
        self.target_key = target_key
        self.n_steps    = n_steps
        self.device     = torch.device(device)

    def _interpolate(
        self,
        data: Data,
        alpha: float,
    ) -> Data:
        """Linear interpolation between zero baseline and input."""
        interp = data.clone()
        interp.x = alpha * data.x
        return interp

    def attribute(self, data: Data) -> np.ndarray:
        """
        Compute per-atom attribution scores.

        Returns:
            attributions: (N,) array — higher value = atom contributes more
                          to the predicted property.
        """
        data = data.to(self.device)
        self.model.eval()
        self.head.eval()

        N = data.x.shape[0]
        accumulated_grads = torch.zeros_like(data.x)

        for k in range(self.n_steps + 1):
            alpha = k / self.n_steps
            interp = self._interpolate(data, alpha)
            interp.x = interp.x.detach().requires_grad_(True)

            emb   = self.model(interp)
            preds = self.head(emb)
            target = preds[self.target_key].sum()
            target.backward()

            if interp.x.grad is not None:
                accumulated_grads += interp.x.grad.detach()

        # Riemann approximation of the integral
        integrated = data.x * accumulated_grads / self.n_steps

        # Collapse feature dim: L1 norm across features per atom
        atom_attributions = integrated.abs().sum(dim=-1).cpu().numpy()

        # Normalize to [0, 1]
        a_min, a_max = atom_attributions.min(), atom_attributions.max()
        if a_max > a_min:
            atom_attributions = (atom_attributions - a_min) / (a_max - a_min)

        return atom_attributions

    def attribute_batch(self, data_list: List[Data]) -> List[np.ndarray]:
        return [self.attribute(d) for d in data_list]
