"""
Schrödinger-guided diffusion loss (Phase 3 Cutting-Edge Twist).

During denoising, the gradient of a tight-binding Hamiltonian proxy
guides atoms toward electronically stable positions. This implements a
soft version of density functional theory as a differentiable loss.

The key insight: we don't solve the Schrödinger equation exactly —
we use a differentiable tight-binding approximation whose gradient
pushes atoms toward configurations with lower electronic energy.
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Optional


class TightBindingProxy(nn.Module):
    """
    Differentiable tight-binding Hamiltonian proxy.

    For atom pair (i,j) at distance d, the hopping integral is:
        t_ij = t_0 · exp(-d / λ)

    The on-site energy ε_i depends on atom type.
    We approximate the electronic energy as the sum of occupied eigenvalues
    of the resulting Hamiltonian, which is differentiable w.r.t. atomic positions.

    This is computationally tractable (O(N³) via torch.linalg.eigvalsh) and
    provides physically meaningful gradients for guiding diffusion.
    """

    def __init__(
        self,
        n_atom_types: int = 89,
        t0: float = 1.0,          # hopping amplitude (eV)
        lambda_decay: float = 2.0, # decay length (Å)
        cutoff: float = 5.0,       # neighbor cutoff (Å)
        max_atoms: int = 20,       # max atoms per cell for tractable eigensolve
    ):
        super().__init__()
        self.t0 = t0
        self.lambda_decay = lambda_decay
        self.cutoff = cutoff
        self.max_atoms = max_atoms

        # Learnable on-site energies per element
        self.onsite_energy = nn.Embedding(n_atom_types + 1, 1, padding_idx=0)
        nn.init.uniform_(self.onsite_energy.weight, -2.0, 2.0)

    def _build_hamiltonian(
        self,
        coords: torch.Tensor,     # (N, 3) fractional coordinates
        atom_types: torch.Tensor,  # (N,) integer type indices
        lattice: torch.Tensor,     # (6,) lattice parameters [a,b,c,α,β,γ]
    ) -> torch.Tensor:
        """Build the N×N tight-binding Hamiltonian matrix."""
        N = coords.shape[0]
        a, b, c = lattice[0], lattice[1], lattice[2]

        # Convert fractional → Cartesian (simplified: orthorhombic approximation)
        scale = torch.stack([a, b, c])
        cart = coords * scale.unsqueeze(0)   # (N, 3)

        # Pairwise distances
        diff = cart.unsqueeze(0) - cart.unsqueeze(1)   # (N, N, 3)
        dists = torch.norm(diff, dim=-1)                # (N, N)

        # Hopping matrix: t_ij = t0 * exp(-d/λ) for d < cutoff
        mask = (dists < self.cutoff) & (dists > 1e-3)
        hopping = torch.where(
            mask,
            self.t0 * torch.exp(-dists / self.lambda_decay),
            torch.zeros_like(dists),
        )

        # On-site energies on the diagonal
        onsite = self.onsite_energy(atom_types).squeeze(-1)   # (N,)
        H = hopping + torch.diag(onsite)

        return H

    def electronic_energy(
        self,
        coords: torch.Tensor,
        atom_types: torch.Tensor,
        lattice: torch.Tensor,
        n_electrons: Optional[int] = None,
    ) -> torch.Tensor:
        """
        Compute electronic energy as sum of occupied eigenvalues.

        We fill the lowest n_electrons/2 bands (spin degeneracy = 2).
        """
        N = min(coords.shape[0], self.max_atoms)
        if coords.shape[0] > N:
            coords = coords[:N]
            atom_types = atom_types[:N]

        H = self._build_hamiltonian(coords, atom_types, lattice)
        eigenvalues = torch.linalg.eigvalsh(H)   # sorted ascending, differentiable

        n_occ = (n_electrons or N) // 2
        n_occ = max(1, min(n_occ, N))

        return eigenvalues[:n_occ].sum()

    def forward(
        self,
        coords: torch.Tensor,     # (N, 3)
        atom_types: torch.Tensor,  # (N,)
        lattice: torch.Tensor,     # (B, 6) or (6,)
        batch: torch.Tensor,       # (N,)
    ) -> torch.Tensor:
        """
        Compute the Schrödinger guidance loss across all graphs in a batch.
        Returns a scalar to be used as guidance for the diffusion reverse process.
        """
        total_energy = torch.tensor(0.0, device=coords.device, requires_grad=True)
        B = batch.max().item() + 1

        for g in range(int(B)):
            mask = batch == g
            c_g = coords[mask]
            a_g = atom_types[mask]
            l_g = lattice[g] if lattice.dim() > 1 else lattice

            e_g = self.electronic_energy(c_g, a_g, l_g)
            total_energy = total_energy + e_g

        return total_energy / B


class SchroedingerGuidance:
    """
    Wraps TightBindingProxy as a guidance function for the diffusion sampler.

    Usage:
        guide = SchroedingerGuidance(weight=0.1)
        coords_gen, lattice_gen = diffusion.sample_ddim(
            ..., guidance_fn=guide, guidance_scale=3.0
        )
    """

    def __init__(self, weight: float = 0.1, device: str = "cpu"):
        self.weight = weight
        self.tb = TightBindingProxy().to(device)
        self.device = device

    def __call__(
        self,
        coords: torch.Tensor,
        atom_types: torch.Tensor,
        lattice: torch.Tensor,
        batch: torch.Tensor,
    ) -> torch.Tensor:
        return self.weight * self.tb(coords, atom_types, lattice, batch)
