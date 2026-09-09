"""
Crystal Structure Diffusion Model (DASM — Denoising Atomic Structure Model).

Architecture follows DiffCSP (Jiao et al. 2023) adapted for quantum-relevant
material generation. The denoising network operates jointly on:
  - Atom types   (discrete, via continuous embedding)
  - Fractional coordinates (continuous, periodic)
  - Lattice parameters (continuous)

The forward process adds Gaussian noise to coordinates and lattice.
The reverse process (denoising) is guided by a Schrödinger physics loss.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from dataclasses import dataclass
from typing import Optional, Tuple


# ── Noise schedule ────────────────────────────────────────────────────────────

def cosine_beta_schedule(T: int, s: float = 0.008) -> torch.Tensor:
    """
    Cosine noise schedule (Nichol & Dhariwal 2021).
    Maintains more signal at early timesteps than linear schedule.
    """
    steps = torch.arange(T + 1, dtype=torch.float64)
    alpha_bar = torch.cos(((steps / T + s) / (1 + s)) * (torch.pi / 2)) ** 2
    alpha_bar = alpha_bar / alpha_bar[0]
    betas = 1 - (alpha_bar[1:] / alpha_bar[:-1])
    return torch.clamp(betas, 0, 0.999).float()


@dataclass
class DiffusionSchedule:
    betas: torch.Tensor

    def __post_init__(self):
        T = len(self.betas)
        alphas = 1.0 - self.betas
        self.alpha_bar = torch.cumprod(alphas, dim=0)
        self.sqrt_alpha_bar = torch.sqrt(self.alpha_bar)
        self.sqrt_one_minus_alpha_bar = torch.sqrt(1.0 - self.alpha_bar)
        self.posterior_variance = (
            self.betas[1:] * (1 - self.alpha_bar[:-1]) / (1 - self.alpha_bar[1:])
        )

    def to(self, device):
        for attr in ["betas", "alpha_bar", "sqrt_alpha_bar",
                     "sqrt_one_minus_alpha_bar", "posterior_variance"]:
            setattr(self, attr, getattr(self, attr).to(device))
        return self


# ── Denoising network ─────────────────────────────────────────────────────────

class SinusoidalTimeEmbedding(nn.Module):
    """Transformer-style sinusoidal embedding for diffusion timestep t."""

    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(
            -torch.arange(half, device=t.device) * (np.log(10000) / (half - 1))
        )
        emb = t.float().unsqueeze(1) * freqs.unsqueeze(0)
        return torch.cat([emb.sin(), emb.cos()], dim=-1)


class CrystalDenoiser(nn.Module):
    """
    Denoising network for crystal structures.

    Input  : noisy fractional coordinates x_t (N, 3) + atom type embeddings (N, D)
             + time embedding t_emb (1, D) + lattice (6,)
    Output : predicted noise ε̂ for coordinates and lattice

    This is a simplified MLP denoiser; the full version uses the equivariant
    GNN as backbone (see the commented variant below).
    """

    def __init__(
        self,
        n_atom_types: int = 89,
        atom_emb_dim: int = 64,
        hidden_dim: int = 256,
        time_emb_dim: int = 128,
        n_layers: int = 6,
    ):
        super().__init__()
        self.atom_emb = nn.Embedding(n_atom_types + 1, atom_emb_dim, padding_idx=0)
        self.time_emb = SinusoidalTimeEmbedding(time_emb_dim)

        # Input: coord(3) + atom_emb(D) + time_emb(T) + lattice(6)
        in_dim = 3 + atom_emb_dim + time_emb_dim + 6

        layers = [nn.Linear(in_dim, hidden_dim), nn.SiLU()]
        for _ in range(n_layers - 1):
            layers += [nn.Linear(hidden_dim, hidden_dim), nn.SiLU()]
        self.net = nn.Sequential(*layers)

        # Output heads
        self.coord_head   = nn.Linear(hidden_dim, 3)    # predict coord noise
        self.lattice_head = nn.Linear(hidden_dim, 6)    # predict lattice noise

    def forward(
        self,
        coords_t: torch.Tensor,        # (N, 3) noisy fractional coordinates
        atom_types: torch.Tensor,      # (N,) integer atom type indices
        t: torch.Tensor,               # (B,) timestep per graph
        lattice_t: torch.Tensor,       # (B, 6) noisy lattice parameters
        batch: torch.Tensor,           # (N,) graph assignment
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Returns:
            eps_coord  : (N, 3) predicted noise on coordinates
            eps_lattice: (B, 6) predicted noise on lattice
        """
        atom_feat = self.atom_emb(atom_types)               # (N, D)
        t_feat = self.time_emb(t)[batch]                    # (N, T)
        lattice_feat = lattice_t[batch]                     # (N, 6)

        h = torch.cat([coords_t, atom_feat, t_feat, lattice_feat], dim=-1)
        h = self.net(h)

        eps_coord   = self.coord_head(h)
        # Aggregate lattice noise prediction at graph level
        eps_lattice = torch.zeros(
            lattice_t.shape[0], 6, device=h.device, dtype=h.dtype
        ).scatter_add_(0, batch.unsqueeze(-1).expand(-1, 6), self.lattice_head(h))

        return eps_coord, eps_lattice


# ── Main diffusion model ──────────────────────────────────────────────────────

class CrystalDiffusion(nn.Module):
    """
    DDPM (Ho et al. 2020) adapted for crystal structure generation.

    Training objective: predict the noise ε added at timestep t.
    Sampling: iterative DDIM (Song et al. 2021) for fast generation.
    """

    # Floor on alpha_bar during sampling; see the note in sample_ddim.
    ALPHA_BAR_FLOOR = 1e-4

    def __init__(
        self,
        n_atom_types: int = 89,
        num_timesteps: int = 1000,
        beta_schedule: str = "cosine",
        s: float = 0.008,
    ):
        super().__init__()
        self.T = num_timesteps

        if beta_schedule == "cosine":
            betas = cosine_beta_schedule(num_timesteps, s)
        else:
            betas = torch.linspace(1e-4, 0.02, num_timesteps)

        self.schedule = DiffusionSchedule(betas)
        self.denoiser = CrystalDenoiser(n_atom_types=n_atom_types)

    def q_sample(
        self,
        coords_0: torch.Tensor,
        lattice_0: torch.Tensor,
        t: torch.Tensor,
        batch: torch.Tensor,
        eps_coord: Optional[torch.Tensor] = None,
        eps_lattice: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Forward diffusion: q(x_t | x_0) = N(√ᾱ_t · x_0, (1-ᾱ_t)·I)
        Returns noisy coords, noisy lattice, and the noise that was added.
        """
        sqrt_ab   = self.schedule.sqrt_alpha_bar[t][batch].unsqueeze(-1)
        sqrt_1mab = self.schedule.sqrt_one_minus_alpha_bar[t][batch].unsqueeze(-1)

        if eps_coord is None:
            eps_coord = torch.randn_like(coords_0)
        coords_t = sqrt_ab * coords_0 + sqrt_1mab * eps_coord

        # Lattice
        sqrt_ab_l   = self.schedule.sqrt_alpha_bar[t].unsqueeze(-1)
        sqrt_1mab_l = self.schedule.sqrt_one_minus_alpha_bar[t].unsqueeze(-1)
        if eps_lattice is None:
            eps_lattice = torch.randn_like(lattice_0)
        lattice_t = sqrt_ab_l * lattice_0 + sqrt_1mab_l * eps_lattice

        # NOTE: coordinates are deliberately NOT wrapped into [0,1) here.
        # Wrapping makes the epsilon-prediction target ill-posed: eps and eps + k
        # (k integer) produce the same x_t, so the regression target stops being
        # a function of the network input. It also gives the forward process a
        # Uniform[0,1) terminal distribution while sampling starts from N(0, I).
        # Keeping the process Euclidean makes training and sampling consistent;
        # coordinates are wrapped once at the end of sampling instead.
        # The principled alternative is a wrapped-normal score model on the
        # 3-torus (DiffCSP, Jiao et al. 2023) -- a larger change, not a bug fix.
        return coords_t, lattice_t, eps_coord, eps_lattice

    def p_losses(
        self,
        coords_0: torch.Tensor,
        atom_types: torch.Tensor,
        lattice_0: torch.Tensor,
        batch: torch.Tensor,
        physics_loss_fn=None,
    ) -> dict:
        """
        Compute DDPM training loss.

        Args:
            coords_0   : (N, 3) ground truth fractional coordinates
            atom_types : (N,) integer atom type indices
            lattice_0  : (B, 6) ground truth lattice parameters
            batch      : (N,) graph assignment index
            physics_fn : optional callable returning Schrödinger guidance loss
        """
        B = lattice_0.shape[0]
        device = coords_0.device
        self.schedule.to(device)

        t = torch.randint(0, self.T, (B,), device=device)

        coords_t, lattice_t, eps_coord, eps_lattice = self.q_sample(
            coords_0, lattice_0, t, batch
        )

        eps_coord_pred, eps_lattice_pred = self.denoiser(
            coords_t, atom_types, t, lattice_t, batch
        )

        loss_coord   = F.mse_loss(eps_coord_pred, eps_coord)
        loss_lattice = F.mse_loss(eps_lattice_pred, eps_lattice)
        loss_total   = loss_coord + loss_lattice

        losses = {
            "loss_total":   loss_total,
            "loss_coord":   loss_coord,
            "loss_lattice": loss_lattice,
        }

        if physics_loss_fn is not None:
            loss_physics = physics_loss_fn(coords_t, atom_types, lattice_t, batch)
            losses["loss_physics"] = loss_physics
            losses["loss_total"]   = loss_total + loss_physics

        return losses

    @torch.no_grad()
    def sample_ddim(
        self,
        atom_types: torch.Tensor,
        lattice_init: torch.Tensor,
        batch: torch.Tensor,
        ddim_steps: int = 50,
        guidance_fn=None,
        guidance_scale: float = 3.0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        DDIM accelerated reverse sampling.

        Args:
            atom_types   : (N,) atom type indices (sampled or conditioned)
            lattice_init : (B, 6) initial (noisy) lattice
            batch        : (N,) graph assignment
            ddim_steps   : number of denoising steps (< T for speed)
            guidance_fn  : optional Schrödinger guidance function
            guidance_scale: classifier-free guidance weight

        Returns:
            coords_0   : (N, 3) generated fractional coordinates
            lattice_0  : (B, 6) generated lattice parameters
        """
        device = atom_types.device
        self.schedule.to(device)
        B = lattice_init.shape[0]

        # Start from pure noise
        coords = torch.randn(atom_types.shape[0], 3, device=device)
        lattice = lattice_init.clone()

        # DDIM timestep sequence (evenly spaced, descending to 0)
        timesteps = torch.linspace(self.T - 1, 0, ddim_steps).long()
        one = torch.tensor(1.0, device=device)

        for i, t_val in enumerate(timesteps):
            t = t_val.expand(B).to(device)

            eps_coord, eps_lattice = self.denoiser(coords, atom_types, t, lattice, batch)

            # Optional physics guidance via gradient.
            # torch.enable_grad() is required: this method runs under @torch.no_grad(),
            # so without it no autograd graph is recorded and torch.autograd.grad
            # raises "does not require grad".
            if guidance_fn is not None:
                with torch.enable_grad():
                    coords_req = coords.detach().requires_grad_(True)
                    g_loss = guidance_fn(coords_req, atom_types, lattice, batch)
                    g_grad = torch.autograd.grad(g_loss, coords_req)[0]
                # Classifier-guidance scaling is schedule-aware: the shift applied
                # to eps carries a sqrt(1 - alpha_bar_t) factor.
                ab_now = self.schedule.alpha_bar[t_val]
                eps_coord = eps_coord - guidance_scale * (1 - ab_now).sqrt() * g_grad.detach()

            # DDIM update. alpha_bar_prev must come from the NEXT timestep actually
            # visited, not from a fixed stride of T // ddim_steps -- linspace spacing
            # is (T-1)/(ddim_steps-1), which does not equal that stride in general.
            # alpha_bar_t approaches 0 at the start of the reverse process under a
            # cosine schedule, so dividing by its square root amplifies any error
            # without a floor. Clamping keeps the first steps finite.
            ab_t = self.schedule.alpha_bar[t_val].clamp(min=self.ALPHA_BAR_FLOOR)
            ab_prev = self.schedule.alpha_bar[timesteps[i + 1]] if i + 1 < len(timesteps) else one

            # Static thresholding (Ho et al. 2020): project the predicted x_0 back
            # onto the data range each step. Both modalities are normalised to
            # [0, 1] by CrystalGraphBuilder -- fractional coordinates by
            # definition, lattice parameters by the /20 A and /180 deg scaling.
            # Without this the trajectory diverges and downstream consumers see
            # absurd cells (order 1e5 A) or NaN.
            x0_pred = ((coords - (1 - ab_t).sqrt() * eps_coord) / ab_t.sqrt()).clamp(0.0, 1.0)
            coords = ab_prev.sqrt() * x0_pred + (1 - ab_prev).sqrt() * eps_coord

            l0_pred = ((lattice - (1 - ab_t).sqrt() * eps_lattice) / ab_t.sqrt()).clamp(0.0, 1.0)
            lattice = ab_prev.sqrt() * l0_pred + (1 - ab_prev).sqrt() * eps_lattice

        # Wrap into the unit cell once, at the end (see note in q_sample).
        return coords % 1.0, lattice
