"""
Bayesian Optimization over the VAE latent space.

Uses BoTorch with Expected Improvement (EI) to efficiently navigate the
64-dim latent space toward materials with maximum predicted T2 coherence.
"""

import torch
from botorch.models import SingleTaskGP
from botorch.fit import fit_gpytorch_mll
from botorch.acquisition import ExpectedImprovement, qNoisyExpectedImprovement
from botorch.optim import optimize_acqf
from gpytorch.mlls import ExactMarginalLogLikelihood
from typing import Callable, Tuple
import wandb


class LatentSpaceBayesOpt:
    """
    Navigates the VAE latent space using Bayesian Optimization.
    """

    def __init__(
        self,
        latent_dim: int = 64,
        bounds: Tuple[float, float] = (-3.0, 3.0),
        n_init: int = 20,
        n_iterations: int = 100,
        acquisition: str = "EI",
        device: str = "cpu",
    ):
        self.latent_dim   = latent_dim
        self.n_init       = n_init
        self.n_iterations = n_iterations
        self.acquisition  = acquisition
        self.device       = torch.device(device)

        self.bounds = torch.tensor(
            [[bounds[0]] * latent_dim, [bounds[1]] * latent_dim],
            dtype=torch.float64, device=self.device,
        )

    def run(
        self,
        objective_fn: Callable[[torch.Tensor], torch.Tensor],
    ) -> Tuple[torch.Tensor, float]:
        """
        Run the full BO loop.

        Args:
            objective_fn: Maps z (N, D) → coherence score (N, 1), higher = better.

        Returns:
            best_z    : best latent vector found
            best_score: best coherence score achieved
        """
        # Random initialization
        Z = torch.rand(self.n_init, self.latent_dim, dtype=torch.float64)
        Z = Z * (self.bounds[1] - self.bounds[0]) + self.bounds[0]
        Y = objective_fn(Z.float()).double().unsqueeze(-1)

        print(f"[BO] Init best = {Y.max().item():.4f}")

        for i in range(self.n_iterations):
            gp  = SingleTaskGP(Z, Y).to(self.device)
            mll = ExactMarginalLogLikelihood(gp.likelihood, gp)
            fit_gpytorch_mll(mll)

            if self.acquisition == "EI":
                acq = ExpectedImprovement(model=gp, best_f=Y.max())
            else:
                acq = qNoisyExpectedImprovement(model=gp, X_baseline=Z)

            z_cand, acq_val = optimize_acqf(
                acq_function=acq,
                bounds=self.bounds,
                q=1,
                num_restarts=10,
                raw_samples=256,
            )

            y_new = objective_fn(z_cand.float()).double().unsqueeze(-1)
            Z = torch.cat([Z, z_cand], dim=0)
            Y = torch.cat([Y, y_new], dim=0)

            current_best = Y.max().item()
            wandb.log({"bo/iteration": i, "bo/best_score": current_best,
                       "bo/acq_value": acq_val.item()})

            if (i + 1) % 10 == 0:
                print(f"[BO] {i+1:3d}/{self.n_iterations} | Best: {current_best:.4f}")

        best_idx = Y.argmax()
        return Z[best_idx], Y[best_idx].item()
