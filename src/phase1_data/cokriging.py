"""
Multi-Fidelity Co-Kriging layer (Phase 1 Innovation).

Maps low-fidelity (OptB88vdW, experimental) and high-fidelity (HSE06, DFT)
bandgap measurements into a single, noise-reduced scalar using a
hierarchical Gaussian Process (Co-Kriging).

Reference: Kennedy & O'Hagan (2000) "Predicting the output from a complex
computer code when fast approximations are available."
"""

import torch
import numpy as np
from typing import List, Tuple, Optional
import gpytorch
from gpytorch.models import ExactGP
from gpytorch.likelihoods import GaussianLikelihood
from gpytorch.kernels import ScaleKernel, RBFKernel
from gpytorch.means import ConstantMean
from gpytorch.mlls import ExactMarginalLogLikelihood


class SingleFidelityGP(ExactGP):
    """Exact GP for one fidelity level."""

    def __init__(self, train_x, train_y, likelihood):
        super().__init__(train_x, train_y, likelihood)
        self.mean_module = ConstantMean()
        self.covar_module = ScaleKernel(RBFKernel(ard_num_dims=train_x.shape[-1]))

    def forward(self, x):
        mean = self.mean_module(x)
        covar = self.covar_module(x)
        return gpytorch.distributions.MultivariateNormal(mean, covar)


class CoKrigingNormalizer:
    """
    Bayesian noise-reduction layer that fuses multi-fidelity bandgap data.

    Usage:
        normalizer = CoKrigingNormalizer()
        normalizer.fit(lf_embeddings, lf_values, hf_embeddings, hf_values)
        corrected_bandgap, uncertainty = normalizer.predict(new_embeddings)

    The "embedding" is any fixed-dim representation of the material (e.g.,
    the graph-level mean of atomic features, or a concatenated fingerprint).
    """

    def __init__(
        self,
        n_training_iter: int = 200,
        device: str = "cpu",
    ):
        self.n_iter = n_training_iter
        self.device = torch.device(device)
        self.lf_gp: Optional[SingleFidelityGP] = None
        self.residual_gp: Optional[SingleFidelityGP] = None
        self.rho: float = 1.0          # scale factor between LF and HF

    def _train_gp(
        self,
        train_x: torch.Tensor,
        train_y: torch.Tensor,
    ) -> Tuple[SingleFidelityGP, GaussianLikelihood]:
        likelihood = GaussianLikelihood().to(self.device)
        model = SingleFidelityGP(train_x, train_y, likelihood).to(self.device)
        model.train(); likelihood.train()

        optimizer = torch.optim.Adam(model.parameters(), lr=0.1)
        mll = ExactMarginalLogLikelihood(likelihood, model)

        for _ in range(self.n_iter):
            optimizer.zero_grad()
            output = model(train_x)
            loss = -mll(output, train_y)
            loss.backward()
            optimizer.step()

        model.eval(); likelihood.eval()
        return model, likelihood

    def fit(
        self,
        lf_x: np.ndarray, lf_y: np.ndarray,
        hf_x: np.ndarray, hf_y: np.ndarray,
    ) -> None:
        """
        Fit the Co-Kriging model.

        Args:
            lf_x: (N_lf, D) material embeddings for low-fidelity data
            lf_y: (N_lf,)   low-fidelity bandgap values
            hf_x: (N_hf, D) material embeddings for high-fidelity data
            hf_y: (N_hf,)   high-fidelity bandgap values
        """
        lf_x_t = torch.tensor(lf_x, dtype=torch.float32).to(self.device)
        lf_y_t = torch.tensor(lf_y, dtype=torch.float32).to(self.device)
        hf_x_t = torch.tensor(hf_x, dtype=torch.float32).to(self.device)
        hf_y_t = torch.tensor(hf_y, dtype=torch.float32).to(self.device)

        # Step 1: fit GP on low-fidelity data
        print("[CoKriging] Fitting low-fidelity GP...")
        self.lf_gp, self.lf_likelihood = self._train_gp(lf_x_t, lf_y_t)

        # Step 2: estimate rho (correlation between LF and HF) via least squares
        with torch.no_grad():
            lf_pred_at_hf = self.lf_gp(hf_x_t).mean
        self.rho = (
            (hf_y_t * lf_pred_at_hf).sum() / (lf_pred_at_hf ** 2).sum()
        ).item()
        print(f"[CoKriging] Estimated ρ (LF→HF scale) = {self.rho:.4f}")

        # Step 3: fit residual GP on (HF - ρ·LF_prediction)
        residuals = hf_y_t - self.rho * lf_pred_at_hf
        print("[CoKriging] Fitting residual (high-fidelity correction) GP...")
        self.residual_gp, self.residual_likelihood = \
            self._train_gp(hf_x_t, residuals)

    def predict(
        self,
        x: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Predict noise-corrected bandgap + uncertainty for new materials.

        Returns:
            mean: (N,)  corrected bandgap estimate
            std : (N,)  predictive standard deviation (uncertainty)
        """
        if self.lf_gp is None or self.residual_gp is None:
            raise RuntimeError("Call .fit() before .predict()")

        x_t = torch.tensor(x, dtype=torch.float32).to(self.device)

        with torch.no_grad(), gpytorch.settings.fast_pred_var():
            lf_dist = self.lf_gp(x_t)
            lf_mean = lf_dist.mean

            res_dist = self.residual_gp(x_t)
            res_mean = res_dist.mean
            res_var  = res_dist.variance

            # Co-Kriging prediction: ρ·LF + residual
            final_mean = self.rho * lf_mean + res_mean
            final_std  = torch.sqrt(res_var)

        return final_mean.cpu().numpy(), final_std.cpu().numpy()
