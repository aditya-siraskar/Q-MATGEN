"""
Uncertainty quantification for the EquivariantGNN.

Two strategies:
  1. MC Dropout  — run N forward passes with dropout enabled → stddev = uncertainty
  2. Deep Ensemble — average N independently trained models → disagreement = uncertainty

The active learning loop selects structures where uncertainty is highest
and requests DFT calculations for those candidates.
"""

import torch
import torch.nn as nn
from torch_geometric.data import Data
from typing import Dict, List, Tuple
import numpy as np


class MCDropoutUncertainty:
    """
    Monte Carlo Dropout uncertainty estimator.

    Strategy: keep dropout ON during inference, run T forward passes,
    compute mean and std across passes.

    Requires the model to have nn.Dropout layers.
    """

    def __init__(self, n_passes: int = 30):
        self.n_passes = n_passes

    def _enable_dropout(self, model: nn.Module) -> None:
        for m in model.modules():
            if isinstance(m, nn.Dropout):
                m.train()

    @torch.no_grad()
    def predict(
        self,
        model: nn.Module,
        head: nn.Module,
        data: Data,
        device: torch.device,
    ) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
        """
        Returns {property_key: (mean, std)} for each output property.
        """
        data = data.to(device)
        model.eval()
        head.eval()
        self._enable_dropout(head)   # activate dropout for MC sampling

        all_preds = {k: [] for k in head.output_keys}

        for _ in range(self.n_passes):
            emb  = model(data)
            preds = head(emb)
            for k, v in preds.items():
                all_preds[k].append(v.cpu().numpy())

        results = {}
        for k, vals in all_preds.items():
            stacked = np.stack(vals, axis=0)   # (T, N)
            results[k] = (stacked.mean(axis=0), stacked.std(axis=0))

        return results


class AcquisitionFunction:
    """
    Selects the most informative samples for DFT annotation.

    Strategies:
      - "max_uncertainty": highest predictive std on t2_proxy
      - "bald":            Bayesian Active Learning by Disagreement
    """

    def __init__(self, strategy: str = "max_uncertainty", batch_size: int = 10):
        self.strategy  = strategy
        self.batch_size = batch_size

    def select(
        self,
        uncertainties: np.ndarray,  # (N,) per-sample uncertainty scores
        already_queried: List[int] = None,
    ) -> List[int]:
        """
        Returns indices of the top-K most uncertain structures.
        Excludes already-queried indices.
        """
        already_queried = already_queried or []
        mask = np.ones(len(uncertainties), dtype=bool)
        for i in already_queried:
            mask[i] = False

        scores = uncertainties.copy()
        scores[~mask] = -np.inf

        top_k = np.argsort(scores)[::-1][:self.batch_size]
        return top_k.tolist()
