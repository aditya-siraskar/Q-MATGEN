"""
Uncertainty-Aware Active Learning orchestrator (Phase 4).

Loop:
  1. Predict on unlabeled pool with uncertainty estimation
  2. Acquire top-K most uncertain structures
  3. Run DFT (or mock oracle) on selected structures
  4. Add labeled results to training set
  5. Re-train model
  6. Repeat until budget exhausted
"""

import torch
import numpy as np
import wandb
from pathlib import Path
from torch_geometric.loader import DataLoader
from typing import Callable, List, Optional

from .uncertainty import MCDropoutUncertainty, AcquisitionFunction


class ActiveLearningLoop:
    """
    Human-in-the-loop (HITL) active learning orchestrator.

    The oracle_fn simulates or calls actual DFT to label queried structures.
    In production, this triggers a Quantum ESPRESSO job and returns the result.
    """

    def __init__(
        self,
        model,
        head,
        train_fn: Callable,         # re-trains model, returns val_mae
        oracle_fn: Callable,         # maps structure index → DFT label dict
        unlabeled_pool: list,        # list of PyG Data objects (no labels)
        n_iterations: int = 10,
        query_batch_size: int = 10,
        n_mc_passes: int = 30,
        device: str = "cpu",
        log_dir: str = "outputs/reports",
    ):
        self.model         = model
        self.head          = head
        self.train_fn      = train_fn
        self.oracle_fn     = oracle_fn
        self.pool          = list(unlabeled_pool)
        self.n_iterations  = n_iterations
        self.query_batch   = query_batch_size
        self.device        = torch.device(device)
        self.log_dir       = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)

        self.ue = MCDropoutUncertainty(n_passes=n_mc_passes)
        self.acq = AcquisitionFunction(strategy="max_uncertainty",
                                       batch_size=query_batch_size)

        self.queried_indices: List[int] = []
        self.labeled_data: List = []
        self.history = []

    def _get_uncertainties(self) -> np.ndarray:
        """Run MC dropout on the entire pool; return T2 proxy uncertainty."""
        uncertainties = []
        loader = DataLoader(self.pool, batch_size=64, shuffle=False)

        for batch in loader:
            preds = self.ue.predict(self.model, self.head, batch, self.device)
            uncertainties.append(preds["t2_proxy"][1])   # std of t2_proxy

        return np.concatenate(uncertainties)

    def run(self) -> List[dict]:
        """
        Execute the full active learning loop.

        Returns: history list with iteration stats.
        """
        print(f"[AL] Starting active learning: {self.n_iterations} iterations, "
              f"{self.query_batch} queries/iter")

        for iteration in range(self.n_iterations):
            print(f"\n[AL] === Iteration {iteration + 1}/{self.n_iterations} ===")

            # Step 1: Estimate uncertainty across pool
            uncertainties = self._get_uncertainties()
            print(f"[AL] Mean uncertainty: {uncertainties.mean():.4f} | "
                  f"Max: {uncertainties.max():.4f}")

            # Step 2: Select most uncertain structures
            selected = self.acq.select(uncertainties, self.queried_indices)
            self.queried_indices.extend(selected)
            print(f"[AL] Querying DFT for {len(selected)} structures: {selected}")

            # Step 3: Oracle labeling (DFT or mock)
            for idx in selected:
                labels = self.oracle_fn(idx, self.pool[idx])
                data = self.pool[idx]
                # Shape (1, 4) to match CrystalGraphBuilder, so PyG collates
                # to (B, 4) rather than (B*4,).
                data.y = torch.tensor(
                    [[labels.get(k, 0.0) for k in
                      ["band_gap", "e_hull", "formation_energy", "t2_proxy"]]],
                    dtype=torch.float32,
                )
                data.labeled = torch.tensor(True)
                self.labeled_data.append(data)

            # Step 4: Re-train model with new labels
            print(f"[AL] Re-training with {len(self.labeled_data)} labeled samples...")
            val_mae = self.train_fn(self.labeled_data)

            # Step 5: Log
            stats = {
                "al_iteration":    iteration + 1,
                "n_labeled":       len(self.labeled_data),
                "val_mae":         val_mae,
                "mean_uncertainty": float(uncertainties.mean()),
            }
            self.history.append(stats)
            wandb.log(stats)
            print(f"[AL] Val MAE after retraining: {val_mae:.4f}")

        return self.history
