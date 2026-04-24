"""
Physics-informed multi-task loss.

L_total = α·L_MSE + β·L_physics + γ·L_stability

  L_MSE       : Masked regression loss on labeled samples
  L_physics   : Penalizes physically impossible predictions
  L_stability : Penalizes thermodynamically unstable structures
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass
from typing import Dict, Optional


@dataclass
class LossWeights:
    alpha: float = 1.0
    beta:  float = 0.3
    gamma: float = 0.5


class PhysicsInformedLoss(nn.Module):

    def __init__(
        self,
        weights: LossWeights = None,
        ehull_threshold: float = 0.1,
    ):
        super().__init__()
        self.w = weights or LossWeights()
        self.ehull_threshold = ehull_threshold

    def l_mse(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        loss = F.mse_loss(pred, target, reduction="none")
        if mask is not None:
            loss = (loss * mask.float()).sum() / mask.float().sum().clamp(min=1)
        return loss.mean() if mask is None else loss

    def l_physics(
        self,
        pred_bandgap: torch.Tensor,
        pred_formation_energy: torch.Tensor,
    ) -> torch.Tensor:
        bg_penalty = F.relu(-pred_bandgap).mean()
        fe_penalty = F.relu(pred_formation_energy).mean()
        return bg_penalty + 0.5 * fe_penalty

    def l_stability(self, pred_ehull: torch.Tensor) -> torch.Tensor:
        return F.relu(pred_ehull - self.ehull_threshold).mean()

    def forward(
        self,
        predictions: Dict[str, torch.Tensor],
        targets: Dict[str, torch.Tensor],
        label_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        pred_stack = torch.stack([predictions["band_gap"], predictions["t2_proxy"]], -1)
        tgt_stack  = torch.stack([targets["band_gap"],     targets["t2_proxy"]],     -1)

        loss_mse = self.l_mse(pred_stack, tgt_stack, mask=label_mask)
        loss_physics = self.l_physics(predictions["band_gap"], predictions["formation_energy"])
        loss_stability = self.l_stability(predictions["e_hull"])

        total = (
            self.w.alpha * loss_mse
            + self.w.beta  * loss_physics
            + self.w.gamma * loss_stability
        )

        return {
            "loss_total":     total,
            "loss_mse":       loss_mse,
            "loss_physics":   loss_physics,
            "loss_stability": loss_stability,
        }
