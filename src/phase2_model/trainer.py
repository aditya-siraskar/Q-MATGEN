"""
Training utilities for Phase 2 (EquivariantGNN + PropertyHead).
"""

import torch
import torch.nn as nn
from torch_geometric.loader import DataLoader
from typing import Dict, Tuple
import wandb


def train_one_epoch(
    model: nn.Module,
    head: nn.Module,
    loss_fn: nn.Module,
    optimizer: torch.optim.Optimizer,
    loader: DataLoader,
    device: torch.device,
    grad_clip: float = 10.0,
) -> float:
    model.train(); head.train()
    total_loss = 0.0

    for batch in loader:
        batch = batch.to(device)
        optimizer.zero_grad()

        embedding = model(batch)
        preds = head(embedding)

        targets = {
            "band_gap":         batch.y[:, 0],
            "e_hull":           batch.y[:, 1],
            "formation_energy": batch.y[:, 2],
            "t2_proxy":         batch.y[:, 3],
        }

        label_mask = batch.labeled if hasattr(batch, "labeled") else None
        losses = loss_fn(preds, targets, label_mask)
        losses["loss_total"].backward()

        nn.utils.clip_grad_norm_(
            list(model.parameters()) + list(head.parameters()),
            max_norm=grad_clip,
        )
        optimizer.step()
        total_loss += losses["loss_total"].item()

        wandb.log({
            "train/loss_total":     losses["loss_total"].item(),
            "train/loss_mse":       losses["loss_mse"].item(),
            "train/loss_physics":   losses["loss_physics"].item(),
            "train/loss_stability": losses["loss_stability"].item(),
        })

    return total_loss / max(len(loader), 1)


@torch.no_grad()
def evaluate(
    model: nn.Module,
    head: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> Dict[str, float]:
    model.eval(); head.eval()
    all_preds, all_targets = [], []

    for batch in loader:
        batch = batch.to(device)
        emb = model(batch)
        preds = head(emb)
        all_preds.append(torch.stack([preds["band_gap"], preds["t2_proxy"]], dim=-1))
        all_targets.append(torch.stack([batch.y[:, 0], batch.y[:, 3]], dim=-1))

    preds_cat   = torch.cat(all_preds, dim=0)
    targets_cat = torch.cat(all_targets, dim=0)
    mae = (preds_cat - targets_cat).abs().mean(dim=0)

    return {
        "val/mae_bandgap": mae[0].item(),
        "val/mae_t2proxy": mae[1].item(),
        "val/mae_mean":    mae.mean().item(),
    }
