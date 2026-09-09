"""
Phase 4 — Uncertainty-Aware Active Learning Loop
Run: python scripts/05_active_learning.py
"""

import sys
import random
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
import yaml
import wandb
from torch_geometric.loader import DataLoader

from src.phase2_model.equivariant_gnn import EquivariantGNN
from src.phase2_model.property_head import PropertyHead
from src.phase2_model.physics_loss import PhysicsInformedLoss, LossWeights
from src.phase2_model.trainer import train_one_epoch, evaluate
from src.phase1_data.dataset import CrystalDataset
from src.phase4_active_learning.active_loop import ActiveLearningLoop
from src.phase5_xai.visualizer import plot_convergence


def mock_oracle(idx: int, data) -> dict:
    """
    Mock DFT oracle for testing — replace with QuantumESPRESSORunner in production.
    Returns noisy "DFT" labels by slightly perturbing existing labels.
    """
    noise = lambda: random.gauss(0, 0.05)
    # .reshape(-1): y is stored as (1, 4) so it collates to (B, 4); flatten
    # before scalar indexing.
    base = data.y.reshape(-1).numpy() if data.y is not None else [2.0, 0.02, -2.0, 0.5]
    return {
        "band_gap":         max(0.0, float(base[0]) + noise()),
        "e_hull":           max(0.0, float(base[1]) + noise()),
        "formation_energy": float(base[2]) + noise(),
        "t2_proxy":         min(1.0, max(0.0, float(base[3]) + noise())),
    }


def main():
    with open("configs/training.yaml") as f:
        cfg = yaml.safe_load(f)
    # Model hyperparameters live in configs/model.yaml; training.yaml has no
    # "model" key (cfg["model"] previously raised KeyError).
    with open("configs/model.yaml") as f:
        model_cfg = yaml.safe_load(f)["model"]

    device_str = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_str)

    wandb.init(project="q-matgen", name="active-learning", config=cfg)

    # Load initial labeled training data
    train_ds = CrystalDataset("data/processed/train", label_fraction=0.1)
    val_ds   = CrystalDataset("data/processed/val")
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False)

    # Unlabeled pool: rest of training set
    unlabeled_pool = list(CrystalDataset("data/processed/train", label_fraction=1.0))

    model = EquivariantGNN(
        irreps_hidden=model_cfg["irreps_hidden"],
        num_layers=model_cfg["num_layers"],
    ).to(device)
    head = PropertyHead(input_dim=128,
                        output_keys=["band_gap", "e_hull", "formation_energy", "t2_proxy"]
                        ).to(device)

    loss_fn = PhysicsInformedLoss(weights=LossWeights(**cfg["loss_weights"]))

    def train_fn(labeled_data):
        loader = DataLoader(labeled_data, batch_size=cfg["batch_size"], shuffle=True)
        optimizer = torch.optim.AdamW(
            list(model.parameters()) + list(head.parameters()),
            lr=cfg["lr"], weight_decay=cfg["weight_decay"],
        )
        for _ in range(10):   # short re-train in AL loop
            train_one_epoch(model, head, loss_fn, optimizer, loader, device)
        metrics = evaluate(model, head, val_loader, device)
        return metrics["val/mae_mean"]

    al_loop = ActiveLearningLoop(
        model=model,
        head=head,
        train_fn=train_fn,
        oracle_fn=mock_oracle,
        unlabeled_pool=unlabeled_pool,
        n_iterations=10,
        query_batch_size=10,
        device=device_str,
    )

    history = al_loop.run()
    plot_convergence(history, save_path="outputs/plots/al_convergence.png")

    wandb.finish()
    print("\n[Phase 4] Active learning complete.")


if __name__ == "__main__":
    main()
