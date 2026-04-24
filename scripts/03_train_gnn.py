"""
Phase 2 — Train EquivariantGNN
Run: python scripts/03_train_gnn.py --config configs/training.yaml
"""

import sys
import argparse
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import yaml
import torch
import wandb
from torch_geometric.loader import DataLoader

from src.phase2_model.equivariant_gnn import EquivariantGNN
from src.phase2_model.property_head import PropertyHead
from src.phase2_model.physics_loss import PhysicsInformedLoss, LossWeights
from src.phase2_model.trainer import train_one_epoch, evaluate
from src.phase1_data.dataset import CrystalDataset


def main(config_path: str):
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    wandb.init(project=cfg.get("project", "q-matgen"),
               name=cfg.get("run_name", "qmatgen-v1"),
               config=cfg)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Train] Device: {device}")

    train_ds = CrystalDataset(cfg["data"]["train_dir"],
                               label_fraction=cfg.get("label_fraction", 1.0))
    val_ds   = CrystalDataset(cfg["data"]["val_dir"])

    train_loader = DataLoader(train_ds, batch_size=cfg["batch_size"], shuffle=True,
                               num_workers=4, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=cfg["batch_size"], shuffle=False,
                               num_workers=4, pin_memory=True)

    model = EquivariantGNN(
        irreps_hidden=cfg["model"]["irreps_hidden"],
        num_layers=cfg["model"]["num_layers"],
        radial_bins=cfg["model"]["radial_bins"],
    ).to(device)

    head = PropertyHead(
        input_dim=128,
        output_keys=["band_gap", "e_hull", "formation_energy", "t2_proxy"],
    ).to(device)

    loss_fn = PhysicsInformedLoss(weights=LossWeights(**cfg["loss_weights"]))

    params = list(model.parameters()) + list(head.parameters())
    optimizer = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg["epochs"])

    checkpoint_dir = Path(cfg["checkpoint_dir"])
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    best_val_mae = float("inf")

    for epoch in range(cfg["epochs"]):
        train_loss = train_one_epoch(
            model, head, loss_fn, optimizer, train_loader, device,
            grad_clip=cfg.get("grad_clip", 10.0),
        )
        metrics = evaluate(model, head, val_loader, device)
        scheduler.step()

        val_mae = metrics["val/mae_mean"]
        wandb.log({"epoch": epoch + 1, "train/loss": train_loss, **metrics})
        print(f"Epoch {epoch+1:03d} | Train: {train_loss:.4f} | Val MAE: {val_mae:.4f}")

        if val_mae < best_val_mae:
            best_val_mae = val_mae
            ckpt = {
                "epoch": epoch, "model_state": model.state_dict(),
                "head_state": head.state_dict(), "val_mae": val_mae, "config": cfg,
            }
            torch.save(ckpt, checkpoint_dir / "best_model.pt")
            print(f"  -> New best saved (val_mae={val_mae:.4f})")

    wandb.finish()
    print(f"\n[Train] Complete. Best Val MAE: {best_val_mae:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/training.yaml")
    args = parser.parse_args()
    main(args.config)
