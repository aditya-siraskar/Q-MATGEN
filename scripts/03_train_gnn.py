"""
Phase 2 — Train EquivariantGNN
Run: python scripts/03_train_gnn.py --config configs/training.yaml
"""

import os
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


def main(args):
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    # Model hyperparameters live in configs/model.yaml. training.yaml has no
    # "model" key, so reading cfg["model"] here raised KeyError before the run
    # ever started.
    with open(args.model_config) as f:
        model_cfg = yaml.safe_load(f)["model"]

    epochs = args.epochs or cfg.get("epochs", 200)
    batch_size = args.batch_size or cfg.get("batch_size", 32)

    wandb.init(project=cfg.get("project", "q-matgen"),
               name=cfg.get("run_name", "qmatgen-v1"),
               config={**cfg, "model": model_cfg,
                       "epochs": epochs, "batch_size": batch_size},
               mode=os.getenv("WANDB_MODE", "online"))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Train] Device: {device}")

    train_ds = CrystalDataset(cfg["data"]["train_dir"],
                               label_fraction=cfg.get("label_fraction", 1.0))
    val_ds   = CrystalDataset(cfg["data"]["val_dir"])
    print(f"[Train] Train: {len(train_ds)} graphs | Val: {len(val_ds)} graphs")

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                               num_workers=args.num_workers, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False,
                               num_workers=args.num_workers, pin_memory=True)

    model = EquivariantGNN(
        irreps_hidden=model_cfg["irreps_hidden"],
        num_layers=model_cfg["num_layers"],
        radial_bins=model_cfg["radial_bins"],
    ).to(device)

    head = PropertyHead(
        input_dim=128,
        output_keys=["band_gap", "e_hull", "formation_energy", "t2_proxy"],
    ).to(device)

    loss_fn = PhysicsInformedLoss(weights=LossWeights(**cfg["loss_weights"]))

    params = list(model.parameters()) + list(head.parameters())
    optimizer = torch.optim.AdamW(params, lr=args.lr or cfg["lr"],
                                  weight_decay=cfg["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    checkpoint_dir = Path(cfg["checkpoint_dir"])
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    best_val_mae = float("inf")

    for epoch in range(epochs):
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
    parser.add_argument("--model-config", default="configs/model.yaml")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--num-workers", type=int, default=2)
    main(parser.parse_args())
