"""
Phase 3 (training) — Train the CrystalDiffusion denoiser.

This step was missing: `CrystalDiffusion.p_losses` existed but nothing called it,
and `04_run_diffusion.py` loaded `outputs/checkpoints/diffusion_best.pt`, which
nothing ever wrote. Generation therefore sampled from randomly initialised
weights.

Trains on fractional coordinates, integer atom types and the normalised lattice
stored on each graph by `CrystalGraphBuilder` (rebuild graphs with
`scripts/02_build_graphs.py` if your .pt files predate those fields).

Run:
    python scripts/03b_train_diffusion.py
    python scripts/03b_train_diffusion.py --epochs 50 --batch-size 64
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

from src.phase1_data.dataset import CrystalDataset
from src.phase3_generation.diffusion import CrystalDiffusion
from src.phase3_generation.schrodinger_loss import SchroedingerGuidance


REQUIRED_FIELDS = ("frac_coords", "atom_types", "u")


def _check_fields(dataset) -> None:
    sample = dataset[0]
    missing = [f for f in REQUIRED_FIELDS if getattr(sample, f, None) is None]
    if missing:
        raise SystemExit(
            f"ERROR: graphs are missing {missing}.\n"
            f"       These are written by CrystalGraphBuilder for the diffusion\n"
            f"       model. Rebuild with: python scripts/02_build_graphs.py"
        )


def _unpack(batch, device):
    """Pull the generative tensors off a collated PyG batch."""
    coords = batch.frac_coords.to(device)            # (N, 3)
    atom_types = batch.atom_types.to(device)         # (N,)
    lattice = batch.u.to(device).view(-1, 6)         # (B, 6)
    graph_index = batch.batch.to(device)             # (N,)
    return coords, atom_types, lattice, graph_index


def run_epoch(model, loader, device, optimizer=None, guidance=None, grad_clip=10.0):
    """One pass. Training when `optimizer` is given, evaluation otherwise."""
    training = optimizer is not None
    model.train() if training else model.eval()

    totals = {"loss_total": 0.0, "loss_coord": 0.0, "loss_lattice": 0.0}
    n_batches = 0

    for batch in loader:
        coords, atom_types, lattice, graph_index = _unpack(batch, device)

        with torch.set_grad_enabled(training):
            losses = model.p_losses(
                coords_0=coords,
                atom_types=atom_types,
                lattice_0=lattice,
                batch=graph_index,
                physics_loss_fn=guidance,
            )

            if training:
                optimizer.zero_grad()
                losses["loss_total"].backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()

        for key in totals:
            totals[key] += float(losses[key].detach())
        n_batches += 1

    return {k: v / max(n_batches, 1) for k, v in totals.items()}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/training.yaml")
    ap.add_argument("--model-config", default="configs/model.yaml")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument(
        "--physics", action="store_true",
        help="add the tight-binding guidance term to the training loss. Off by "
             "default: TightBindingProxy on-site energies are randomly "
             "initialised and are not fitted anywhere, so the term contributes "
             "noise until those parameters are trained against DFT energies.",
    )
    args = ap.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    with open(args.model_config) as f:
        model_cfg = yaml.safe_load(f)["model"]["diffusion"]

    epochs = args.epochs or cfg.get("epochs", 200)
    batch_size = args.batch_size or cfg.get("batch_size", 32)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Diff] Device: {device}")

    train_ds = CrystalDataset(cfg["data"]["train_dir"])
    val_ds = CrystalDataset(cfg["data"]["val_dir"])
    _check_fields(train_ds)
    print(f"[Diff] Train: {len(train_ds)} graphs | Val: {len(val_ds)} graphs")

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=args.num_workers)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                            num_workers=args.num_workers)

    model = CrystalDiffusion(
        n_atom_types=model_cfg.get("n_atom_types", 89),
        num_timesteps=model_cfg.get("num_timesteps", 1000),
        beta_schedule=model_cfg.get("beta_schedule", "cosine"),
        s=model_cfg.get("s", 0.008),
    ).to(device)
    model.schedule.to(device)

    guidance = None
    if args.physics:
        guidance = SchroedingerGuidance(
            weight=model_cfg.get("schrodinger_weight", 0.1), device=str(device)
        )
        print("[Diff] Physics guidance ENABLED (see --physics caveat)")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                  weight_decay=cfg.get("weight_decay", 1e-5))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    wandb.init(
        project=cfg.get("project", "q-matgen"),
        name=f"{cfg.get('run_name', 'qmatgen-v1')}-diffusion",
        config={"epochs": epochs, "batch_size": batch_size, "lr": args.lr,
                **model_cfg},
        mode=os.getenv("WANDB_MODE", "online"),
    )

    ckpt_dir = Path(cfg.get("checkpoint_dir", "outputs/checkpoints"))
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / "diffusion_best.pt"

    best_val = float("inf")
    for epoch in range(epochs):
        train_stats = run_epoch(model, train_loader, device, optimizer, guidance,
                                grad_clip=cfg.get("grad_clip", 10.0))
        # Fixed seed so the sampled timesteps are comparable across epochs;
        # otherwise validation loss is dominated by which t happened to be drawn.
        torch.manual_seed(1234)
        val_stats = run_epoch(model, val_loader, device, guidance=guidance)
        scheduler.step()

        wandb.log({
            "epoch": epoch + 1,
            **{f"diff_train/{k}": v for k, v in train_stats.items()},
            **{f"diff_val/{k}": v for k, v in val_stats.items()},
        })
        print(f"Epoch {epoch+1:03d} | train {train_stats['loss_total']:.4f} "
              f"(coord {train_stats['loss_coord']:.4f}, "
              f"lattice {train_stats['loss_lattice']:.4f}) "
              f"| val {val_stats['loss_total']:.4f}")

        if val_stats["loss_total"] < best_val:
            best_val = val_stats["loss_total"]
            torch.save({
                "epoch": epoch,
                "model_state": model.state_dict(),
                "val_loss": best_val,
                "config": {"training": cfg, "diffusion": model_cfg},
            }, ckpt_path)
            print(f"  -> New best saved (val_loss={best_val:.4f}) → {ckpt_path}")

    wandb.finish()
    print(f"\n[Diff] Complete. Best val loss: {best_val:.4f}")
    print(f"[Diff] Now run: python scripts/04_run_diffusion.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
