"""
Phase 5 — XAI: Graph Integrated Gradients + UMAP Visualization
Run: python scripts/06_explain_xai.py
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
import numpy as np
import yaml
from torch_geometric.loader import DataLoader

from src.phase2_model.equivariant_gnn import EquivariantGNN
from src.phase2_model.property_head import PropertyHead
from src.phase1_data.dataset import CrystalDataset
from src.phase5_xai.integrated_gradients import GraphIntegratedGradients
from src.phase5_xai.visualizer import (
    plot_latent_umap, plot_latent_tsne, render_crystal_pyvista
)
from src.utils.io_utils import load_all_graphs


def main():
    with open("configs/training.yaml") as f:
        cfg = yaml.safe_load(f)
    # Model hyperparameters live in configs/model.yaml; training.yaml has no
    # "model" key (cfg["model"] previously raised KeyError).
    with open("configs/model.yaml") as f:
        model_cfg = yaml.safe_load(f)["model"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load trained model
    ckpt = torch.load("outputs/checkpoints/best_model.pt", map_location=device)
    model = EquivariantGNN(
        irreps_hidden=model_cfg["irreps_hidden"],
        num_layers=model_cfg["num_layers"],
    ).to(device)
    head = PropertyHead(
        input_dim=128,
        output_keys=["band_gap", "e_hull", "formation_energy", "t2_proxy"],
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    head.load_state_dict(ckpt["head_state"])
    model.eval(); head.eval()
    print("[XAI] Model loaded.")

    # ── UMAP visualization ───────────────────────────────────────────────────
    print("\n[XAI] Computing latent embeddings for UMAP...")
    test_ds = CrystalDataset("data/processed/test")
    loader  = DataLoader(test_ds, batch_size=64, shuffle=False)

    embeddings, bandgaps = [], []
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            emb = model(batch)
            embeddings.append(emb.cpu().numpy())
            if batch.y is not None:
                bandgaps.append(batch.y[:, 0].cpu().numpy())

    embeddings = np.concatenate(embeddings)
    bandgaps   = np.concatenate(bandgaps) if bandgaps else np.zeros(len(embeddings))

    # Bin bandgaps into material class labels
    labels = np.zeros(len(bandgaps), dtype=int)
    labels[bandgaps > 5.0] = 1    # wide bandgap (qubit hosts)
    labels[bandgaps < 0.5] = 2    # metallic / superconductor candidates

    label_names = {0: "Semiconductor", 1: "Wide Bandgap / Qubit Host", 2: "Metallic"}

    plot_latent_umap(embeddings, labels, label_names)
    plot_latent_tsne(embeddings, labels, label_names)

    # ── Graph Integrated Gradients ───────────────────────────────────────────
    print("\n[XAI] Computing atom attributions via Integrated Gradients...")
    ig = GraphIntegratedGradients(model, head, target_key="t2_proxy",
                                   n_steps=50, device=str(device))

    graphs = load_all_graphs("data/processed/test")
    top_graphs = sorted(
        graphs[:100],
        key=lambda d: float(d.y.reshape(-1)[3]) if d.y is not None else 0.0,
        reverse=True,
    )[:10]

    for i, g in enumerate(top_graphs):
        attributions = ig.attribute(g)
        print(f"  Graph {i}: max_attr={attributions.max():.3f}, "
              f"atoms={g.num_atoms}, formula={g.formula}")

        render_crystal_pyvista(
            None,   # structure not available directly; skip PyVista if needed
            atom_importances=attributions,
            material_id=f"candidate_{i:02d}",
            save_path=f"outputs/plots/attention_maps/candidate_{i:02d}.png",
        )

    print("\n[Phase 5] XAI complete.")
    print("  UMAP plots     → outputs/plots/umap/")
    print("  Attention maps → outputs/plots/attention_maps/")


if __name__ == "__main__":
    main()
