"""
Visualization suite for Q-MatGen (Phase 5).

  1. UMAP/t-SNE latent space plots — clusters superconductors vs. topological insulators
  2. PyVista 3D crystal renders — with atom importance heatmaps from IG
  3. VESTA export — publication-quality CIF/POSCAR files
  4. Attention map heatmaps — which edges the GNN attends to most
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from pathlib import Path
from typing import List, Optional, Dict

from pymatgen.core import Structure
from pymatgen.io.vasp import Poscar


# ── UMAP / t-SNE ──────────────────────────────────────────────────────────────

def plot_latent_umap(
    embeddings: np.ndarray,             # (N, D) graph embeddings
    labels: np.ndarray,                 # (N,) integer class labels
    label_names: Dict[int, str],        # {0: "Superconductor", 1: "Topological Insulator", ...}
    save_path: str = "outputs/plots/umap/latent_umap.png",
    n_neighbors: int = 15,
    min_dist: float = 0.1,
) -> None:
    """
    Project high-dim embeddings to 2D via UMAP and plot by material class.
    """
    import umap

    reducer = umap.UMAP(n_neighbors=n_neighbors, min_dist=min_dist, random_state=42)
    coords_2d = reducer.fit_transform(embeddings)

    fig, ax = plt.subplots(figsize=(10, 8))
    colors = plt.colormaps["tab10"]
    unique_labels = np.unique(labels)

    for i, lbl in enumerate(unique_labels):
        mask = labels == lbl
        ax.scatter(
            coords_2d[mask, 0], coords_2d[mask, 1],
            c=[colors(i / max(len(unique_labels) - 1, 1))],
            label=label_names.get(int(lbl), str(lbl)),
            alpha=0.6, s=20,
        )

    ax.set_title("Latent Space UMAP — Material Class Clustering", fontsize=14)
    ax.set_xlabel("UMAP-1"); ax.set_ylabel("UMAP-2")
    ax.legend(loc="best", fontsize=10)
    ax.grid(True, alpha=0.3)

    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[Viz] UMAP saved → {save_path}")


def plot_latent_tsne(
    embeddings: np.ndarray,
    labels: np.ndarray,
    label_names: Dict[int, str],
    save_path: str = "outputs/plots/umap/latent_tsne.png",
    perplexity: int = 30,
) -> None:
    from sklearn.manifold import TSNE

    coords_2d = TSNE(n_components=2, perplexity=perplexity, random_state=42).fit_transform(embeddings)

    fig, ax = plt.subplots(figsize=(10, 8))
    colors = plt.colormaps["tab10"]
    for i, lbl in enumerate(np.unique(labels)):
        mask = labels == lbl
        ax.scatter(coords_2d[mask, 0], coords_2d[mask, 1],
                   c=[colors(i / 9)], label=label_names.get(int(lbl), str(lbl)),
                   alpha=0.6, s=20)

    ax.set_title("Latent Space t-SNE", fontsize=14)
    ax.legend(loc="best"); ax.grid(True, alpha=0.3)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[Viz] t-SNE saved → {save_path}")


# ── 3D Crystal render (PyVista) ───────────────────────────────────────────────

def render_crystal_pyvista(
    structure: Structure,
    atom_importances: Optional[np.ndarray] = None,
    material_id: str = "crystal",
    save_path: Optional[str] = None,
) -> None:
    """
    Render a crystal structure in 3D using PyVista.
    Atoms are colored by their Integrated Gradient importance score (if provided).
    """
    if structure is None:
        print(f"[Viz] No structure supplied for {material_id}; skipping 3D render.")
        return

    try:
        import pyvista as pv
    except ImportError:
        print("[Viz] PyVista not installed. Skipping 3D render.")
        return

    pv.global_theme.background = "white"
    pl = pv.Plotter(off_screen=save_path is not None)
    pl.set_background("white")

    # Colormap for importance scores.
    # plt.get_cmap, not cm.get_cmap: the latter was deprecated in matplotlib 3.7
    # and removed in 3.9.
    cmap = plt.get_cmap("hot_r")

    for i, site in enumerate(structure):
        pos = site.coords.tolist()
        importance = float(atom_importances[i]) if atom_importances is not None else 0.5
        color = [int(255 * c) for c in cmap(importance)[:3]]

        radius = float(site.specie.atomic_radius or 1.0) * 0.5
        sphere = pv.Sphere(radius=radius, center=pos, theta_resolution=20, phi_resolution=20)
        pl.add_mesh(sphere, color=color, smooth_shading=True)

        # Atom label
        pl.add_point_labels(
            [pos], [site.specie.symbol],
            font_size=12, text_color="black", always_visible=True,
        )

    # Draw unit cell box
    latt = structure.lattice
    origin = [0, 0, 0]
    pl.add_mesh(pv.Box(bounds=[0, latt.a, 0, latt.b, 0, latt.c]), style="wireframe",
                color="gray", line_width=2)

    pl.add_title(f"{structure.formula} | {material_id}", font_size=10)

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        pl.screenshot(save_path)
        print(f"[Viz] 3D render saved → {save_path}")
    else:
        pl.show()

    pl.close()


# ── VESTA export ──────────────────────────────────────────────────────────────

def export_for_vesta(
    structure: Structure,
    material_id: str,
    output_dir: str = "outputs/generated_structures",
) -> str:
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    poscar = Poscar(structure, comment=f"Q-MatGen: {material_id}")
    path = str(out_dir / f"{material_id}.vasp")
    poscar.write_file(path)
    print(f"[VESTA] {material_id} → {path}")
    return path


# ── Convergence / Accuracy plots ──────────────────────────────────────────────

def plot_convergence(
    history: List[dict],
    save_path: str = "outputs/plots/al_convergence.png",
) -> None:
    """Plot active learning convergence: Val MAE vs. labeled samples."""
    n_labeled = [h["n_labeled"] for h in history]
    val_mae   = [h["val_mae"]   for h in history]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(n_labeled, val_mae, "o-", color="steelblue", linewidth=2, markersize=8)
    ax.set_xlabel("Number of Labeled Samples"); ax.set_ylabel("Validation MAE (eV)")
    ax.set_title("Active Learning Convergence")
    ax.grid(True, alpha=0.3)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[Viz] Convergence plot → {save_path}")


def plot_predicted_vs_actual(
    predicted: np.ndarray,
    actual: np.ndarray,
    property_name: str = "Band Gap (eV)",
    save_path: str = "outputs/plots/pred_vs_actual.png",
) -> None:
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.scatter(actual, predicted, alpha=0.5, s=30, color="steelblue")
    lims = [min(actual.min(), predicted.min()), max(actual.max(), predicted.max())]
    ax.plot(lims, lims, "r--", linewidth=1.5, label="Perfect prediction")
    mae = np.abs(predicted - actual).mean()
    ax.set_xlabel(f"DFT {property_name}"); ax.set_ylabel(f"Predicted {property_name}")
    ax.set_title(f"Predicted vs. Actual | MAE = {mae:.3f}")
    ax.legend(); ax.grid(True, alpha=0.3)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[Viz] Scatter plot → {save_path}")
