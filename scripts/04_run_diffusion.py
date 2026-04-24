"""
Phase 3 — Crystal Structure Generation via Physics-Guided Diffusion
Run: python scripts/04_run_diffusion.py --config configs/generation.yaml
"""

import sys
import argparse
import json
import random
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import yaml
import torch
import numpy as np
import wandb
from tqdm import trange
from pymatgen.core import Structure, Lattice, Element

from src.phase3_generation.diffusion import CrystalDiffusion
from src.phase3_generation.schrodinger_loss import SchroedingerGuidance
from src.phase3_generation.chemical_checker import ChemicalChecker
from src.phase5_xai.visualizer import export_for_vesta, plot_latent_umap


# Elements suitable for qubit-hosting semiconductors
CANDIDATE_ELEMENTS = [6, 14, 7, 5, 13, 31, 15]  # C, Si, N, B, Al, Ga, P


def lattice_from_params(params: torch.Tensor) -> Lattice:
    """Convert normalized lattice tensor [a,b,c,α,β,γ] back to Lattice."""
    p = params.cpu().numpy()
    a, b, c = p[0] * 20.0, p[1] * 20.0, p[2] * 20.0
    alpha, beta, gamma = p[3] * 180.0, p[4] * 180.0, p[5] * 180.0
    a = max(a, 2.0); b = max(b, 2.0); c = max(c, 2.0)
    return Lattice.from_parameters(a, b, c, alpha, beta, gamma)


def tensor_to_structure(
    coords: torch.Tensor,
    atom_types: torch.Tensor,
    lattice_params: torch.Tensor,
) -> Structure:
    latt = lattice_from_params(lattice_params)
    species = [Element.from_Z(int(z.clamp(1, 89))) for z in atom_types]
    frac_coords = coords.cpu().numpy() % 1.0
    return Structure(latt, species, frac_coords)


def main(config_path: str):
    with open(config_path) as f:
        cfg = yaml.safe_load(f)["generation"]

    wandb.init(project="q-matgen", name="generation-run", config=cfg)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Gen] Device: {device}")

    model = CrystalDiffusion(
        n_atom_types=89,
        num_timesteps=1000,
        beta_schedule="cosine",
    ).to(device)

    # Load checkpoint if available
    ckpt_path = Path("outputs/checkpoints/diffusion_best.pt")
    if ckpt_path.exists():
        model.load_state_dict(torch.load(ckpt_path, map_location=device)["model_state"])
        print(f"[Gen] Loaded diffusion checkpoint from {ckpt_path}")
    else:
        print("[Gen] No checkpoint found — using untrained model (for testing only)")

    guidance = SchroedingerGuidance(weight=cfg.get("guidance_scale", 0.1), device=str(device))
    checker  = ChemicalChecker(
        overlap_tolerance=cfg["checker"]["overlap_tolerance"],
        max_elements=cfg["checker"]["max_elements"],
    )

    n_total   = cfg["n_structures"]
    batch_sz  = cfg["batch_size"]
    ddim_steps = cfg["ddim_steps"]

    all_valid_structures = []
    all_lattice_params   = []
    n_generated = 0
    n_valid     = 0

    print(f"\n[Gen] Generating {n_total} structures...")

    for batch_idx in trange(0, n_total, batch_sz, desc="Generating"):
        B = min(batch_sz, n_total - batch_idx)
        n_atoms = random.randint(2, 8)  # atoms per cell

        atom_types = torch.tensor(
            random.choices(CANDIDATE_ELEMENTS, k=B * n_atoms),
            dtype=torch.long, device=device,
        )
        batch = torch.repeat_interleave(torch.arange(B, device=device), n_atoms)
        lattice_init = torch.rand(B, 6, device=device)

        coords_gen, lattice_gen = model.sample_ddim(
            atom_types=atom_types,
            lattice_init=lattice_init,
            batch=batch,
            ddim_steps=ddim_steps,
            guidance_fn=guidance,
            guidance_scale=cfg.get("guidance_scale", 3.0),
        )

        for g in range(B):
            mask = batch == g
            c_g = coords_gen[mask]
            a_g = atom_types[mask]
            l_g = lattice_gen[g]

            try:
                struct = tensor_to_structure(c_g, a_g, l_g)
                valid, reasons = checker.validate(struct)
                n_generated += 1

                if valid:
                    n_valid += 1
                    all_valid_structures.append(struct)
                    all_lattice_params.append(l_g.cpu().numpy())

                    mat_id = f"gen_{n_valid:05d}"
                    export_for_vesta(struct, mat_id,
                                     output_dir="outputs/generated_structures")
            except Exception:
                continue

        wandb.log({
            "gen/n_generated": n_generated,
            "gen/n_valid":     n_valid,
            "gen/validity_rate": n_valid / max(n_generated, 1),
        })

    print(f"\n[Gen] Done: {n_valid}/{n_generated} valid "
          f"({100*n_valid/max(n_generated,1):.1f}%)")

    # Save summary
    summary = {
        "n_generated": n_generated,
        "n_valid": n_valid,
        "validity_rate": n_valid / max(n_generated, 1),
        "formulas": [s.formula for s in all_valid_structures[:50]],
    }
    Path("outputs/reports").mkdir(parents=True, exist_ok=True)
    Path("outputs/reports/generation_summary.json").write_text(json.dumps(summary, indent=2))

    wandb.finish()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/generation.yaml")
    args = parser.parse_args()
    main(args.config)
