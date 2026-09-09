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
    """
    Convert a normalized lattice tensor [a,b,c,alpha,beta,gamma] back to a Lattice.

    Angles are clamped away from the degenerate limits: a cell with an angle at
    or near 0 or 180 degrees (or whose angles cannot close a triangle) has a
    singular metric tensor, and pymatgen returns NaN basis vectors rather than
    raising, which then propagates silently into the exported structures.
    """
    p = np.nan_to_num(params.cpu().numpy(), nan=0.5, posinf=1.0, neginf=0.0)

    a, b, c = (float(np.clip(v * 20.0, 2.0, 20.0)) for v in p[:3])
    alpha, beta, gamma = (float(np.clip(v * 180.0, 30.0, 150.0)) for v in p[3:6])

    # A cell exists only if its metric tensor is positive definite:
    #   1 - cos^2(a) - cos^2(b) - cos^2(g) + 2 cos(a) cos(b) cos(g) > 0
    # Clamping each angle independently is not sufficient (30/30/150 satisfies
    # the per-angle bounds but cannot close), so verify the joint condition and
    # fall back to a right-angled cell, keeping the generated edge lengths.
    ca, cb, cg = (np.cos(np.radians(x)) for x in (alpha, beta, gamma))
    if 1.0 - ca**2 - cb**2 - cg**2 + 2 * ca * cb * cg <= 1e-6:
        alpha = beta = gamma = 90.0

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


def main(config_path: str, allow_untrained: bool = False,
         n_structures: int = None, ddim_override: int = None):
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
    elif allow_untrained:
        print("[Gen] WARNING: no checkpoint — sampling from RANDOM weights. "
              "Output is noise and is not a scientific result.")
    else:
        print(f"[Gen] ERROR: no diffusion checkpoint at {ckpt_path}.\n"
              f"      Train one first:  python scripts/03b_train_diffusion.py\n"
              f"      Or pass --allow-untrained to smoke-test the plumbing.")
        sys.exit(1)

    # weight=1.0 here on purpose: the strength knob is `guidance_scale`, applied
    # once inside sample_ddim. Passing cfg["guidance_scale"] in both places
    # multiplied it twice (3.0 -> 9.0 effective).
    guidance = SchroedingerGuidance(weight=1.0, device=str(device))
    checker  = ChemicalChecker(
        overlap_tolerance=cfg["checker"]["overlap_tolerance"],
        max_elements=cfg["checker"]["max_elements"],
    )

    n_total   = n_structures or cfg["n_structures"]
    batch_sz  = cfg["batch_size"]
    ddim_steps = ddim_override or cfg["ddim_steps"]

    all_valid_structures = []
    all_lattice_params   = []
    reject_reasons: list = []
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

            n_generated += 1
            try:
                struct = tensor_to_structure(c_g, a_g, l_g)
                valid, reasons = checker.validate(struct)

                if valid:
                    n_valid += 1
                    all_valid_structures.append(struct)
                    all_lattice_params.append(l_g.cpu().numpy())

                    mat_id = f"gen_{n_valid:05d}"
                    export_for_vesta(struct, mat_id,
                                     output_dir="outputs/generated_structures")
                else:
                    reject_reasons.extend(reasons)
            except Exception as exc:
                # Previously a bare `except: continue` that also sat before the
                # n_generated increment, so a systematic failure showed up as
                # "0/0 generated" with no diagnostic at all.
                reject_reasons.append(f"{type(exc).__name__}: {exc}")

        wandb.log({
            "gen/n_generated": n_generated,
            "gen/n_valid":     n_valid,
            "gen/validity_rate": n_valid / max(n_generated, 1),
        })

    print(f"\n[Gen] Done: {n_valid}/{n_generated} valid "
          f"({100*n_valid/max(n_generated,1):.1f}%)")

    from collections import Counter
    top_rejects = Counter(
        r.split("@")[0].split(":")[0].strip() for r in reject_reasons
    ).most_common(5)
    if top_rejects:
        print("[Gen] Most common rejection reasons:")
        for reason, count in top_rejects:
            print(f"       {count:5d}  {reason}")

    # Save summary
    summary = {
        "n_generated": n_generated,
        "n_valid": n_valid,
        "validity_rate": n_valid / max(n_generated, 1),
        "top_rejection_reasons": top_rejects,
        "formulas": [s.formula for s in all_valid_structures[:50]],
    }
    Path("outputs/reports").mkdir(parents=True, exist_ok=True)
    Path("outputs/reports/generation_summary.json").write_text(json.dumps(summary, indent=2))

    wandb.finish()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/generation.yaml")
    parser.add_argument("--allow-untrained", action="store_true",
                        help="sample from random weights (plumbing smoke test only)")
    parser.add_argument("--n-structures", type=int, default=None,
                        help="override generation.n_structures")
    parser.add_argument("--ddim-steps", type=int, default=None,
                        help="override generation.ddim_steps")
    args = parser.parse_args()
    main(args.config, allow_untrained=args.allow_untrained,
         n_structures=args.n_structures, ddim_override=args.ddim_steps)
