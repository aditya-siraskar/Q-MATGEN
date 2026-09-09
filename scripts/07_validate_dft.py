"""
Phase 6 — Autonomous DFT Validation + KPI Report
Runs Quantum ESPRESSO on top-K generated candidates and computes all KPIs.
Run: python scripts/07_validate_dft.py --config configs/dft.yaml
"""

import sys
import json
import argparse
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import yaml
import numpy as np
import torch
import wandb
from pymatgen.core import Structure

from src.phase6_validation.qe_runner import QuantumESPRESSORunner
from src.phase6_validation.band_structure import BandStructureAnalyzer
from src.phase6_validation.phonon_analysis import PhononAnalyzer
from src.phase6_validation.metrics import KPITracker
from src.phase5_xai.visualizer import plot_predicted_vs_actual


def load_generated_structures(n: int = 10) -> list:
    """Load top-N generated structures from VASP/POSCAR files."""
    structures = []
    gen_dir = Path("outputs/generated_structures")
    for f in sorted(gen_dir.glob("*.vasp"))[:n]:
        try:
            s = Structure.from_file(str(f))
            structures.append((f.stem, s))
        except Exception as e:
            print(f"[DFT] Could not load {f}: {e}")
    return structures


def load_ai_predictions(material_ids: list) -> dict:
    """
    Load GNN predictions for the generated candidates.

    Returns {} when unavailable. The previous behaviour — filling every material
    with the same constant — produced a zero-variance vector, so any Pearson
    correlation computed against it was NaN and any MAE was meaningless.
    """
    pred_path = Path("outputs/reports/ai_predictions.json")
    if pred_path.exists():
        return json.loads(pred_path.read_text())
    print(f"[DFT] WARNING: {pred_path} not found — no AI predictions to compare "
          f"against. DFT results will still be computed and saved, but "
          f"MAE/correlation will be skipped.")
    return {}


def main(config_path: str):
    with open(config_path) as f:
        cfg = yaml.safe_load(f)["dft"]

    wandb.init(project="q-matgen", name="dft-validation")

    qe = QuantumESPRESSORunner(
        qe_bin=cfg["qe_bin"],
        pseudo_dir=cfg["pseudo_dir"],
        work_dir=cfg["work_dir"],
        n_cores=cfg["n_cores"],
    )
    bs_analyzer = BandStructureAnalyzer()
    phonon      = PhononAnalyzer(work_dir=cfg["work_dir"], n_cores=cfg["n_cores"])

    top_k = cfg["top_k_candidates"]
    generated = load_generated_structures(n=top_k)

    if not generated:
        print("[DFT] No generated structures found. Run scripts/04_run_diffusion.py first.")
        return

    material_ids = [m[0] for m in generated]
    ai_preds = load_ai_predictions(material_ids)

    dft_bandgaps = {}
    phonon_stable = {}

    for mat_id, struct in generated:
        print(f"\n[DFT] Processing: {mat_id} ({struct.formula})")
        try:
            qe.generate_scf_input(struct, mat_id, **{
                k: v for k, v in cfg["scf"].items()
                if k in ["ecutwfc", "kpoints"]
            })
            qe.run_scf(mat_id)

            # NSCF on a denser mesh — this is what produces the eigenvalues.
            # Without it bands.out never exists and no gap can be extracted.
            nscf_kpts = [max(2 * k, 8) for k in cfg["scf"].get("kpoints", [8, 8, 8])]
            qe.generate_nscf_input(
                struct, mat_id,
                ecutwfc=cfg["scf"].get("ecutwfc", 60.0),
                kpoints=nscf_kpts,
                nbnd=cfg.get("bands", {}).get("nbnd"),
            )
            qe.run_nscf(mat_id)

            # Band structure
            bands_out = Path(cfg["work_dir"]) / mat_id / "bands.out"
            if bands_out.exists():
                gap = bs_analyzer.extract_bandgap(str(bands_out))
                dft_bandgaps[mat_id] = gap
                wandb.log({f"dft/{mat_id}/bandgap": gap})

            # Phonon stability
            is_stable = phonon.check_stability(mat_id)
            phonon_stable[mat_id] = is_stable
            wandb.log({f"dft/{mat_id}/phonon_stable": is_stable})

        except Exception as e:
            print(f"[DFT] {mat_id} failed: {e}")
            dft_bandgaps[mat_id] = None
            phonon_stable[mat_id] = None

    # KPI computation
    tracker = KPITracker()

    valid_pairs = [
        (mat_id, ai_preds[mat_id]["band_gap"], dft_bandgaps[mat_id])
        for mat_id in material_ids
        if dft_bandgaps.get(mat_id) is not None and mat_id in ai_preds
    ]

    # Save the DFT gaps regardless — they are the expensive artefact.
    Path("outputs/reports").mkdir(parents=True, exist_ok=True)
    Path("outputs/reports/dft_bandgaps.json").write_text(
        json.dumps(dft_bandgaps, indent=2)
    )

    if len(valid_pairs) < 2:
        print(f"[DFT] Only {len(valid_pairs)} matched prediction/DFT pair(s); "
              f"skipping MAE and correlation (correlation needs >= 2 points "
              f"with nonzero variance).")

    if len(valid_pairs) >= 2:
        mids, ai_bg, dft_bg = zip(*valid_pairs)
        ai_bg  = np.array(ai_bg,  dtype=float)
        dft_bg = np.array(dft_bg, dtype=float)

        plot_predicted_vs_actual(
            predicted=ai_bg, actual=dft_bg,
            property_name="Band Gap (eV)",
            save_path="outputs/plots/band_structures/pred_vs_actual.png",
        )

        mae  = tracker.compute_mae(ai_bg, dft_bg)
        corr = tracker.compute_correlation(ai_bg, dft_bg)
        wandb.log({"validation/bandgap_mae": mae, "validation/bandgap_corr": corr})

    # Save phonon stability report
    phon_report = {mid: phonon_stable.get(mid) for mid in material_ids}
    Path("outputs/reports/phonon_stability.json").write_text(
        json.dumps(phon_report, indent=2)
    )

    wandb.finish()
    print("\n[Phase 6] DFT validation complete.")
    print("  Structures → outputs/generated_structures/")
    print("  Plots      → outputs/plots/band_structures/")
    print("  Reports    → outputs/reports/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/dft.yaml")
    args = parser.parse_args()
    main(args.config)
