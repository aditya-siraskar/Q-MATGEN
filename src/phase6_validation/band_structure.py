"""
Parse and analyze electronic band structures from QE calculations.
Extracts bandgap and compares with GNN predictions.
"""

import numpy as np
from pathlib import Path
from typing import Optional

from pymatgen.io.pwscf import PWOutput


class BandStructureAnalyzer:

    def extract_bandgap(self, bands_output_path: str) -> Optional[float]:
        """
        Extract bandgap (eV) from QE bands output.
        Returns None if the material is metallic (gap < 10 meV).
        """
        output = PWOutput(bands_output_path)
        eigenvalues = output.eigenvalues
        efermi = output.efermi

        vbm = -np.inf
        cbm = +np.inf

        for spin_eigenvals in eigenvalues.values():
            for kpt_eigenvals in spin_eigenvals:
                occupied   = kpt_eigenvals[kpt_eigenvals <= efermi]
                unoccupied = kpt_eigenvals[kpt_eigenvals > efermi]
                if len(occupied)   > 0: vbm = max(vbm, occupied.max())
                if len(unoccupied) > 0: cbm = min(cbm, unoccupied.min())

        gap = cbm - vbm
        return gap if gap > 0.01 else None

    def compute_mae(
        self,
        ai_predictions: dict,   # {"material_id": predicted_bandgap}
        dft_results: dict,      # {"material_id": dft_bandgap}
    ) -> float:
        errors = []
        for mat_id, pred_gap in ai_predictions.items():
            if mat_id in dft_results and dft_results[mat_id] is not None:
                errors.append(abs(pred_gap - dft_results[mat_id]))

        mae = np.mean(errors) if errors else float("inf")
        print(f"\n[Validation] Bandgap MAE = {mae:.4f} eV over {len(errors)} materials")
        print(f"[Validation] Target < 0.1 eV | {'PASS' if mae < 0.1 else 'FAIL'}")
        return mae
