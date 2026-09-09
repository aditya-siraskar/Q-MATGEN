"""
Parse and analyze electronic band structures from QE calculations.
Extracts bandgap and compares with GNN predictions.

Parsing reads the pw.x text output directly rather than going through
pymatgen's PWOutput, which does not reliably expose per-k-point eigenvalues.
"""

import re
import numpy as np
from pathlib import Path
from typing import List, Optional, Tuple

# "     highest occupied, lowest unoccupied level (ev):     5.1234    7.8901"
_HOMO_LUMO_RE = re.compile(
    r"highest occupied, lowest unoccupied level \(ev\):\s*"
    r"([-+]?\d*\.?\d+)\s+([-+]?\d*\.?\d+)"
)
# "     the Fermi energy is     6.5432 ev"
_FERMI_RE = re.compile(r"the Fermi energy is\s*([-+]?\d*\.?\d+)\s*ev")
# "          k = 0.0000 0.0000 0.0000 (   869 PWs)   bands (ev):"
_KPOINT_RE = re.compile(r"bands \(ev\):")
_FLOAT_RE = re.compile(r"[-+]?\d*\.\d+|[-+]?\d+")


class BandStructureAnalyzer:

    METALLIC_THRESHOLD_EV = 0.01

    def _parse_eigenvalues(self, lines: List[str]) -> List[np.ndarray]:
        """Collect per-k-point eigenvalue arrays from `bands (ev):` blocks."""
        blocks: List[np.ndarray] = []
        i = 0
        while i < len(lines):
            if _KPOINT_RE.search(lines[i]):
                values: List[float] = []
                j = i + 1
                # Numbers follow, possibly after a blank line, until a line
                # that is neither blank nor purely numeric.
                while j < len(lines):
                    stripped = lines[j].strip()
                    if not stripped:
                        if values:
                            break
                        j += 1
                        continue
                    if not re.fullmatch(r"[-+0-9.eEdD\s*]+", stripped):
                        break
                    found = _FLOAT_RE.findall(stripped)
                    if not found:
                        break
                    values.extend(float(v) for v in found)
                    j += 1
                if values:
                    blocks.append(np.array(values))
                i = j
            else:
                i += 1
        return blocks

    def extract_bandgap(self, bands_output_path: str) -> Optional[float]:
        """
        Extract the bandgap (eV) from a pw.x nscf/bands output.

        Returns None if the file is unusable or the material is metallic
        (gap below METALLIC_THRESHOLD_EV).
        """
        path = Path(bands_output_path)
        if not path.exists():
            print(f"[Bands] Missing output: {path}")
            return None

        text = path.read_text(errors="ignore")
        lines = text.splitlines()

        # Preferred: QE states HOMO and LUMO explicitly.
        matches = _HOMO_LUMO_RE.findall(text)
        if matches:
            homo, lumo = (float(v) for v in matches[-1])
            gap = lumo - homo
            print(f"[Bands] {path.name}: HOMO={homo:.4f} LUMO={lumo:.4f} gap={gap:.4f} eV")
            return gap if gap > self.METALLIC_THRESHOLD_EV else None

        # Fallback: reconstruct the gap from eigenvalues around E_F.
        fermi = _FERMI_RE.findall(text)
        blocks = self._parse_eigenvalues(lines)
        if not fermi or not blocks:
            print(f"[Bands] {path.name}: no eigenvalues or Fermi level found")
            return None

        efermi = float(fermi[-1])
        vbm, cbm = -np.inf, np.inf
        for eigenvalues in blocks:
            occupied = eigenvalues[eigenvalues <= efermi]
            unoccupied = eigenvalues[eigenvalues > efermi]
            if occupied.size:
                vbm = max(vbm, occupied.max())
            if unoccupied.size:
                cbm = min(cbm, unoccupied.min())

        if not np.isfinite(vbm) or not np.isfinite(cbm):
            print(f"[Bands] {path.name}: incomplete band occupation "
                  f"(increase nbnd?)")
            return None

        gap = cbm - vbm
        print(f"[Bands] {path.name}: E_F={efermi:.4f} VBM={vbm:.4f} "
              f"CBM={cbm:.4f} gap={gap:.4f} eV")
        return gap if gap > self.METALLIC_THRESHOLD_EV else None

    def compute_mae(
        self,
        ai_predictions: dict,   # {"material_id": predicted_bandgap}
        dft_results: dict,      # {"material_id": dft_bandgap}
    ) -> float:
        errors = []
        for mat_id, pred_gap in ai_predictions.items():
            if mat_id in dft_results and dft_results[mat_id] is not None:
                errors.append(abs(pred_gap - dft_results[mat_id]))

        if not errors:
            print("\n[Validation] No overlapping predictions and DFT results.")
            return float("inf")

        mae = float(np.mean(errors))
        print(f"\n[Validation] Bandgap MAE = {mae:.4f} eV over {len(errors)} materials")
        return mae
