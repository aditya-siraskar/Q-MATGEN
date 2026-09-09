"""
KPI tracking for Phase 6.

Key Performance Indicators:
  1. Novelty Score      — % of generated structures not in existing databases
  2. Validity Rate      — % passing chemical checker
  3. Stability Rate     — % with E_hull < 0.1 eV/atom
  4. Bandgap MAE        — vs. DFT ground truth
  5. T2 Correlation     — AI-predicted vs. DFT-calculated Tc/T2
"""

import json
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional
from pymatgen.core import Structure
from pymatgen.analysis.structure_matcher import StructureMatcher


class KPITracker:
    """
    Computes and logs KPIs for the final validation phase.
    """

    def __init__(
        self,
        known_structures: Optional[List[Structure]] = None,
        novelty_threshold: float = 0.3,
    ):
        self.known_structures = known_structures or []
        self.matcher = StructureMatcher(ltol=0.2, stol=0.3, angle_tol=5)
        self.novelty_threshold = novelty_threshold

    def novelty_score(self, generated: List[Structure]) -> float:
        """
        Fraction of generated structures NOT matching any known structure.
        Uses pymatgen StructureMatcher for symmetry-aware comparison.
        """
        if not self.known_structures:
            print("[KPI] No known structures provided; novelty = 1.0 (all novel)")
            return 1.0

        novel_count = 0
        for gen in generated:
            is_novel = True
            for known in self.known_structures:
                if self.matcher.fit(gen, known):
                    is_novel = False
                    break
            if is_novel:
                novel_count += 1

        score = novel_count / len(generated)
        print(f"[KPI] Novelty Score: {score:.2%} ({novel_count}/{len(generated)} novel)")
        return score

    def validity_rate(self, validity_flags: List[bool]) -> float:
        rate = sum(validity_flags) / max(len(validity_flags), 1)
        print(f"[KPI] Validity Rate: {rate:.2%}")
        return rate

    def stability_rate(self, ehull_values: List[float], threshold: float = 0.1) -> float:
        stable = sum(e < threshold for e in ehull_values)
        rate = stable / max(len(ehull_values), 1)
        print(f"[KPI] Stability Rate (E_hull < {threshold} eV/atom): {rate:.2%}")
        return rate

    def compute_mae(self, predicted: np.ndarray, actual: np.ndarray) -> float:
        mae = np.abs(predicted - actual).mean()
        print(f"[KPI] MAE: {mae:.4f}")
        return float(mae)

    def compute_correlation(self, predicted: np.ndarray, actual: np.ndarray) -> float:
        predicted = np.asarray(predicted, dtype=float)
        actual = np.asarray(actual, dtype=float)

        # Pearson r is undefined for fewer than 2 points or a constant vector;
        # np.corrcoef returns NaN there rather than raising.
        if predicted.size < 2 or predicted.std() == 0 or actual.std() == 0:
            print("[KPI] Pearson Correlation: undefined "
                  "(need >= 2 points and nonzero variance in both series)")
            return float("nan")

        corr = float(np.corrcoef(predicted, actual)[0, 1])
        print(f"[KPI] Pearson Correlation: {corr:.4f}")
        return corr

    def generate_report(
        self,
        generated_structures: List[Structure],
        validity_flags: List[bool],
        ehull_values: List[float],
        ai_bandgaps: np.ndarray,
        dft_bandgaps: np.ndarray,
        ai_t2: np.ndarray,
        dft_t2: np.ndarray,
        save_path: str = "outputs/reports/kpi_report.json",
    ) -> dict:
        """
        Compute all KPIs and save a JSON report.
        """
        report = {
            "novelty_score":     self.novelty_score(generated_structures),
            "validity_rate":     self.validity_rate(validity_flags),
            "stability_rate":    self.stability_rate(ehull_values),
            "bandgap_mae_ev":    self.compute_mae(ai_bandgaps, dft_bandgaps),
            "bandgap_corr":      self.compute_correlation(ai_bandgaps, dft_bandgaps),
            "t2_mae":            self.compute_mae(ai_t2, dft_t2),
            "t2_correlation":    self.compute_correlation(ai_t2, dft_t2),
            "n_generated":       len(generated_structures),
            "n_dft_validated":   len(dft_bandgaps),
        }

        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        Path(save_path).write_text(json.dumps(report, indent=2))
        print(f"\n[KPI] Report saved → {save_path}")

        print("\n=== Q-MatGen KPI Summary ===")
        for k, v in report.items():
            if isinstance(v, float):
                print(f"  {k:<25}: {v:.4f}")
            else:
                print(f"  {k:<25}: {v}")

        return report
