"""
Materials Project API wrapper.
Pulls crystal structures with DFT-computed properties.
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from mp_api.client import MPRester
from pymatgen.core import Structure


class MaterialsProjectFetcher:

    def __init__(self, api_key: str, save_dir: str = "data/raw/mp"):
        self.api_key = api_key
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)

    def _doc_to_record(self, doc) -> Dict[str, Any]:
        return {
            "mp_id": doc.material_id,
            "formula": doc.formula_pretty,
            "band_gap": doc.band_gap,
            "e_hull": doc.energy_above_hull,
            "formation_energy": doc.formation_energy_per_atom,
            "magnetization": getattr(doc, "total_magnetization", None),
            "spacegroup": doc.symmetry.symbol if doc.symmetry else None,
            "structure": doc.structure.as_dict(),
            "source": "mp_dft",
            "fidelity": "high",
        }

    def fetch_wide_bandgap(
        self,
        min_bandgap: float = 2.0,
        max_ehull: float = 0.05,
        elements: Optional[List[str]] = None,
        max_nsites: int = 50,
    ) -> List[Dict[str, Any]]:
        elements = elements or ["C", "Si", "N", "B", "Al", "Ga", "P"]

        with MPRester(self.api_key) as mpr:
            docs = mpr.materials.summary.search(
                band_gap=(min_bandgap, None),
                energy_above_hull=(0, max_ehull),
                nsites=(1, max_nsites),
                fields=[
                    "material_id", "structure", "band_gap",
                    "energy_above_hull", "formation_energy_per_atom",
                    "total_magnetization", "efermi", "symmetry", "formula_pretty",
                ],
            )

        records = [self._doc_to_record(d) for d in docs]
        out = self.save_dir / "wide_bandgap.json"
        out.write_text(json.dumps(records, indent=2))
        print(f"[MP] {len(records)} wide-bandgap structures → {out}")
        return records

    def fetch_superconductors(self, max_ehull: float = 0.1) -> List[Dict[str, Any]]:
        with MPRester(self.api_key) as mpr:
            docs = mpr.materials.summary.search(
                energy_above_hull=(0, max_ehull),
                fields=[
                    "material_id", "structure", "band_gap",
                    "energy_above_hull", "formation_energy_per_atom",
                    "symmetry", "formula_pretty",
                ],
            )

        records = [self._doc_to_record(d) for d in docs]
        out = self.save_dir / "superconductors.json"
        out.write_text(json.dumps(records, indent=2))
        print(f"[MP] {len(records)} superconductor candidates → {out}")
        return records
