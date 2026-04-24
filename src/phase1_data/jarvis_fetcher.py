"""
JARVIS-DFT database fetcher.
Provides low-fidelity OptB88vdW and high-fidelity HSE06 bandgap data
for multi-fidelity Co-Kriging normalization.
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from jarvis.db.figshare import data as jarvis_data
from jarvis.core.atoms import Atoms as JarvisAtoms
from pymatgen.core import Structure


class JARVISFetcher:
    """
    Downloads and caches the JARVIS-DFT 3D dataset.
    Each entry has both OptB88vdW (fast) and HSE06 (expensive) bandgaps,
    making it ideal as low-fidelity / high-fidelity training pairs.
    """

    PROPERTY_MAP = {
        "optb88vdw_bandgap": "bandgap_lf",       # low-fidelity OptB88vdW
        "mbj_bandgap": "bandgap_hf",              # high-fidelity mBJ
        "formation_energy_peratom": "formation_energy",
        "ehull": "e_hull",
    }

    def __init__(self, save_dir: str = "data/raw/jarvis"):
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self._cache: Optional[List[Dict]] = None

    def _load_dataset(self) -> List[Dict]:
        if self._cache is None:
            print("[JARVIS] Downloading dft_3d dataset (first run only)...")
            self._cache = jarvis_data("dft_3d")
            print(f"[JARVIS] Loaded {len(self._cache)} entries.")
        return self._cache

    def _entry_to_record(self, entry: Dict) -> Optional[Dict[str, Any]]:
        try:
            atoms = JarvisAtoms.from_dict(entry["atoms"])
            structure = Structure(
                lattice=atoms.lattice_mat,
                species=atoms.elements,
                coords=atoms.frac_coords,
                coords_are_cartesian=False,
            )
        except Exception:
            return None

        record = {
            "jid": entry.get("jid", ""),
            "formula": entry.get("formula", ""),
            "structure": structure.as_dict(),
            "source": "jarvis_dft",
        }

        for jarvis_key, our_key in self.PROPERTY_MAP.items():
            val = entry.get(jarvis_key, "na")
            record[our_key] = float(val) if val != "na" else None

        # Mark fidelity: entries with both LF and HF bandgaps are most useful
        has_lf = record.get("bandgap_lf") is not None
        has_hf = record.get("bandgap_hf") is not None
        record["fidelity"] = "high" if has_hf else ("low" if has_lf else "unlabeled")

        return record

    def fetch(
        self,
        max_samples: int = 50_000,
        min_bandgap: Optional[float] = None,
        max_ehull: Optional[float] = 0.3,
    ) -> List[Dict[str, Any]]:
        """
        Fetch and filter JARVIS-DFT entries.

        Returns records with both low- and high-fidelity bandgap labels
        where available — used by the Co-Kriging layer in Phase 1.
        """
        raw = self._load_dataset()
        records = []

        for entry in raw:
            rec = self._entry_to_record(entry)
            if rec is None:
                continue

            if max_ehull is not None and rec.get("e_hull") is not None:
                if rec["e_hull"] > max_ehull:
                    continue

            if min_bandgap is not None and rec.get("bandgap_lf") is not None:
                if rec["bandgap_lf"] < min_bandgap:
                    continue

            records.append(rec)
            if len(records) >= max_samples:
                break

        out = self.save_dir / "dft_3d_filtered.json"
        out.write_text(json.dumps(records, indent=2))
        print(f"[JARVIS] {len(records)} entries → {out}")
        return records
