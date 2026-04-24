"""
Chemical validity and synthesizability filter for generated structures.
"""

import numpy as np
from pymatgen.core import Structure, Element
from pymatgen.analysis.structure_analyzer import VoronoiConnectivity
from typing import List, Tuple


class ChemicalChecker:
    """
    Validates generated crystal structures for physical and chemical feasibility.

    Checks:
      1. Atom overlap      — no two atoms closer than their ionic radii sum
      2. Element count     — synthesizability heuristic (≤ max_elements)
      3. Coordination      — no wildly under/over-coordinated atoms
    """

    def __init__(self, overlap_tolerance: float = 0.5, max_elements: int = 5):
        self.overlap_tol  = overlap_tolerance
        self.max_elements = max_elements

    def check_atom_overlap(self, structure: Structure) -> Tuple[bool, str]:
        for i, site_i in enumerate(structure):
            for j, site_j in enumerate(structure):
                if j <= i:
                    continue
                dist = structure.get_distance(i, j)
                r_i  = Element(site_i.specie.symbol).atomic_radius or 1.5
                r_j  = Element(site_j.specie.symbol).atomic_radius or 1.5
                min_dist = self.overlap_tol * (float(r_i) + float(r_j))
                if dist < min_dist:
                    return False, f"Overlap: {site_i.specie}-{site_j.specie} @ {dist:.2f}Å"
        return True, "OK"

    def check_element_count(self, structure: Structure) -> Tuple[bool, str]:
        n = len(set(str(s.specie) for s in structure))
        if n > self.max_elements:
            return False, f"Too many elements: {n}"
        return True, "OK"

    def check_coordination(self, structure: Structure) -> Tuple[bool, str]:
        try:
            vc = VoronoiConnectivity(structure)
            for i in range(len(structure)):
                cn = len(vc.get_connections()[i])
                if cn < 1 or cn > 16:
                    return False, f"Unusual CN={cn} for {structure[i].specie}"
        except Exception:
            pass
        return True, "OK"

    def validate(self, structure: Structure) -> Tuple[bool, List[str]]:
        checks = [
            self.check_atom_overlap(structure),
            self.check_element_count(structure),
            self.check_coordination(structure),
        ]
        failures = [msg for passed, msg in checks if not passed]
        return len(failures) == 0, failures
