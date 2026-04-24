"""
Crystal structure → PyTorch Geometric graph.

Node features  : atomic_number, electronegativity, atomic_radius, group, period, coordination_number
Edge features  : RBF-expanded distance, displacement vector r_ij
Global features: lattice parameters [a, b, c, α, β, γ]
"""

import torch
import numpy as np
from torch_geometric.data import Data
from pymatgen.core import Structure, Element
from pymatgen.analysis.local_env import CrystalNN
from typing import Dict, List, Optional

from .pbc_handler import PBCHandler


ATOMIC_FEATURES: Dict[str, List] = {
    elem.symbol: [
        float(elem.Z),
        float(elem.X) if elem.X else 0.0,
        float(elem.atomic_radius.real) if elem.atomic_radius else 1.5,
        float(elem.group) if elem.group else 0.0,
        float(elem.row),
    ]
    for elem in Element
}


class CrystalGraphBuilder:
    """
    Converts pymatgen Structure objects into PyG Data graphs
    suitable for the equivariant GNN.
    """

    def __init__(self, cutoff: float = 6.0, rbf_bins: int = 64):
        self.cutoff = cutoff
        self.rbf_bins = rbf_bins
        self.pbc = PBCHandler(cutoff_radius=cutoff)
        self.cnn = CrystalNN()

        self.rbf_centers = torch.linspace(0.5, cutoff, rbf_bins)
        self.rbf_width = (cutoff - 0.5) / rbf_bins

    def _node_features(self, structure: Structure) -> torch.Tensor:
        features = []
        for i, site in enumerate(structure):
            elem = site.specie.symbol
            f = ATOMIC_FEATURES.get(elem, [0.0] * 5)
            try:
                cn = float(self.cnn.get_cn(structure, i))
            except Exception:
                cn = 0.0
            features.append(f + [cn])
        return torch.tensor(features, dtype=torch.float32)

    def _rbf_expansion(self, distances: torch.Tensor) -> torch.Tensor:
        """Gaussian RBF expansion: d ∈ ℝ → e ∈ ℝ^K."""
        centers = self.rbf_centers.to(distances.device)
        diff = distances.unsqueeze(-1) - centers.unsqueeze(0)
        return torch.exp(-(diff ** 2) / (self.rbf_width ** 2))

    def build(
        self,
        structure: Structure,
        labels: Optional[Dict[str, float]] = None,
    ) -> Data:
        """
        Convert a pymatgen Structure to a PyG Data object.

        Args:
            structure: pymatgen Structure
            labels   : target properties, e.g. {"band_gap": 5.4, "e_hull": 0.02}

        Returns:
            PyG Data with x, edge_index, edge_attr, edge_vec, u, y
        """
        x = self._node_features(structure)
        edge_index, edge_vectors, edge_distances = \
            self.pbc.get_neighbors_with_images(structure)
        edge_attr = self._rbf_expansion(edge_distances)
        u = self.pbc.compute_lattice_embedding(structure)

        if labels:
            y = torch.tensor(
                [labels.get(k, 0.0) for k in
                 ["band_gap", "e_hull", "formation_energy", "t2_proxy"]],
                dtype=torch.float32,
            )
        else:
            y = None

        return Data(
            x=x,
            edge_index=edge_index,
            edge_attr=edge_attr,
            edge_vec=edge_vectors,
            u=u,
            y=y,
            formula=structure.formula,
            num_atoms=len(structure),
        )
