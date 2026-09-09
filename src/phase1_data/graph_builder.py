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

    # Per-feature divisors for the 6 node features
    # [Z, electronegativity, atomic_radius, group, period, coordination_number].
    # Raw Z reaches 89 while electronegativity is O(1), so feeding the vector
    # unnormalised into nn.Linear lets Z dominate the input gradient by an order
    # of magnitude. These are fixed physical ranges, so no train-set statistics
    # are needed and there is no leakage risk.
    FEATURE_SCALE = torch.tensor([100.0, 4.0, 3.0, 18.0, 7.0, 12.0])

    def __init__(
        self,
        cutoff: float = 6.0,
        rbf_bins: int = 64,
        use_crystal_nn: bool = False,
        normalize_features: bool = True,
    ):
        """
        Args:
            use_crystal_nn: if True, use pymatgen CrystalNN for coordination
                numbers. CrystalNN re-runs a full local-environment analysis per
                site, which dominates graph-building cost (order seconds per
                structure) and makes large datasets infeasible inside a bounded
                session. When False, coordination is read off the neighbour list
                that has already been computed — effectively free.
            normalize_features: divide node features by FEATURE_SCALE.
        """
        self.cutoff = cutoff
        self.rbf_bins = rbf_bins
        self.use_crystal_nn = use_crystal_nn
        self.normalize_features = normalize_features
        self.pbc = PBCHandler(cutoff_radius=cutoff)
        self.cnn = CrystalNN() if use_crystal_nn else None

        self.rbf_centers = torch.linspace(0.5, cutoff, rbf_bins)
        # Width set to ~2x the centre spacing so the basis is a smooth partition
        # of unity. Using width == spacing made each basis function a near-spike
        # (neighbouring functions overlapping at only e^-1), which turns the
        # radial channel into a soft one-hot histogram and makes d(pred)/d(dist)
        # unnecessarily noisy.
        self.rbf_width = 2.0 * (cutoff - 0.5) / rbf_bins

    def _node_features(
        self,
        structure: Structure,
        coordination: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        features = []
        for i, site in enumerate(structure):
            elem = site.specie.symbol
            f = ATOMIC_FEATURES.get(elem, [0.0] * 5)
            if self.use_crystal_nn:
                try:
                    cn = float(self.cnn.get_cn(structure, i))
                except Exception:
                    cn = 0.0
            else:
                cn = float(coordination[i]) if coordination is not None else 0.0
            features.append(f + [cn])

        x = torch.tensor(features, dtype=torch.float32)
        if self.normalize_features:
            x = x / self.FEATURE_SCALE
        return x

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
        # Neighbours first: the coordination number falls out of the edge list
        # for free when CrystalNN is disabled.
        edge_index, edge_vectors, edge_distances = \
            self.pbc.get_neighbors_with_images(structure)
        coordination = torch.bincount(edge_index[0], minlength=len(structure))

        x = self._node_features(structure, coordination=coordination)
        edge_attr = self._rbf_expansion(edge_distances)
        u = self.pbc.compute_lattice_embedding(structure).unsqueeze(0)   # (1, 6)

        # Generative targets for Phase 3. The GNN ignores these, but the
        # diffusion model trains directly on fractional coordinates, integer
        # atom types and the normalised lattice, none of which are recoverable
        # from the graph features alone.
        frac_coords = torch.tensor(structure.frac_coords, dtype=torch.float32)
        atom_types = torch.tensor(
            [site.specie.Z for site in structure], dtype=torch.long
        ).clamp(1, 89)   # embedding has n_atom_types=89, index 0 is padding

        if labels:
            # Shape (1, 4), not (4,): PyG concatenates along dim 0, so a flat
            # (4,) target collates to (B*4,) and downstream `batch.y[:, 0]`
            # indexing raises. Keeping a leading graph axis collates to (B, 4).
            y = torch.tensor(
                [[labels.get(k, 0.0) for k in
                  ["band_gap", "e_hull", "formation_energy", "t2_proxy"]]],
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
            frac_coords=frac_coords,
            atom_types=atom_types,
            formula=structure.formula,
            num_atoms=len(structure),
        )
