"""
Periodic Boundary Condition (PBC) handler.

Ensures the GNN sees an infinite crystal by creating ghost atoms in
neighboring unit cells, not just the central cell.
"""

import torch
import numpy as np
from pymatgen.core import Structure
from typing import Tuple


class PBCHandler:
    """
    Expands a crystal unit cell by applying periodic images within
    a given cutoff radius.
    """

    def __init__(self, cutoff_radius: float = 6.0):
        self.cutoff_radius = cutoff_radius

    def get_neighbors_with_images(
        self,
        structure: Structure,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Returns all neighbor pairs within cutoff, including periodic images.

        Returns:
            edge_index    : (2, E) — source and destination atom indices
            edge_vectors  : (E, 3) — displacement vectors r_ij (Å)
            edge_distances: (E,)   — scalar distances |r_ij|
        """
        all_neighbors = structure.get_all_neighbors(
            r=self.cutoff_radius,
            include_index=True,
            include_image=True,
        )

        src_indices, dst_indices = [], []
        edge_vectors_list = []

        for i, neighbors in enumerate(all_neighbors):
            for neighbor in neighbors:
                j = neighbor.index
                r_ij = neighbor.coords - structure[i].coords
                src_indices.append(i)
                dst_indices.append(j)
                edge_vectors_list.append(r_ij)

        edge_index = torch.tensor([src_indices, dst_indices], dtype=torch.long)
        edge_vectors = torch.tensor(np.array(edge_vectors_list), dtype=torch.float32)
        edge_distances = torch.norm(edge_vectors, dim=-1)

        return edge_index, edge_vectors, edge_distances

    def compute_lattice_embedding(self, structure: Structure) -> torch.Tensor:
        """
        Encode lattice parameters as a 6D vector [a, b, c, α, β, γ],
        normalized so lengths ∈ [0,1] (÷20 Å) and angles ∈ [0,1] (÷180°).
        """
        lattice = structure.lattice
        params = torch.tensor(
            [lattice.a, lattice.b, lattice.c,
             lattice.alpha, lattice.beta, lattice.gamma],
            dtype=torch.float32,
        )
        params[:3] /= 20.0
        params[3:] /= 180.0
        return params
