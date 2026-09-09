"""
E(3)-Equivariant GNN (EquiformerV2-style) using the e3nn library.

If you rotate all atoms by rotation R:
  - Scalar outputs (energy, bandgap) stay UNCHANGED  → invariance
  - Vector outputs (forces, dipole)  rotate by R     → equivariance

This is physically correct and cannot be achieved by standard GNNs.
"""

import torch
import torch.nn as nn
from torch_geometric.data import Data
from torch_geometric.nn import global_mean_pool

import e3nn
from e3nn import o3
from e3nn.nn import FullyConnectedNet
from e3nn.o3 import Irreps, Linear, SphericalHarmonics, TensorProduct


class EquivariantConvLayer(nn.Module):
    """
    Single equivariant message-passing layer.

    Messages are formed via tensor products of:
      - Node features (irreducible representations)
      - Spherical harmonics of edge direction vectors Y_l(r̂_ij)

    The radial network maps RBF-encoded distances to tensor-product weights,
    making the interaction distance-dependent while preserving equivariance.
    """

    def __init__(
        self,
        irreps_in: str,
        irreps_out: str,
        irreps_sh: str = "1x0e + 1x1o + 1x2e",
        radial_neurons: list = None,
        radial_bins: int = 64,
    ):
        super().__init__()
        radial_neurons = radial_neurons or [64, 64, 64]

        self.irreps_in  = Irreps(irreps_in)
        self.irreps_out = Irreps(irreps_out)
        self.irreps_sh  = Irreps(irreps_sh)

        self.sh = SphericalHarmonics(
            irreps_out=self.irreps_sh,
            normalize=True,
            normalization="component",
        )

        # Enumerate the valid Clebsch-Gordan paths (node feature) x (edge SH).
        # e3nn wants an explicit instruction list, one entry per path:
        #   (index_in1, index_in2, index_out, connection_mode, has_weight)
        # "uvu" preserves the input multiplicity, so a path from a `mul`-fold
        # input contributes `mul` copies of ir_out to an intermediate space;
        # linear_out then projects that space down to irreps_out.
        irreps_mid, instructions = [], []
        for i, (mul, ir_in) in enumerate(self.irreps_in):
            for j, (_, ir_edge) in enumerate(self.irreps_sh):
                for ir_out in ir_in * ir_edge:
                    if ir_out in self.irreps_out:
                        instructions.append((i, j, len(irreps_mid), "uvu", True))
                        irreps_mid.append((mul, ir_out))

        # TensorProduct requires irreps_out sorted by (l, p); re-index accordingly.
        irreps_mid, permutation, _ = Irreps(irreps_mid).sort()
        instructions = sorted(
            [(i1, i2, permutation[k], mode, w) for i1, i2, k, mode, w in instructions],
            key=lambda instr: instr[2],
        )
        self.irreps_mid = irreps_mid

        self.tp = TensorProduct(
            irreps_in1=self.irreps_in,
            irreps_in2=self.irreps_sh,
            irreps_out=irreps_mid,
            instructions=instructions,
            internal_weights=False,   # weights come from the radial network
            shared_weights=False,     # ...and are per-edge, not shared
        )

        self.radial_net = FullyConnectedNet(
            [radial_bins] + radial_neurons + [self.tp.weight_numel],
            act=torch.nn.SiLU(),
        )

        self.linear_out = Linear(irreps_mid, self.irreps_out)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_vec: torch.Tensor,
        edge_rbf: torch.Tensor,
    ) -> torch.Tensor:
        row, col = edge_index

        edge_sh = self.sh(edge_vec)
        tp_weights = self.radial_net(edge_rbf)
        messages = self.tp(x[row], edge_sh, tp_weights)

        agg = torch.zeros(x.shape[0], messages.shape[-1], device=x.device, dtype=x.dtype)
        agg.scatter_add_(0, col.unsqueeze(-1).expand_as(messages), messages)

        return self.linear_out(agg)


class EquivariantGNN(nn.Module):
    """
    Full E(3)-equivariant GNN for crystal property prediction.

    Irreps notation (e3nn convention):
      "64x0e"  → 64 scalar (even) features  (l=0, 1 component each)
      "32x1o"  → 32 vector (odd) features   (l=1, 3 components each)
      "16x2e"  → 16 rank-2 tensor features  (l=2, 5 components each)
    """

    def __init__(
        self,
        node_input_dim: int = 6,
        irreps_hidden: str = "64x0e + 32x1o + 16x2e",
        irreps_out: str = "128x0e",
        num_layers: int = 4,
        radial_bins: int = 64,
    ):
        super().__init__()
        self.irreps_hidden = Irreps(irreps_hidden)
        self.irreps_out = Irreps(irreps_out)

        scalar_count = self.irreps_hidden.count("0e")
        self.node_embedding = nn.Sequential(
            nn.Linear(node_input_dim, 64),
            nn.SiLU(),
            nn.Linear(64, scalar_count),
        )
        self.input_lift = Linear(f"{scalar_count}x0e", irreps_hidden)

        self.conv_layers = nn.ModuleList([
            EquivariantConvLayer(
                irreps_in=irreps_hidden,
                irreps_out=irreps_hidden,
                radial_bins=radial_bins,
            )
            for _ in range(num_layers)
        ])

        self.norms = nn.ModuleList([
            e3nn.nn.BatchNorm(Irreps(irreps_hidden))
            for _ in range(num_layers)
        ])

        self.readout = Linear(irreps_hidden, irreps_out)

    def forward(self, data: Data) -> torch.Tensor:
        """Returns (B, irreps_out.dim) — per-graph invariant embedding."""
        x, edge_index = data.x, data.edge_index
        edge_vec, edge_attr = data.edge_vec, data.edge_attr

        h = self.node_embedding(x)
        h = self.input_lift(h)

        for conv, norm in zip(self.conv_layers, self.norms):
            h_new = conv(h, edge_index, edge_vec, edge_attr)
            h = norm(h + h_new)

        h_inv = self.readout(h)
        return global_mean_pool(h_inv, data.batch)
