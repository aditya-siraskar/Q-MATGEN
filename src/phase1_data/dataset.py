"""
PyTorch Geometric dataset for pre-built crystal graphs.

Graphs are pre-built by scripts/02_build_graphs.py and saved as
individual .pt files. This class loads them lazily.
"""

import os
from pathlib import Path
from typing import Callable, List, Optional

import torch
from torch_geometric.data import Data, Dataset


class CrystalDataset(Dataset):
    """
    Loads pre-built PyG crystal graphs from a directory of .pt files.
    Each file contains one Data object produced by CrystalGraphBuilder.
    """

    def __init__(
        self,
        root: str,
        transform: Optional[Callable] = None,
        label_fraction: float = 1.0,
        seed: int = 42,
    ):
        self.root_path = Path(root)
        self.label_fraction = label_fraction
        self.seed = seed

        self._files: List[Path] = sorted(self.root_path.glob("*.pt"))
        if not self._files:
            raise FileNotFoundError(
                f"No .pt graph files found in {root}. "
                "Run scripts/02_build_graphs.py first."
            )

        # Mask labels for semi-supervised training
        if label_fraction < 1.0:
            rng = torch.Generator().manual_seed(seed)
            n = len(self._files)
            perm = torch.randperm(n, generator=rng)
            n_labeled = int(n * label_fraction)
            self._labeled_mask = torch.zeros(n, dtype=torch.bool)
            self._labeled_mask[perm[:n_labeled]] = True
        else:
            self._labeled_mask = None

        super().__init__(root=root, transform=transform)

    @property
    def raw_file_names(self):
        return []

    @property
    def processed_file_names(self):
        return [f.name for f in self._files]

    def len(self) -> int:
        return len(self._files)

    def get(self, idx: int) -> Data:
        data = torch.load(self._files[idx], weights_only=False)

        # Attach label mask for semi-supervised loss
        if self._labeled_mask is not None:
            data.labeled = self._labeled_mask[idx]
        else:
            data.labeled = torch.tensor(True)

        return data
