"""
I/O utilities: loading JSON records, CIF files, and saving/loading PyG graphs.
"""

import json
import torch
from pathlib import Path
from typing import Any, Dict, List

from pymatgen.core import Structure


def load_json_records(path: str) -> List[Dict[str, Any]]:
    return json.loads(Path(path).read_text())


def structure_from_dict(d: dict) -> Structure:
    return Structure.from_dict(d)


def save_graph(data, path: str) -> None:
    torch.save(data, path)


def load_graph(path: str):
    return torch.load(path, weights_only=False)


def load_all_graphs(directory: str) -> List:
    return [load_graph(p) for p in sorted(Path(directory).glob("*.pt"))]
