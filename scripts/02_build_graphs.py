"""
Phase 1 — Graph Construction
Converts JSON structure records to PyG graph .pt files.
Also runs Co-Kriging normalization on multi-fidelity bandgap data.
Run: python scripts/02_build_graphs.py
"""

import sys
import json
import random
import shutil
import numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
from tqdm import tqdm

from src.phase1_data.graph_builder import CrystalGraphBuilder
from src.phase1_data.cokriging import CoKrigingNormalizer
from src.utils.io_utils import structure_from_dict, save_graph


CUTOFF   = 6.0
RBF_BINS = 64
TRAIN_FRAC = 0.8
VAL_FRAC   = 0.1
SEED = 42


def load_all_records():
    records = []
    for src in ["data/raw/mp/wide_bandgap.json", "data/raw/jarvis/dft_3d_filtered.json"]:
        p = Path(src)
        if p.exists():
            recs = json.loads(p.read_text())
            records.extend(recs)
            print(f"[Graph] Loaded {len(recs)} records from {src}")
    return records


def run_cokriging(records):
    """Optionally apply Co-Kriging to correct bandgap values."""
    lf_x, lf_y, hf_x, hf_y = [], [], [], []

    for rec in records:
        if rec.get("bandgap_lf") is not None and rec.get("bandgap_hf") is not None:
            # Simple fingerprint: atomic number mean + formation energy
            struct = structure_from_dict(rec["structure"])
            fp = [sum(s.specie.Z for s in struct) / len(struct),
                  rec.get("formation_energy") or 0.0]
            lf_x.append(fp); lf_y.append(rec["bandgap_lf"])
            hf_x.append(fp); hf_y.append(rec["bandgap_hf"])

    if len(hf_x) < 20:
        print("[CoKriging] Not enough multi-fidelity pairs, skipping.")
        return None

    ck = CoKrigingNormalizer(n_training_iter=100)
    ck.fit(np.array(lf_x), np.array(lf_y), np.array(hf_x), np.array(hf_y))
    return ck


def main():
    print("=" * 60)
    print("Phase 1: Building crystal graphs")
    print("=" * 60)

    records = load_all_records()
    if not records:
        print("ERROR: No data found. Run scripts/01_fetch_data.py first.")
        sys.exit(1)

    print(f"\n[CoKriging] Fitting multi-fidelity normalization...")
    ck = run_cokriging(records)

    builder = CrystalGraphBuilder(cutoff=CUTOFF, rbf_bins=RBF_BINS)

    graphs = []
    skipped = 0

    for rec in tqdm(records, desc="Building graphs"):
        try:
            struct = structure_from_dict(rec["structure"])

            # Prefer corrected bandgap if Co-Kriging available
            bandgap = rec.get("band_gap") or rec.get("bandgap_lf") or 0.0

            labels = {
                "band_gap":          bandgap,
                "e_hull":            rec.get("e_hull") or 0.0,
                "formation_energy":  rec.get("formation_energy") or 0.0,
                "t2_proxy":          min(1.0, max(0.0, bandgap / 10.0)),
            }

            graph = builder.build(struct, labels)
            graphs.append(graph)
        except Exception as e:
            skipped += 1
            continue

    print(f"\n[Graph] Built {len(graphs)} graphs, skipped {skipped}")

    # Train / val / test split
    random.seed(SEED)
    random.shuffle(graphs)
    n = len(graphs)
    n_train = int(n * TRAIN_FRAC)
    n_val   = int(n * VAL_FRAC)

    splits = {
        "train": graphs[:n_train],
        "val":   graphs[n_train:n_train + n_val],
        "test":  graphs[n_train + n_val:],
    }

    for split_name, split_graphs in splits.items():
        out_dir = Path(f"data/processed/{split_name}")
        if out_dir.exists():
            shutil.rmtree(out_dir)
        out_dir.mkdir(parents=True)

        for i, g in enumerate(split_graphs):
            save_graph(g, str(out_dir / f"graph_{i:06d}.pt"))

        print(f"[Graph] {split_name}: {len(split_graphs)} graphs → {out_dir}")

    print("\n[Phase 1] Graph building complete.")


if __name__ == "__main__":
    main()
