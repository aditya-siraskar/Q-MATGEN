"""
Phase 1 — Graph Construction
Converts JSON structure records to PyG graph .pt files.
Also runs Co-Kriging normalization on multi-fidelity bandgap data.

Run: python scripts/02_build_graphs.py
     python scripts/02_build_graphs.py --max-structures 5000     # bounded session
     python scripts/02_build_graphs.py --crystal-nn              # slow, accurate CN
"""

import sys
import json
import random
import shutil
import argparse
import numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
from tqdm import tqdm

from src.phase1_data.graph_builder import CrystalGraphBuilder
from src.phase1_data.cokriging import CoKrigingNormalizer
from src.utils.io_utils import structure_from_dict, save_graph


TRAIN_FRAC = 0.8
VAL_FRAC = 0.1


def load_all_records():
    records = []
    for src in ["data/raw/mp/wide_bandgap.json", "data/raw/jarvis/dft_3d_filtered.json"]:
        p = Path(src)
        if p.exists():
            recs = json.loads(p.read_text())
            records.extend(recs)
            print(f"[Graph] Loaded {len(recs)} records from {src}")
    return records


def dedupe(records):
    """
    Drop duplicate materials across sources.

    Materials Project and JARVIS both derive heavily from the ICSD, so the same
    compound appears in both under different IDs. Shuffling and slicing without
    deduplicating scatters those duplicates across train and test, which
    optimistically biases every reported metric with no visible symptom.

    Key is a cheap structural fingerprint (reduced formula, site count, lattice
    parameters) rather than a full StructureMatcher pass, which is O(n^2) and
    intractable at this scale.
    """
    seen, unique, dropped = set(), [], 0
    for rec in records:
        try:
            struct = structure_from_dict(rec["structure"])
            latt = struct.lattice
            key = (
                struct.composition.reduced_formula,
                len(struct),
                round(latt.a, 2), round(latt.b, 2), round(latt.c, 2),
                round(latt.alpha, 1), round(latt.beta, 1), round(latt.gamma, 1),
            )
        except Exception:
            dropped += 1
            continue
        if key in seen:
            dropped += 1
            continue
        seen.add(key)
        unique.append(rec)

    print(f"[Graph] Deduplicated: {len(unique)} unique, {dropped} duplicates/unparseable dropped")
    return unique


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
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-structures", type=int, default=None,
                    help="cap the number of structures (use on bounded sessions; "
                         "graph building is the slowest CPU stage)")
    ap.add_argument("--cutoff", type=float, default=6.0)
    ap.add_argument("--rbf-bins", type=int, default=64)
    ap.add_argument("--crystal-nn", action="store_true",
                    help="use pymatgen CrystalNN for coordination numbers "
                         "(accurate but seconds per structure; the default reads "
                         "coordination off the neighbour list for free)")
    ap.add_argument("--no-dedupe", action="store_true",
                    help="skip cross-source deduplication (not recommended: "
                         "MP and JARVIS overlap, causing train/test leakage)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    print("=" * 60)
    print("Phase 1: Building crystal graphs")
    print("=" * 60)

    records = load_all_records()
    if not records:
        print("ERROR: No data found. Run scripts/01_fetch_data.py first.")
        sys.exit(1)

    if not args.no_dedupe:
        records = dedupe(records)

    # Subsample BEFORE the expensive graph build, and before splitting, so the
    # train/val/test proportions still hold on the reduced set.
    if args.max_structures and len(records) > args.max_structures:
        random.seed(args.seed)
        records = random.sample(records, args.max_structures)
        print(f"[Graph] Subsampled to {len(records)} structures")

    print(f"\n[CoKriging] Fitting multi-fidelity normalization...")
    ck = run_cokriging(records)
    if ck is not None:
        print("[CoKriging] NOTE: the fitted model is not yet applied to labels; "
              "bandgaps below use the raw source values.")

    builder = CrystalGraphBuilder(
        cutoff=args.cutoff,
        rbf_bins=args.rbf_bins,
        use_crystal_nn=args.crystal_nn,
    )
    print(f"[Graph] Coordination source: "
          f"{'CrystalNN (slow)' if args.crystal_nn else 'neighbour list (fast)'}")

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
                # WARNING: this is a placeholder, not a coherence prediction.
                # t2_proxy is a deterministic function of band_gap, so any model
                # trained on it is learning the bandgap a second time. Replace
                # with a real descriptor (nuclear-spin-free isotopic abundance
                # weighted by hyperfine tensors) before claiming T2 results.
                "t2_proxy":          min(1.0, max(0.0, bandgap / 10.0)),
            }

            graphs.append(builder.build(struct, labels))
        except Exception:
            skipped += 1
            continue

    print(f"\n[Graph] Built {len(graphs)} graphs, skipped {skipped}")
    if not graphs:
        print("ERROR: no graphs built.")
        sys.exit(1)

    # Train / val / test split
    random.seed(args.seed)
    random.shuffle(graphs)
    n = len(graphs)
    n_train = int(n * TRAIN_FRAC)
    n_val = int(n * VAL_FRAC)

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
