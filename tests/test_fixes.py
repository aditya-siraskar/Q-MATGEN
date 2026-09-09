"""
Regression tests for the blocking defects fixed in the Q-MatGen pipeline.

Each test pins one bug that previously prevented the pipeline from running.
Deliberately dependency-light: torch, e3nn and torch_geometric only, no
pymatgen, so this runs anywhere the models themselves run.

    python tests/test_fixes.py      # standalone
    pytest tests/test_fixes.py      # or under pytest
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader

CUTOFF, RBF_BINS = 6.0, 64
RBF_CENTERS = torch.linspace(0.5, CUTOFF, RBF_BINS)
RBF_WIDTH = 2.0 * (CUTOFF - 0.5) / RBF_BINS


def _make_graph(n_atoms: int, labelled: bool = True) -> Data:
    """A graph with the same field set CrystalGraphBuilder produces."""
    pos = torch.randn(n_atoms, 3) * 2.0
    dist = torch.cdist(pos, pos)
    mask = (dist < CUTOFF) & (dist > 1e-6)
    edge_index = mask.nonzero().t()
    edge_vec = pos[edge_index[1]] - pos[edge_index[0]]
    edge_attr = torch.exp(
        -((edge_vec.norm(dim=-1, keepdim=True) - RBF_CENTERS) ** 2) / RBF_WIDTH ** 2
    )
    return Data(
        x=torch.rand(n_atoms, 6),
        edge_index=edge_index,
        edge_vec=edge_vec,
        edge_attr=edge_attr,
        u=torch.rand(1, 6),                       # (1, 6) -> collates to (B, 6)
        y=torch.rand(1, 4),                       # (1, 4) -> collates to (B, 4)
        labeled=torch.tensor(labelled),
        frac_coords=torch.rand(n_atoms, 3),
        atom_types=torch.randint(1, 90, (n_atoms,)),
        num_atoms=n_atoms,
    )


def test_gnn_is_e3_invariant():
    """
    EquivariantConvLayer was built with instructions="uvu", a string, where
    e3nn's TensorProduct requires a list of (i1, i2, i_out, mode, has_weight)
    tuples. The model raised TypeError at construction.

    Beyond constructing, the layer must be genuinely E(3)-invariant.
    """
    from e3nn import o3
    from src.phase2_model.equivariant_gnn import EquivariantGNN

    torch.manual_seed(0)
    graph = _make_graph(12)
    model = EquivariantGNN(node_input_dim=6, num_layers=2).eval()

    def embed(edge_vec):
        data = Data(x=graph.x, edge_index=graph.edge_index, edge_vec=edge_vec,
                    edge_attr=graph.edge_attr,
                    batch=torch.zeros(graph.x.shape[0], dtype=torch.long))
        with torch.no_grad():
            return model(data)

    reference = embed(graph.edge_vec)
    rotated = embed(graph.edge_vec @ o3.rand_matrix().T)
    inverted = embed(graph.edge_vec @ (-torch.eye(3)).T)

    assert reference.shape == (1, 128), f"unexpected shape {reference.shape}"
    assert torch.allclose(reference, rotated, atol=1e-4), "not rotation invariant"
    assert torch.allclose(reference, inverted, atol=1e-4), "not parity invariant"


def test_masked_loss_accepts_per_graph_mask():
    """
    l_mse multiplied a (B, T) loss by a (B,) mask. Broadcasting aligns trailing
    axes, so this raised RuntimeError unless B == T == 2 -- i.e. training could
    never complete a step at the configured batch_size of 32.
    """
    from src.phase2_model.physics_loss import PhysicsInformedLoss, LossWeights

    torch.manual_seed(0)
    batch_size = 32
    loss_fn = PhysicsInformedLoss(weights=LossWeights())
    keys = ["band_gap", "e_hull", "formation_energy", "t2_proxy"]
    preds = {k: torch.rand(batch_size) for k in keys}
    targets = {k: torch.rand(batch_size) for k in keys}

    partial = torch.arange(batch_size) % 3 == 0
    for mask in (partial, None, torch.zeros(batch_size, dtype=torch.bool)):
        out = loss_fn(preds, targets, mask)
        assert torch.isfinite(out["loss_total"]), f"non-finite loss for mask={mask}"

    # Nothing labelled must contribute zero regression loss, not NaN.
    empty = loss_fn(preds, targets, torch.zeros(batch_size, dtype=torch.bool))
    assert float(empty["loss_mse"]) == 0.0, "empty mask should give zero MSE"


def test_diffusion_training_step():
    """
    CrystalDiffusion.p_losses was never called by any script: no diffusion
    trainer existed, so 04_run_diffusion.py always sampled random weights.
    Training also needs frac_coords / atom_types / u on each graph.
    """
    from src.phase3_generation.diffusion import CrystalDiffusion

    torch.manual_seed(0)
    graphs = [_make_graph(int(torch.randint(3, 9, (1,)))) for _ in range(8)]
    batch = next(iter(DataLoader(graphs, batch_size=8)))
    assert batch.batch is not None, "PyG could not infer the batch vector"
    assert batch.u.view(-1, 6).shape == (8, 6), "lattice did not collate to (B, 6)"
    assert batch.y.shape == (8, 4), "targets did not collate to (B, 4)"

    model = CrystalDiffusion(num_timesteps=100)
    losses = model.p_losses(batch.frac_coords, batch.atom_types,
                            batch.u.view(-1, 6), batch.batch)
    losses["loss_total"].backward()

    assert torch.isfinite(losses["loss_total"]), "non-finite diffusion loss"
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads, "backward produced no gradients"


def test_guided_sampling_runs_under_no_grad():
    """
    sample_ddim is decorated @torch.no_grad(), so the guidance block recorded no
    autograd graph and torch.autograd.grad raised "does not require grad".
    Guided generation was unreachable.
    """
    from src.phase3_generation.diffusion import CrystalDiffusion
    from src.phase3_generation.schrodinger_loss import SchroedingerGuidance

    torch.manual_seed(0)
    graphs = [_make_graph(int(torch.randint(3, 9, (1,)))) for _ in range(4)]
    batch = next(iter(DataLoader(graphs, batch_size=4)))

    model = CrystalDiffusion(num_timesteps=100)
    coords, lattice = model.sample_ddim(
        atom_types=batch.atom_types,
        lattice_init=torch.rand(4, 6),
        batch=batch.batch,
        ddim_steps=5,
        guidance_fn=SchroedingerGuidance(weight=1.0, device="cpu"),
        guidance_scale=3.0,
    )

    assert coords.shape == (batch.frac_coords.shape[0], 3)
    assert lattice.shape == (4, 6)
    assert torch.isfinite(coords).all() and torch.isfinite(lattice).all()
    # Wrapping happens once, at the end of sampling.
    assert coords.min() >= 0.0 and coords.max() < 1.0, "coords not in [0, 1)"


def test_correlation_guards_against_constant_input():
    """
    07_validate_dft.py fell back to a constant prediction for every material.
    np.corrcoef on a zero-variance vector returns NaN, so the reported
    correlation KPI was meaningless rather than absent.
    """
    import unittest

    import numpy as np
    try:
        from src.phase6_validation.metrics import KPITracker
    except ImportError as exc:      # metrics pulls in pymatgen
        raise unittest.SkipTest(f"requires pymatgen: {exc}")

    tracker = KPITracker()
    assert np.isnan(tracker.compute_correlation(np.full(5, 3.5), np.arange(5.0)))
    assert np.isnan(tracker.compute_correlation(np.array([1.0]), np.array([2.0])))
    assert abs(tracker.compute_correlation(np.arange(5.0), np.arange(5.0)) - 1.0) < 1e-9


if __name__ == "__main__":
    import unittest

    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failures = skipped = 0
    for test in tests:
        try:
            test()
            print(f"PASS  {test.__name__}")
        except unittest.SkipTest as exc:
            skipped += 1
            print(f"SKIP  {test.__name__}: {exc}")
        except Exception as exc:                              # noqa: BLE001
            failures += 1
            print(f"FAIL  {test.__name__}: {type(exc).__name__}: {exc}")
    passed = len(tests) - failures - skipped
    print(f"\n{passed} passed, {skipped} skipped, {failures} failed")
    sys.exit(1 if failures else 0)
