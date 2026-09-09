# Q-MatGen: Quantum Material Generation via Physics-Guided Equivariant GNNs and Diffusion

> AI-driven discovery of novel quantum materials — qubit hosts, superconductors, and topological insulators — using a fully automated 7-phase pipeline from raw database ingestion to DFT validation.

---

## Overview

Q-MatGen combines **E(3)-equivariant graph neural networks**, **physics-guided diffusion**, and **human-in-the-loop active learning** to propose and screen candidate quantum materials at scale. Instead of exhaustive experimental or brute-force DFT searches, the pipeline learns symmetry-preserving representations of crystal structures, generates novel candidates conditioned on quantum-relevant properties, and validates the most promising ones with Quantum ESPRESSO.

```
Materials Project + JARVIS
         │
         ▼
  Phase 1 ─ Data Ingestion (MP + JARVIS, co-kriging fusion)
         │
         ▼
  Phase 2 ─ Equivariant GNN Training (e3nn, multi-task property heads)
         │
         ▼
  Phase 3 ─ Structure Generation (VAE + DDPM diffusion, Schrödinger guidance)
         │
         ▼
  Phase 4 ─ Active Learning Loop (MC Dropout uncertainty, Bayesian optimisation)
         │
         ▼
  Phase 5 ─ XAI Heatmaps + UMAP (Captum Integrated Gradients, 3-D visualisation)
         │
         ▼
  Phase 6 ─ DFT Validation (Quantum ESPRESSO, band structure, phonons)
         │
         ▼
       Novel Quantum Material Candidates
```

---

## Key Technical Highlights

| Component | Choice | Why |
|---|---|---|
| GNN backbone | E(3)-equivariant (e3nn) | Physical symmetry — rotation/reflection invariance built in |
| Data fusion | Co-Kriging (MP + JARVIS) | Multi-fidelity interpolation across databases |
| Generation | VAE + DDPM diffusion | Latent-space sampling + iterative denoising |
| Diffusion guidance | Schrödinger / tight-binding loss | Steers generation toward physically plausible electronic structure |
| Uncertainty | MC Dropout | Cheap, calibrated uncertainty for active learning selection |
| XAI | Captum Graph Integrated Gradients | Attribution at the atom/bond level |
| Experiment tracking | Weights & Biases (wandb) | Full run logging, hyperparameter sweeps |
| DFT | Quantum ESPRESSO (via Jinja2 templates) | Open-source plane-wave DFT |

---

## Project Structure

```
Q-MATGEN/
├── configs/                  # Hydra/OmegaConf YAML configs
│   ├── data.yaml
│   ├── model.yaml
│   ├── training.yaml
│   ├── generation.yaml
│   └── dft.yaml
├── scripts/                  # Pipeline entry points (run in order)
│   ├── 01_fetch_data.py      # Phase 1 — data ingestion
│   ├── 02_build_graphs.py    # Phase 2 — crystal graph construction
│   ├── 03_train_gnn.py       # Phase 2 — equivariant GNN training
│   ├── 04_run_diffusion.py   # Phase 3 — structure generation
│   ├── 05_active_learning.py # Phase 4 — HITL active learning
│   ├── 06_explain_xai.py     # Phase 5 — XAI heatmaps + UMAP
│   └── 07_validate_dft.py    # Phase 6 — Quantum ESPRESSO DFT
├── src/
│   ├── phase1_data/          # mp_fetcher, jarvis_fetcher, cokriging, graph_builder
│   ├── phase2_model/         # equivariant_gnn, physics_loss, property_head, trainer
│   ├── phase3_generation/    # vae, diffusion, schrodinger_loss, chemical_checker
│   ├── phase4_active_learning/ # active_loop, uncertainty, bayesian_opt
│   ├── phase5_xai/           # integrated_gradients, visualizer
│   ├── phase6_validation/    # qe_runner, band_structure, phonon_analysis, metrics
│   └── utils/                # io_utils, wandb_logger
├── data/
│   ├── raw/                  # Downloaded MP + JARVIS structures
│   ├── processed/            # Graph datasets
│   └── generated/            # Diffusion-generated candidates
├── outputs/
│   ├── checkpoints/          # Saved model weights
│   ├── generated_structures/ # CIF / POSCAR outputs
│   ├── plots/                # XAI heatmaps, UMAP embeddings
│   └── reports/              # DFT validation summaries
├── dft_jobs/                 # Quantum ESPRESSO input/output files
├── notebooks/                # Exploration and analysis notebooks
├── environment.yml           # Conda environment spec
├── setup.sh                  # One-command environment setup
└── pyproject.toml
```

---

## Requirements

- Linux (tested) / macOS
- NVIDIA GPU with CUDA 12.1 (recommended; CPU fallback possible but slow)
- [Miniconda](https://docs.anaconda.com/miniconda/) or Anaconda
- [Quantum ESPRESSO](https://www.quantum-espresso.org/) (for Phase 6 DFT)
- API keys:
  - [Materials Project](https://next-gen.materialsproject.org/api) — free account
  - [Weights & Biases](https://wandb.ai/) — free account

---

## Installation

```bash
# Clone the repository
git clone https://github.com/<your-username>/Q-MATGEN.git
cd Q-MATGEN

# Set up the conda environment (installs all dependencies)
bash setup.sh   # conda; on Kaggle use requirements-kaggle.txt instead

# If conda is not on your PATH, point to it explicitly:
# CONDA_PATH=/path/to/miniconda3/bin/conda bash setup.sh

# Activate the environment
conda activate qmatgen

# Add your API keys
cp .env.example .env
# Edit .env and fill in:
#   MP_API_KEY=...
#   WANDB_API_KEY=...
```

---

## Running the Pipeline

Run the scripts in order. Each phase writes its outputs to `data/` or `outputs/` for the next phase to consume.

```bash
# Sanity check: regression tests for the previously blocking defects
python tests/test_fixes.py

# Phase 1 — Fetch crystal structures from MP and JARVIS
python scripts/01_fetch_data.py

# Phase 1b — Build crystal graphs (dedupes MP against JARVIS first)
python scripts/02_build_graphs.py --max-structures 4000

# Phase 2 — Train the equivariant GNN
python scripts/03_train_gnn.py --epochs 40

# Phase 3 — Train the diffusion model, then generate
python scripts/03b_train_diffusion.py --epochs 40
python scripts/04_run_diffusion.py --n-structures 200

# Phase 4 — Active learning: rank candidates, query oracle, retrain
python scripts/05_active_learning.py

# Phase 5 — Explain predictions with XAI and visualise UMAP
python scripts/06_explain_xai.py

# Phase 6 — Validate top candidates with Quantum ESPRESSO DFT
python scripts/07_validate_dft.py
```

Configuration lives in `configs/`. Scripts read YAML directly and expose the
parameters you are most likely to change as command-line flags:

```bash
python scripts/03_train_gnn.py --epochs 40 --batch-size 16
python scripts/02_build_graphs.py --max-structures 2000 --crystal-nn
python scripts/04_run_diffusion.py --n-structures 500 --ddim-steps 100
```

Run any script with `--help` for the full list.

---

## Running on Kaggle

A GTX-class 4 GB laptop GPU is tight for Phase 2/3. `notebooks/kaggle_qmatgen.ipynb`
runs the full pipeline on a free Kaggle P100 session:

1. Settings → Accelerator → **GPU P100**, and **Internet: ON**
2. Add-ons → Secrets → add `MP_API_KEY`
3. Upload this repo as a Kaggle Dataset (or clone it in the first cell)
4. Run all

Dependencies for that environment are in `requirements-kaggle.txt` — a smaller
list than `environment.yml`, derived from the imports the code actually performs.
Notably `torch-scatter`/`torch-sparse`/`torch-cluster` are **not** required.

---

## Status and known limitations

Read this before quoting any number from this pipeline.

- **`t2_proxy` is a placeholder, not a coherence prediction.** It is defined as
  `clip(band_gap / 10, 0, 1)` in `scripts/02_build_graphs.py`, a deterministic
  function of the bandgap. A model trained on it is learning the bandgap twice.
  Report bandgap results; do not describe this as predicting $T_2$. A real
  descriptor needs nuclear-spin-free isotopic abundance weighted by hyperfine
  tensors.
- **Co-kriging is fitted but not applied.** `run_cokriging()` trains the
  multi-fidelity model, then label construction uses the raw source bandgap.
- **The active-learning oracle is a mock** that perturbs existing labels. The
  loop also retrains on newly-labelled data only, discarding the base training
  set, so its convergence curve does not demonstrate DFT savings.
- **`novelty_score` returns 1.0 when `known_structures` is empty**, which is the
  default in `07_validate_dft.py`. Wire the training corpus in before quoting it.
- **Diffusion runs a Euclidean DDPM**, with coordinates wrapped once at the end
  of sampling. The principled treatment is a wrapped-normal score model on the
  3-torus (DiffCSP, Jiao et al. 2023).
- **Phase 6 Γ-point phonons cannot detect most instabilities** — soft modes
  usually appear at zone boundaries. A q-mesh plus `q2r.x`/`matdyn.x` is needed
  for a real stability claim.
- **`PSEUDO_MAP` covers 8 elements**; candidates containing anything else raise
  during DFT validation.

`docs/Q-MatGen_Engineering_Interview_Guide.md` documents the architecture,
mathematics, and a full defect register with file:line citations.

---

## Configuration

All hyperparameters and paths are controlled via YAML files in `configs/`:

| File | Controls |
|---|---|
| `data.yaml` | Database filters, graph cutoff radius, batch sizes |
| `model.yaml` | GNN irreps, layer counts, latent dim, diffusion schedule |
| `training.yaml` | Learning rate, epochs, loss weights, scheduler |
| `generation.yaml` | Number of candidates, sampling temperature, checkers |
| `dft.yaml` | Quantum ESPRESSO pseudo-potential paths, k-point grids |

---

## Target Materials

The pipeline is configured to screen for:

- **Wide-bandgap semiconductors** — potential qubit hosts (bandgap ≥ 2 eV, hull distance ≤ 0.05 eV/atom)
- **Topological insulators** — via spin-orbit proxy features
- **Phonon-stable candidates** — screened via imaginary-frequency detection

---

## Experiment Tracking

All training runs, generated-structure statistics, and DFT results are logged to [Weights & Biases](https://wandb.ai/). Set `WANDB_API_KEY` in `.env` and each script will automatically create a run under the `qmatgen` project.

---

## .env Reference

```dotenv
MP_API_KEY=your_materials_project_api_key
WANDB_API_KEY=your_wandb_api_key
```

---

## License

MIT License — see [LICENSE](LICENSE) for details.

---

## Acknowledgements

- [Materials Project](https://materialsproject.org/) for crystal structure data
- [JARVIS-DFT](https://jarvis.nist.gov/) for high-throughput DFT data
- [e3nn](https://e3nn.org/) for E(3)-equivariant neural network primitives
- [PyTorch Geometric](https://pyg.org/) for graph learning infrastructure
- [Captum](https://captum.ai/) for model interpretability
- [Quantum ESPRESSO](https://www.quantum-espresso.org/) for DFT calculations

## Author

Aditya Siraskar - M.Tech Data Science  
Utkarsh Sinha - M.Tech Data Science  

