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
bash setup.sh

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
# Phase 1 — Fetch crystal structures from MP and JARVIS
python scripts/01_fetch_data.py

# Phase 2 — Build crystal graphs and train the equivariant GNN
python scripts/02_build_graphs.py
python scripts/03_train_gnn.py

# Phase 3 — Generate novel structures via diffusion
python scripts/04_run_diffusion.py

# Phase 4 — Active learning: rank candidates, query oracle, retrain
python scripts/05_active_learning.py

# Phase 5 — Explain predictions with XAI and visualise UMAP
python scripts/06_explain_xai.py

# Phase 6 — Validate top candidates with Quantum ESPRESSO DFT
python scripts/07_validate_dft.py
```

Configuration for each phase lives in `configs/`. Override any parameter at runtime using Hydra syntax:

```bash
python scripts/03_train_gnn.py model.num_layers=6 training.lr=1e-4
```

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

