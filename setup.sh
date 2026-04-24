#!/usr/bin/env bash
# Q-MatGen environment setup
# Usage: bash setup.sh
# Assumes miniconda is on your PATH (update CONDA_PATH below if needed)

set -e

# Try to find conda in PATH, otherwise use CONDA_PATH
CONDA_PATH="${CONDA_PATH:-$(command -v conda || echo "")}"

if [ -z "$CONDA_PATH" ] || [ ! -f "$CONDA_PATH" ]; then
    echo "ERROR: conda not found in PATH."
    echo "       Override with: CONDA_PATH=/path/to/conda bash setup.sh"
    exit 1
fi

echo "==> Using conda at: $CONDA_PATH"
echo "==> Creating conda environment 'qmatgen' from environment.yml..."
"$CONDA_PATH" env create -f environment.yml

echo ""
echo "==> Installing Q-MatGen package in editable mode..."
"$CONDA_PATH" run -n qmatgen pip install -e . --no-deps

echo ""
echo "==> Copying .env.example → .env  (edit to add API keys)"
cp -n .env.example .env 2>/dev/null || echo "  .env already exists, skipping."

echo ""
echo "==> Setup complete."
echo ""
echo "  Activate with:"
echo "    conda activate qmatgen"
echo ""
echo "  Then run the pipeline:"
echo "    python scripts/01_fetch_data.py"
echo "    python scripts/02_build_graphs.py"
echo "    python scripts/03_train_gnn.py"
echo "    python scripts/04_run_diffusion.py"
echo "    python scripts/05_active_learning.py"
echo "    python scripts/06_explain_xai.py"
echo "    python scripts/07_validate_dft.py"
