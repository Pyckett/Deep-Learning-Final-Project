#!/usr/bin/env bash
# One-time setup on PSU's ORCA cluster: creates a Python virtual environment with TensorFlow (GPU) and Jupyter.
# Run from the repo root on the login node:   bash scripts/orca_setup.sh
set -euo pipefail

PY_MODULE=python/3.12.12-gcc-13.4.0      # TensorFlow does not support the default python/3.14 module yet
VENV=~/venvs/dl-gan

module load "$PY_MODULE"
python3 -m venv "$VENV"
source "$VENV/bin/activate"

pip install --upgrade pip
# tensorflow[and-cuda] installs the CUDA/cuDNN libraries TensorFlow needs, so no cuda module is required
pip install "tensorflow[and-cuda]" numpy pandas matplotlib pillow scikit-learn jupyter nbconvert ipykernel

# Makes this environment selectable as a kernel in Open OnDemand Jupyter
python -m ipykernel install --user --name dl-gan --display-name "Python (dl-gan)"

mkdir -p logs
echo
echo "Setup done. Check that TensorFlow sees a GPU (runs a short GPU job):"
echo "  srun --gres=gpu:1 --time=10 bash -c 'module load $PY_MODULE && $VENV/bin/python -c \"import tensorflow as tf; print(tf.config.list_physical_devices(\\\"GPU\\\"))\"'"
