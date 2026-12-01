#!/usr/bin/env bash
set -euo pipefail
visual_root="$(cd -- "$(dirname -- "$0")/.." && pwd)"
visual_python="$visual_root/.runtime/env-rocm/bin/python"
visual_env="$visual_root/.runtime/visual-venv"
env -u PYTHONPATH -u LD_LIBRARY_PATH "$visual_python" -m venv --system-site-packages "$visual_env"
env -u LD_LIBRARY_PATH "$visual_env/bin/python" -m pip install \
    --constraint "$visual_root/.runtime/constraints-rocm.txt" \
    --requirement "$visual_root/visual/requirements.txt"
env -u LD_LIBRARY_PATH "$visual_env/bin/python" -c \
    'import torch, h5py, matplotlib, plotly, sklearn; print("Visualization environment ready")'
