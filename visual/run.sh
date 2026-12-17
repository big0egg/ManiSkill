#!/usr/bin/env bash
set -euo pipefail
visual_root="$(cd -- "$(dirname -- "$0")/.." && pwd)"
cd "$visual_root"
unset LD_LIBRARY_PATH
export PYTHONPATH="$visual_root:$visual_root/examples/baselines/flow_dp3:$visual_root/visual"
export PYTHONDONTWRITEBYTECODE=1
export MS_ASSET_DIR="$visual_root/.runtime/maniskill"
export MPLCONFIGDIR="$visual_root/.runtime/matplotlib"
export XDG_CACHE_HOME="$visual_root/.runtime/cache"
export VK_ICD_FILENAMES="$visual_root/.runtime/mesa-env/share/vulkan/icd.d/lvp_icd.x86_64.json"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 LP_NUM_THREADS=2
if [[ $# -gt 0 && -f "$visual_root/visual/$1" ]]; then
    exec "$visual_root/.runtime/visual-venv/bin/python" -B "$visual_root/visual/$@"
else
    exec "$visual_root/.runtime/visual-venv/bin/python" -B "$visual_root/visual/cli.py" "$@"
fi
