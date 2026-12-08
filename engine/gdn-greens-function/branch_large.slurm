#!/bin/bash
#SBATCH --account=ACCOUNT
#SBATCH --partition=PARTITION
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=128G
#SBATCH --time=00:08:00
#SBATCH --job-name=gdn-branch-large
#SBATCH --output=/path/to/workspace/jacobian-lens-workspace/prototypes/gdn-greens-function/branch_large_%j.log

set -euo pipefail
apptainer exec --nv --bind /work:/work /sw/external/NGC/pytorch_25.03-py3.sif \
  bash -lc '
    source /path/to/workspace/venvs/jlens-h200-fla/bin/activate
    export TRITON_LIBCUDA_PATH=/usr/local/cuda/compat/lib
    export HF_HOME=/path/to/workspace/jacobian-lens-workspace/cache/hf-cache
    export C_VALUES=128,256
    export MODES=noncore
    export PROFILE=0
    python /path/to/workspace/jacobian-lens-workspace/prototypes/gdn-greens-function/branch_overhead.py
  '
