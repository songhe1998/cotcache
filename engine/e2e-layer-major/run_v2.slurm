#!/bin/bash
#SBATCH --account=ACCOUNT
#SBATCH --partition=PARTITION
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=128G
#SBATCH --time=02:00:00
#SBATCH --job-name=jlens-e2e-v2
#SBATCH --output=/path/to/workspace/jacobian-lens-workspace/prototypes/e2e-layer-major/v2_%j.log

set -euo pipefail
apptainer exec --nv --bind /work:/work /sw/external/NGC/pytorch_25.03-py3.sif \
  bash -lc '
    source /path/to/workspace/venvs/jlens-h200/bin/activate
    export TRITON_LIBCUDA_PATH=/usr/local/cuda/compat/lib
    export LD_LIBRARY_PATH=/usr/local/cuda/compat/lib:${LD_LIBRARY_PATH:-}
    export HF_HOME=/path/to/workspace/jacobian-lens-workspace/cache/hf-cache
    export TRANSFORMERS_OFFLINE=1
    export TOKENIZERS_PARALLELISM=false
    export JLENS_REPO=/path/to/workspace/jacobian-lens-workspace/source/anthropic-jacobian-lens
    export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    export MODEL_NAME=Qwen/Qwen3.6-27B
    export ARTIFACT_PATH=/path/to/workspace/jacobian-lens-workspace/prototypes/e2e-layer-major/oracle_rows.pt
    export PROMPT_MODE=repeated
    export CORE_MODE=green
    export GREEN_COMPACT=1
    export GREEN_TF32X3=0
    export SHELL_MODE=analytic
    export MLP_CONCAT=0
    export SHELL_CONCAT=0
    export COMPILE_PULLBACKS=0
    export SHADOW_AUDIT=0
    export SHADOW_AUDIT_BLOCK=62
    export SHELL_GATE_BLOCK=62
    export RESIDENT_SEEDS=2560
    export PULLBACK_CHUNK=512
    export RESIDENT_DOUBLE_BUFFER=0
    export C_TILE=8
    export MAX_TILES=0
    export GATE_ROWS=8
    export RUN_OFFICIAL=0
    export SAVE_ADJOINT_TILES=0
    unset SEED_RANGE || true
    python /path/to/workspace/jacobian-lens-workspace/prototypes/e2e-layer-major/e2e.py
  '
