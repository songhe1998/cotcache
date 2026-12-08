#!/bin/bash
#SBATCH --account=ACCOUNT
#SBATCH --partition=PARTITION
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=128G
#SBATCH --time=02:00:00
#SBATCH --job-name=jlens-e2e-green-nat
#SBATCH --output=/path/to/workspace/jacobian-lens-workspace/prototypes/e2e-layer-major/e2e_nat_%j.log

set -euo pipefail
apptainer exec --nv --bind /work:/work /sw/external/NGC/pytorch_25.03-py3.sif \
  bash -lc '
    source /path/to/workspace/venvs/jlens-h200/bin/activate
    export HF_HOME=/path/to/workspace/jacobian-lens-workspace/cache/hf-cache
    export TRANSFORMERS_OFFLINE=1
    export TOKENIZERS_PARALLELISM=false
    export JLENS_REPO=/path/to/workspace/jacobian-lens-workspace/source/anthropic-jacobian-lens
    export MODEL_NAME=Qwen/Qwen3.6-27B
    export ARTIFACT_PATH=/path/to/workspace/jacobian-lens-workspace/prototypes/e2e-layer-major/oracle_rows_natural.pt
    export PROMPT_MODE=natural
    export CORE_MODE=green
    export SHELL_MODE=autograd
    export C_TILE=64
    export MAX_TILES=0
    export GATE_ROWS=8
    export RUN_OFFICIAL=0
    export SAVE_ADJOINT_TILES=1
    export ADJOINT_DUMP_DIR=/path/to/workspace/jacobian-lens-workspace/prototypes/e2e-layer-major/adjoint_dumps_natural
    python /path/to/workspace/jacobian-lens-workspace/prototypes/e2e-layer-major/e2e.py
  '
