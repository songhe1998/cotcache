#!/bin/bash
#SBATCH --account=ACCOUNT
#SBATCH --partition=PARTITION
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=128G
#SBATCH --time=00:30:00
#SBATCH --job-name=jlens-a2c-profile
#SBATCH --output=/path/to/workspace/jacobian-lens-workspace/prototypes/e2e-analytic-shell/a2c_profile_%j.log

set -euo pipefail
apptainer exec --nv --bind /work:/work /sw/external/NGC/pytorch_25.03-py3.sif \
  bash -lc '
    source /path/to/workspace/venvs/jlens-h200/bin/activate
    export TRITON_LIBCUDA_PATH=/usr/local/cuda/compat/lib
    export TORCHINDUCTOR_CACHE_DIR=/path/to/workspace/jacobian-lens-workspace/cache/inductor
    export HF_HOME=/path/to/workspace/jacobian-lens-workspace/cache/hf-cache
    export TRANSFORMERS_OFFLINE=1
    export TOKENIZERS_PARALLELISM=false
    export JLENS_REPO=/path/to/workspace/jacobian-lens-workspace/source/anthropic-jacobian-lens
    export MODEL_NAME=Qwen/Qwen3.6-27B
    export ARTIFACT_PATH=/path/to/workspace/jacobian-lens-workspace/prototypes/e2e-layer-major/oracle_rows.pt
    export SEED_SLAB=${SEED_SLAB:-512}
    export WORK_SEED_TILE=${WORK_SEED_TILE:-256}
    export POSITION_TILE=${POSITION_TILE:-56}
    export CHAIN_COMPILE=${CHAIN_COMPILE:-1}
    export SWEEP_BANDWIDTH_FLOOR=${SWEEP_BANDWIDTH_FLOOR:-1}
    export GREEN_APPLY=${GREEN_APPLY:-streamed}
    export GREEN_CHUNK=${GREEN_CHUNK:-16}
    export SWEEP_CUDAGRAPH=${SWEEP_CUDAGRAPH:-0}
    export PROMPT_BATCH=${PROMPT_BATCH:-1}
    export MAX_SLABS=1
    export GATE_ROWS=8
    export TORCH_PROFILE=1
    export SUBSTAGE_TIMERS=1

    cd /path/to/workspace/jacobian-lens-workspace/prototypes/e2e-analytic-shell
    python sweep.py
  '
