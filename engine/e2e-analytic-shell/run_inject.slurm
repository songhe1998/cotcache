#!/bin/bash
#SBATCH --account=ACCOUNT
#SBATCH --partition=PARTITION
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=128G
#SBATCH --time=02:00:00
#SBATCH --job-name=jlens-inject
#SBATCH --output=/path/to/workspace/jacobian-lens-workspace/prototypes/e2e-analytic-shell/inject_%j.log

set -euo pipefail
apptainer exec --nv --bind /work:/work /sw/external/NGC/pytorch_25.03-py3.sif \
  bash -lc '
    source /path/to/workspace/venvs/jlens-h200/bin/activate
    export TRITON_LIBCUDA_PATH=/usr/local/cuda/compat/lib
    export TORCHINDUCTOR_CACHE_DIR=/path/to/workspace/jacobian-lens-workspace/cache/inductor
    export HF_HOME=/path/to/workspace/jacobian-lens-workspace/cache/hf-cache
    export TRANSFORMERS_OFFLINE=1
    export TOKENIZERS_PARALLELISM=false
    export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
    export JLENS_REPO=/path/to/workspace/jacobian-lens-workspace/source/anthropic-jacobian-lens
    export MODEL_NAME=Qwen/Qwen3.6-27B
    export ARTIFACT_PATH=${ARTIFACT_PATH:-/path/to/workspace/jacobian-lens-workspace/prototypes/e2e-layer-major/oracle_rows.pt}
    export SEED_SLAB=${SEED_SLAB:-512}
    export WORK_SEED_TILE=${WORK_SEED_TILE:-256}
    export POSITION_TILE=${POSITION_TILE:-56}
    export MAX_SLABS=1
    export GATE_ROWS=8
    export PROBE_SEEDS=8
    export RUN_COMPONENT_PROBES=0
    export CHAIN_COMPILE=${CHAIN_COMPILE:-1}
    export SWEEP_BANDWIDTH_FLOOR=${SWEEP_BANDWIDTH_FLOOR:-1}
    export GREEN_APPLY=${GREEN_APPLY:-legacy}
    export GREEN_CHUNK=${GREEN_CHUNK:-16}
    export SWEEP_CUDAGRAPH=0
    export PROMPT_BATCH=1
    export INJECT_SEED=${INJECT_SEED:-20260716}
    export INJECT_BASELINE_PATH=/path/to/workspace/jacobian-lens-workspace/prototypes/e2e-analytic-shell/inject_baseline_rows.pt
    export INJECT_RESULTS_PATH=/path/to/workspace/jacobian-lens-workspace/prototypes/e2e-analytic-shell/inject_results.jsonl
    sweep=/path/to/workspace/jacobian-lens-workspace/prototypes/e2e-analytic-shell/sweep.py

    python "$sweep" --inject-selftest
    INJECT_MODE=off INJECT_DELTA=0 python "$sweep"
    for mode in random systematic; do
      for delta in 1e-6 1e-4 1e-3; do
        INJECT_MODE="$mode" INJECT_DELTA="$delta" python "$sweep"
      done
    done
    python "$sweep" --inject-report
  '
