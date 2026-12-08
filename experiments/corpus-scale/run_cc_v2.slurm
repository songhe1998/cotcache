#!/bin/bash
#SBATCH --account=ACCOUNT
#SBATCH --partition=PARTITION
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=128G
#SBATCH --time=00:45:00
#SBATCH --job-name=corpus-cc-v2
#SBATCH --output=/path/to/workspace/jacobian-lens-workspace/experiments/corpus-scale/cc_v2_%j.log

set -euo pipefail
apptainer exec --nv --bind /work:/work /sw/external/NGC/pytorch_25.03-py3.sif \
  bash -lc '
    source /path/to/workspace/venvs/jlens-h200-fla/bin/activate
    export TRITON_LIBCUDA_PATH=/usr/local/cuda/compat/lib
    export LD_LIBRARY_PATH=/usr/local/cuda/compat/lib:${LD_LIBRARY_PATH:-}
    export HF_HOME=/path/to/workspace/jacobian-lens-workspace/cache/hf-cache
    export TRANSFORMERS_OFFLINE=1
    export TOKENIZERS_PARALLELISM=false
    export NVIDIA_TF32_OVERRIDE=0
    export PYTHONHASHSEED=0
    export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
    export TORCHINDUCTOR_CACHE_DIR=/path/to/workspace/jacobian-lens-workspace/cache/inductor
    export JLENS_REPO=/path/to/workspace/jacobian-lens-workspace/source/anthropic-jacobian-lens
    export MODEL_NAME=Qwen/Qwen3.6-27B
    export PROMPTS_FILE=/path/to/workspace/jacobian-lens-workspace/experiments/prompts_wikitext103_810.json
    export N_PROMPTS=${N_PROMPTS:-24}
    export CORPUS_N=${N_PROMPTS}
    export CORPUS_OUTPUT=/path/to/workspace/jacobian-lens-workspace/experiments/corpus-scale/corpus_timing_cc-v2_${SLURM_JOB_ID}.jsonl
    export ARTIFACT_PATH=/path/to/workspace/jacobian-lens-workspace/prototypes/e2e-layer-major/oracle_rows.pt
    export SEED_SLAB=512
    export WORK_SEED_TILE=256
    export POSITION_TILE=56
    export CHAIN_COMPILE=1
    export SWEEP_BANDWIDTH_FLOOR=1
    export GREEN_APPLY=legacy
    export GREEN_CHUNK=16
    export SWEEP_CUDAGRAPH=0
    export PROMPT_BATCH=1
    export GATE_ROWS=8
    python /path/to/workspace/jacobian-lens-workspace/experiments/corpus-scale/run_cc_v2.py
  '
