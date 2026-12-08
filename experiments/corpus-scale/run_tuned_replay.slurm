#!/bin/bash
#SBATCH --account=ACCOUNT
#SBATCH --partition=PARTITION
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=128G
#SBATCH --time=00:45:00
#SBATCH --job-name=corpus-tuned-replay
#SBATCH --output=/path/to/workspace/jacobian-lens-workspace/experiments/corpus-scale/tuned_replay_%j.log

set -euo pipefail
apptainer exec --nv --bind /work:/work /sw/external/NGC/pytorch_25.03-py3.sif \
  bash -lc '
    source /path/to/workspace/venvs/jlens-h200-fla/bin/activate
    export TRITON_LIBCUDA_PATH=/usr/local/cuda/compat/lib
    export LD_LIBRARY_PATH=/usr/local/cuda/compat/lib:${LD_LIBRARY_PATH:-}
    export HF_HOME=/path/to/workspace/jacobian-lens-workspace/cache/hf-cache
    export HF_DATASETS_OFFLINE=1
    export TRANSFORMERS_OFFLINE=1
    export TOKENIZERS_PARALLELISM=false
    export NVIDIA_TF32_OVERRIDE=0
    export PYTHONHASHSEED=0
    export JLENS_REPO=/path/to/workspace/jacobian-lens-workspace/source/anthropic-jacobian-lens
    export PROMPTS_FILE=/path/to/workspace/jacobian-lens-workspace/experiments/prompts_wikitext103_810.json
    export N_PROMPTS=${N_PROMPTS:-24}
    export CORPUS_OUTPUT=/path/to/workspace/jacobian-lens-workspace/experiments/corpus-scale/corpus_timing_tuned-replay_${SLURM_JOB_ID}.jsonl
    python /path/to/workspace/jacobian-lens-workspace/experiments/corpus-scale/run_tuned_replay.py
  '
