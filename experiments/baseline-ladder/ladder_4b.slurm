#!/bin/bash
#SBATCH --account=ACCOUNT
#SBATCH --partition=PARTITION
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=128G
#SBATCH --time=02:00:00
#SBATCH --job-name=jlens-ladder-4b
#SBATCH --output=/path/to/workspace/jacobian-lens-workspace/experiments/baseline-ladder/ladder_%j.log

set -euo pipefail
apptainer exec --nv --bind /work:/work /sw/external/NGC/pytorch_25.03-py3.sif \
  bash -lc '
    source /path/to/workspace/venvs/jlens-h200-fla/bin/activate
    export TRITON_LIBCUDA_PATH=/usr/local/cuda/compat/lib
    export HF_HOME=/path/to/workspace/jacobian-lens-workspace/cache/hf-cache
    export HF_DATASETS_OFFLINE=1
    export TRANSFORMERS_OFFLINE=1
    export TOKENIZERS_PARALLELISM=false
    export PYTHONHASHSEED=0
    export JLENS_REPO=/path/to/workspace/jacobian-lens-workspace/source/anthropic-jacobian-lens
    export PROMPTS_FILE=/path/to/workspace/jacobian-lens-workspace/experiments/prompts_wikitext103_810.json
    export N_PROMPTS="${N_PROMPTS:-3}"

    script=/path/to/workspace/jacobian-lens-workspace/experiments/baseline-ladder/ladder.py
    for config in official-default official-no-tax dim-batch-16 dim-batch-32 fla-backward compile fullfast; do
      python "$script" --model Qwen/Qwen3.5-4B --config "$config"
    done
  '
