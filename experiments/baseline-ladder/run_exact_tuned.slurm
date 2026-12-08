#!/bin/bash
#SBATCH --account=ACCOUNT
#SBATCH --partition=PARTITION
#SBATCH --gres=gpu:1
#SBATCH --mem=128G
#SBATCH --cpus-per-task=8
#SBATCH --time=02:00:00
#SBATCH --job-name=jlens-exact-tuned
#SBATCH --output=/path/to/workspace/jacobian-lens-workspace/experiments/baseline-ladder/exact_tuned_%j.log
set -euo pipefail
apptainer exec --nv --bind /work:/work /sw/external/NGC/pytorch_25.03-py3.sif bash -lc '
  set -euo pipefail
  source /path/to/workspace/venvs/jlens-h200-fla/bin/activate
  export TRITON_LIBCUDA_PATH=/usr/local/cuda/compat/lib
  export HF_HOME=/path/to/workspace/jacobian-lens-workspace/cache/hf-cache
  export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1
  export PROMPTS_FILE=/path/to/workspace/jacobian-lens-workspace/experiments/prompts_wikitext103_810.json
  export N_PROMPTS=3
  export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  cd /path/to/workspace/jacobian-lens-workspace/experiments/baseline-ladder
  for c in exact-compile-8 exact-tuned-12; do
    python ladder.py --model Qwen/Qwen3.6-27B --config "$c"
  done
'
