#!/bin/bash
#SBATCH --account=ACCOUNT
#SBATCH --partition=PARTITION
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=128G
#SBATCH --time=02:00:00
#SBATCH --job-name=jlens-ladder-deltanet
#SBATCH --output=/path/to/workspace/jacobian-lens-workspace/experiments/baseline-ladder/ladder_deltanet_%j.log

set -euo pipefail

apptainer exec --nv --bind /work:/work /sw/external/NGC/pytorch_25.03-py3.sif \
  bash -lc '
    set -euo pipefail
    source /path/to/workspace/venvs/jlens-h200-fla/bin/activate

    WORKSPACE=/path/to/workspace/jacobian-lens-workspace
    LADDER=${WORKSPACE}/experiments/baseline-ladder
    export TRITON_LIBCUDA_PATH=/usr/local/cuda/compat/lib
    export LD_LIBRARY_PATH=/usr/local/cuda/compat/lib:${LD_LIBRARY_PATH:-}
    export TORCHINDUCTOR_CACHE_DIR=${WORKSPACE}/cache/inductor-deltanet-ladder
    export HF_HOME=${WORKSPACE}/cache/hf-cache
    export TRANSFORMERS_OFFLINE=1
    export HF_HUB_OFFLINE=1
    export HF_DATASETS_OFFLINE=1
    export TOKENIZERS_PARALLELISM=false
    export PYTHONHASHSEED=0
    export PROMPTS_FILE=${WORKSPACE}/experiments/prompts_wikitext103_810.json
    mkdir -p ${TORCHINDUCTOR_CACHE_DIR} ${LADDER}/artifacts

    python ${LADDER}/ladder_deltanet.py \
      --output ${LADDER}/artifacts/ladder_deltanet_summary.json
  '
