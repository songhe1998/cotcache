#!/bin/bash
#SBATCH --account=ACCOUNT
#SBATCH --partition=PARTITION
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=128G
#SBATCH --time=00:30:00
#SBATCH --job-name=jlens-e2e-diag
#SBATCH --output=/path/to/workspace/jacobian-lens-workspace/prototypes/e2e-layer-major/diag_%j.log

set -euo pipefail
apptainer exec --nv --bind /work:/work /sw/external/NGC/pytorch_25.03-py3.sif \
  bash -lc '
    source /path/to/workspace/venvs/jlens-h200/bin/activate
    workspace=/path/to/workspace/jacobian-lens-workspace
    prototype="${workspace}/prototypes/e2e-layer-major"
    export HF_HOME="${workspace}/cache/hf-cache"
    export TRANSFORMERS_OFFLINE=1
    export TOKENIZERS_PARALLELISM=false
    export PYTHONUNBUFFERED=1
    export JLENS_REPO="${workspace}/source/anthropic-jacobian-lens"
    export MODEL_NAME=Qwen/Qwen3.6-27B
    export DIAG_BLOCK="${DIAG_BLOCK:-62}"
    export DIAG_DIR="${DIAG_DIR:-${prototype}/diag_${SLURM_JOB_ID}}"
    export ARTIFACT_PATH="${DIAG_DIR}/oracle_rows_diag.pt"
    export CORE_MODE=autograd
    export CORE_ORACLE_PRECISION=bf16
    export SHELL_MODE=autograd
    export C_TILE=8
    export MAX_TILES=1
    export GATE_ROWS=8
    export RUN_OFFICIAL=0
    export SAVE_FULL_J=0
    export SAVE_ADJOINT_TILES=0

    mkdir -p "${DIAG_DIR}"
    cp "${prototype}/oracle_rows.pt" "${ARTIFACT_PATH}"

    set +e
    python "${prototype}/e2e.py"
    e2e_status=$?
    python "${prototype}/diag_compare.py" "${DIAG_DIR}"
    compare_status=$?
    set -e

    echo "DIAG SUMMARY: block=${DIAG_BLOCK} e2e_status=${e2e_status} comparator_status=${compare_status} dir=${DIAG_DIR}"
    if [ "${e2e_status}" -ne 0 ] || [ "${compare_status}" -ne 0 ]; then
      exit 1
    fi
  '
