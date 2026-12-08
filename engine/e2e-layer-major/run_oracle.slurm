#!/bin/bash
#SBATCH --account=ACCOUNT
#SBATCH --partition=PARTITION
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=128G
#SBATCH --time=00:45:00
#SBATCH --job-name=jlens-e2e-oracle
#SBATCH --output=/path/to/workspace/jacobian-lens-workspace/prototypes/e2e-layer-major/oracle_%j.log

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
    export MODEL_NAME=${MODEL_NAME:-Qwen/Qwen3.6-27B}
    export ARTIFACT_PATH=${ARTIFACT_PATH:-/path/to/workspace/jacobian-lens-workspace/prototypes/e2e-layer-major/oracle_rows.pt}
    export C_TILE=8
    export MAX_TILES=1
    export GATE_ROWS=8
    export FUSION_GATE_TOL_SHELL=8e-4
    export GREEN_TF32X3=0
    export SHELL_MODE=autograd
    export GREEN_COMPACT=1

    set +e
    export CORE_MODE=autograd
    export CORE_ORACLE_PRECISION=bf16
    export RUN_OFFICIAL=1
    python /path/to/workspace/jacobian-lens-workspace/prototypes/e2e-layer-major/e2e.py
    autograd_bf16_status=$?

    export RUN_OFFICIAL=0
    export CORE_ORACLE_PRECISION=fp32
    python /path/to/workspace/jacobian-lens-workspace/prototypes/e2e-layer-major/e2e.py
    autograd_fp32_status=$?

    unset CORE_ORACLE_PRECISION
    export CORE_MODE=bridge
    python /path/to/workspace/jacobian-lens-workspace/prototypes/e2e-layer-major/e2e.py
    bridge_status=$?

    export CORE_MODE=green
    export GREEN_TF32X3=1
    python /path/to/workspace/jacobian-lens-workspace/prototypes/e2e-layer-major/e2e.py
    green_status=$?

    export SHELL_MODE=analytic
    export SHELL_GATE_BLOCK=62
    export MLP_CONCAT=1
    export SHELL_CONCAT=1
    python /path/to/workspace/jacobian-lens-workspace/prototypes/e2e-layer-major/e2e.py
    analytic_status=$?

    autograd_bf16_result=FAIL
    autograd_fp32_result=FAIL
    bridge_result=FAIL
    green_result=FAIL
    analytic_result=FAIL
    [ "$autograd_bf16_status" -eq 0 ] && autograd_bf16_result=PASS
    [ "$autograd_fp32_status" -eq 0 ] && autograd_fp32_result=PASS
    [ "$bridge_status" -eq 0 ] && bridge_result=PASS
    [ "$green_status" -eq 0 ] && green_result=PASS
    [ "$analytic_status" -eq 0 ] && analytic_result=PASS
    echo "MODE SUMMARY: autograd_bf16=${autograd_bf16_result} autograd_fp32=${autograd_fp32_result} bridge=${bridge_result} green=${green_result} green_analytic=${analytic_result}"

    if [ "$autograd_bf16_status" -ne 0 ] || [ "$autograd_fp32_status" -ne 0 ] || [ "$bridge_status" -ne 0 ] || [ "$green_status" -ne 0 ] || [ "$analytic_status" -ne 0 ]; then
      exit 1
    fi
    exit 0
  '
