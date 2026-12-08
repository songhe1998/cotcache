#!/bin/bash
#SBATCH --account=ACCOUNT
#SBATCH --partition=PARTITION
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:2
#SBATCH --mem=256G
#SBATCH --time=02:00:00
#SBATCH --job-name=jlens-e2e-v2-2gpu
#SBATCH --output=/path/to/workspace/jacobian-lens-workspace/prototypes/e2e-layer-major/v2_2gpu_%j.log

set -euo pipefail
apptainer exec --nv --bind /work:/work /sw/external/NGC/pytorch_25.03-py3.sif \
  bash -lc '
    set -euo pipefail
    source /path/to/workspace/venvs/jlens-h200/bin/activate
    export TRITON_LIBCUDA_PATH=/usr/local/cuda/compat/lib
    export LD_LIBRARY_PATH=/usr/local/cuda/compat/lib:${LD_LIBRARY_PATH:-}
    workspace=/path/to/workspace/jacobian-lens-workspace
    prototype="${workspace}/prototypes/e2e-layer-major"
    export HF_HOME="${workspace}/cache/hf-cache"
    export TRANSFORMERS_OFFLINE=1
    export TOKENIZERS_PARALLELISM=false
    export PYTHONUNBUFFERED=1
    export JLENS_REPO="${workspace}/source/anthropic-jacobian-lens"
    export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    export MODEL_NAME=Qwen/Qwen3.6-27B
    export PROMPT_MODE=repeated
    unset PROMPT || true
    export CORE_MODE=green
    export GREEN_TF32X3=0
    export COMPILE_PULLBACKS=0
    export MLP_CONCAT=0
    export SHELL_CONCAT=0
    export SHELL_MODE=analytic
    export GREEN_COMPACT=1
    export PULLBACK_CHUNK=512
    export RESIDENT_SEEDS=2560
    export RESIDENT_DOUBLE_BUFFER=0
    export SHADOW_AUDIT=0
    export C_TILE=8
    export MAX_TILES=0
    export GATE_ROWS=8
    export RUN_OFFICIAL=0
    export SAVE_FULL_J=0
    export SAVE_ADJOINT_TILES=0

    oracle="${prototype}/oracle_rows.pt"
    shard_dir="${SHARD_DIR:-${prototype}/sharded_${SLURM_JOB_ID}}"
    shard0="${shard_dir}/shard_0.pt"
    shard1="${shard_dir}/shard_1.pt"
    combined="${SHARD_OUTPUT_PATH:-${shard_dir}/combined.pt}"
    mkdir -p "${shard_dir}"
    python "${prototype}/merge_shards.py" --check-oracle "${oracle}"
    cp "${oracle}" "${shard0}"
    cp "${oracle}" "${shard1}"

    env CUDA_VISIBLE_DEVICES=0 SEED_RANGE=0:2560 \
      ARTIFACT_PATH="${shard0}" \
      python "${prototype}/e2e.py" \
      >"${shard_dir}/shard_0.log" 2>&1 &
    shard0_pid=$!
    env CUDA_VISIBLE_DEVICES=1 SEED_RANGE=2560:5120 \
      ARTIFACT_PATH="${shard1}" \
      python "${prototype}/e2e.py" \
      >"${shard_dir}/shard_1.log" 2>&1 &
    shard1_pid=$!

    set +e
    wait "${shard0_pid}"
    shard0_status=$?
    wait "${shard1_pid}"
    shard1_status=$?
    set -e
    echo "SHARD PROCESS SUMMARY: shard0=${shard0_status} shard1=${shard1_status} dir=${shard_dir}"
    if [ "${shard0_status}" -ne 0 ] || [ "${shard1_status}" -ne 0 ]; then
      exit 1
    fi

    python "${prototype}/merge_shards.py" \
      "${shard0}" "${shard1}" --output "${combined}"
    echo "2-GPU RESULT: combined=${combined} shard_dir=${shard_dir}"
  '
