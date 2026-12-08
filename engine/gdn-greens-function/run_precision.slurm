#!/bin/bash
#SBATCH --account=ACCOUNT
#SBATCH --partition=PARTITION
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=00:04:00
#SBATCH --array=0-1
#SBATCH --job-name=gdn-green-prec
#SBATCH --output=/path/to/workspace/jacobian-lens-workspace/prototypes/gdn-greens-function/precision_%A_%a.log

set -euo pipefail

case "$SLURM_ARRAY_TASK_ID" in
  0) MATMUL_MODE=tf32 ;;
  1) MATMUL_MODE=ieee ;;
esac

apptainer exec --nv --bind /work:/work /sw/external/NGC/pytorch_25.03-py3.sif \
  bash -lc "
    source /path/to/workspace/venvs/jlens-h200/bin/activate
    export INPUT_PATH=/path/to/workspace/jacobian-lens-workspace/prototypes/gdn-b8-calibration/real_inputs_grad_b8.pt
    export C_VALUES=64,512
    export MATMUL_MODE=$MATMUL_MODE
    python /path/to/workspace/jacobian-lens-workspace/prototypes/gdn-greens-function/benchmark.py
  "
