#!/bin/bash
#SBATCH --account=ACCOUNT
#SBATCH --partition=PARTITION
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=00:04:00
#SBATCH --job-name=gdn-greens-lg
#SBATCH --output=/path/to/workspace/jacobian-lens-workspace/prototypes/gdn-greens-function/large_%j.log

set -euo pipefail

apptainer exec --nv --bind /work:/work /sw/external/NGC/pytorch_25.03-py3.sif \
  bash -lc '
    source /path/to/workspace/venvs/jlens-h200/bin/activate
    export INPUT_PATH=/path/to/workspace/jacobian-lens-workspace/prototypes/gdn-b8-calibration/real_inputs_grad_b8.pt
    export C_VALUES=128,256,512,1024
    python /path/to/workspace/jacobian-lens-workspace/prototypes/gdn-greens-function/benchmark.py
  '
