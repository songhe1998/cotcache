#!/bin/bash
#SBATCH --account=ACCOUNT
#SBATCH --partition=PARTITION
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time=00:12:00
#SBATCH --job-name=gdn-green-all47
#SBATCH --output=/path/to/workspace/jacobian-lens-workspace/prototypes/gdn-greens-function/all47_%j.log

set -euo pipefail
apptainer exec --nv --bind /work:/work /sw/external/NGC/pytorch_25.03-py3.sif \
  bash -lc '
    source /path/to/workspace/venvs/jlens-h200/bin/activate
    export INPUT_PATH=/path/to/workspace/jacobian-lens-workspace/prototypes/gdn-b8-calibration/all_real_inputs_grad_b8.pt
    export C_VALUES=8,64
    python /path/to/workspace/jacobian-lens-workspace/prototypes/gdn-greens-function/all_layers_sweep.py
  '
