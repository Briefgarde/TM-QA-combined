#!/bin/bash
# One trial of the hyperparameter search per array task.
# Do not sbatch this directly, use scripts/submit_hp_search.sh <stage>,
# which sets the array size. Manual equivalent (from the project root):
#   sbatch --array=0-19 scripts/hp_search.sh A
# Single-mode jobs (no array):
#   sbatch scripts/hp_search.sh --baseline
#   sbatch scripts/hp_search.sh --diagnose
# Debug smoke test:
#   sbatch --array=0 --time=00:30:00 scripts/hp_search.sh A --debug
# The tmqa conda env must already exist.

#SBATCH --job-name=hp_search
#SBATCH --partition=shared-gpu
#SBATCH --gres=gpu:nvidia_a100-pcie-40gb:1
#SBATCH --time=04:00:00
#SBATCH --mem=64G
#SBATCH --cpus-per-task=8
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err

REPO_DIR="$SLURM_SUBMIT_DIR"

module load Anaconda3/2024.02-1
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate tmqa

mkdir -p "${REPO_DIR}/logs"

echo "Host:      $(hostname)"
echo "GPU:       $CUDA_VISIBLE_DEVICES"
echo "Job:       ${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID} task ${SLURM_ARRAY_TASK_ID:-none}"
echo "Args:      $*"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

cd "${REPO_DIR}/models/finetuning"

PYTHON=/home/users/v/vollert/.conda/envs/tmqa/bin/python

case "$1" in
    --baseline|--diagnose)
        "$PYTHON" hp_search.py "$@"
        ;;
    *)
        STAGE="$1"; shift
        "$PYTHON" hp_search.py --stage "$STAGE" "$@"
        ;;
esac
