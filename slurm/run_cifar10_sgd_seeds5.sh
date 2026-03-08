#!/bin/bash
#SBATCH --job-name=sgd_cifar10_s5
#SBATCH --partition=ou_bcs_normal
#SBATCH --time=12:00:00
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --array=0-4
#SBATCH --output=/orcd/data/tpoggio/001/cheungb/Projects/self_assemble/logs/%x_%A_%a.out
#SBATCH --error=/orcd/data/tpoggio/001/cheungb/Projects/self_assemble/logs/%x_%A_%a.err

set -euo pipefail

PROJECT_ROOT=${PROJECT_ROOT:-/orcd/data/tpoggio/001/cheungb/Projects/self_assemble}
DATA_ROOT=${DATA_ROOT:-${PROJECT_ROOT}/data}
OUTPUT_ROOT=${OUTPUT_ROOT:-/orcd/scratch/bcs/001/$USER/self_assemble}
CONDA_ENV=${CONDA_ENV:-resnet-cifar10}

export HF_HOME=${HF_HOME:-/orcd/scratch/bcs/001/$USER/.cache/huggingface}
export TORCH_HOME=${TORCH_HOME:-/orcd/scratch/bcs/001/$USER/.cache/torch}
export CONDA_PKGS_DIRS=${CONDA_PKGS_DIRS:-/orcd/scratch/bcs/001/$USER/.conda/pkgs}

/bin/mkdir -p "$PROJECT_ROOT/logs" "$DATA_ROOT" "$OUTPUT_ROOT"

set +u
source "$HOME/miniconda3/etc/profile.d/conda.sh"
set -u
conda activate "$CONDA_ENV"

cd "$PROJECT_ROOT"

SEED=${SLURM_ARRAY_TASK_ID}

python -u experiments/cifar10_train.py \
  --method sgd \
  --seed "$SEED" \
  --epochs "${EPOCHS:-50}" \
  --batch-size "${BATCH_SIZE:-256}" \
  --num-workers "${NUM_WORKERS:-8}" \
  --depth "${DEPTH:-5}" \
  --hidden-width "${HIDDEN_WIDTH:-200}" \
  --init-scale "${INIT_SCALE:-1.0}" \
  --base-lr "${BASE_LR:-0.05}" \
  --momentum "${MOMENTUM:-0.9}" \
  --weight-decay "${WEIGHT_DECAY:-0.0005}" \
  --run-name "sgd_cifar10_s5_seed${SEED}_job${SLURM_ARRAY_JOB_ID}" \
  --data-root "$DATA_ROOT" \
  --output-dir "$OUTPUT_ROOT"
