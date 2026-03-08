#!/bin/bash
#SBATCH --job-name=sgd_subset_depth
#SBATCH --partition=ou_bcs_normal
#SBATCH --time=00:05:00
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --array=0-2%3
#SBATCH --output=/orcd/data/tpoggio/001/cheungb/Projects/self_assemble/logs/%x_%A_%a.out
#SBATCH --error=/orcd/data/tpoggio/001/cheungb/Projects/self_assemble/logs/%x_%A_%a.err

set -euo pipefail

PROJECT_ROOT=${PROJECT_ROOT:-/orcd/data/tpoggio/001/cheungb/Projects/self_assemble}
DATA_ROOT=${DATA_ROOT:-${PROJECT_ROOT}/data}
OUTPUT_ROOT=${OUTPUT_ROOT:-/orcd/scratch/bcs/001/$USER/self_assemble}
CONDA_ENV=${CONDA_ENV:-resnet-cifar10}

EPOCHS=${EPOCHS:-50}
SEED=${SEED:-0}
BATCH_SIZE=${BATCH_SIZE:-256}
NUM_WORKERS=${NUM_WORKERS:-4}
BASE_LR=${BASE_LR:-0.05}
MOMENTUM=${MOMENTUM:-0.9}
WEIGHT_DECAY=${WEIGHT_DECAY:-0.0005}
TRAIN_SUBSET=${TRAIN_SUBSET:-2000}
TEST_SUBSET=${TEST_SUBSET:-1000}

export HF_HOME=${HF_HOME:-/orcd/scratch/bcs/001/$USER/.cache/huggingface}
export TORCH_HOME=${TORCH_HOME:-/orcd/scratch/bcs/001/$USER/.cache/torch}
export CONDA_PKGS_DIRS=${CONDA_PKGS_DIRS:-/orcd/scratch/bcs/001/$USER/.conda/pkgs}

/bin/mkdir -p "$PROJECT_ROOT/logs" "$DATA_ROOT" "$OUTPUT_ROOT"

set +u
source "$HOME/miniconda3/etc/profile.d/conda.sh"
set -u
conda activate "$CONDA_ENV"

cd "$PROJECT_ROOT"

echo "Host: $(hostname)"
echo "Job: ${SLURM_JOB_ID:-none} Task: ${SLURM_ARRAY_TASK_ID:-0}"
nvidia-smi -L || true

DEPTHS=(3 4 5)
TASK=${SLURM_ARRAY_TASK_ID:-0}
DEPTH=${DEPTHS[$TASK]}

python -u experiments/cifar10_train.py \
  --method sgd \
  --seed "$SEED" \
  --epochs "$EPOCHS" \
  --batch-size "$BATCH_SIZE" \
  --num-workers "$NUM_WORKERS" \
  --input-normalization standard \
  --train-subset "$TRAIN_SUBSET" \
  --test-subset "$TEST_SUBSET" \
  --depth "$DEPTH" \
  --hidden-width 200 \
  --base-lr "$BASE_LR" \
  --momentum "$MOMENTUM" \
  --weight-decay "$WEIGHT_DECAY" \
  --run-name "sgd_subsetdepth_job${SLURM_ARRAY_JOB_ID}_task${TASK}_d${DEPTH}_seed${SEED}" \
  --data-root "$DATA_ROOT" \
  --output-dir "$OUTPUT_ROOT"
