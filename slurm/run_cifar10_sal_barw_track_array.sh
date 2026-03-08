#!/bin/bash
#SBATCH --job-name=sal_barw_track
#SBATCH --partition=ou_bcs_normal
#SBATCH --time=00:10:00
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --array=0-7%4
#SBATCH --output=/orcd/data/tpoggio/001/cheungb/Projects/self_assemble/logs/%x_%A_%a.out
#SBATCH --error=/orcd/data/tpoggio/001/cheungb/Projects/self_assemble/logs/%x_%A_%a.err

set -euo pipefail

PROJECT_ROOT=${PROJECT_ROOT:-/orcd/data/tpoggio/001/cheungb/Projects/self_assemble}
DATA_ROOT=${DATA_ROOT:-${PROJECT_ROOT}/data}
OUTPUT_ROOT=${OUTPUT_ROOT:-/orcd/scratch/bcs/001/$USER/self_assemble}
CONDA_ENV=${CONDA_ENV:-resnet-cifar10}

EPOCHS=${EPOCHS:-30}
SEED=${SEED:-0}
BATCH_SIZE=${BATCH_SIZE:-256}
NUM_WORKERS=${NUM_WORKERS:-4}
TRAIN_SUBSET=${TRAIN_SUBSET:-2000}
TEST_SUBSET=${TEST_SUBSET:-1000}
WEIGHT_DECAY=${WEIGHT_DECAY:-0.0005}
LOG_EVERY=${LOG_EVERY:-50}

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

CONFIGS=(
  "0.01 0.01 1.0 0.1 0 1.0 1.0"
  "0.01 0.01 1.0 1.0 0 1.0 1.0"
  "0.01 0.01 1.0 5.0 0 1.0 1.0"
  "0.01 0.01 0.25 1.0 0 1.0 1.0"
  "0.01 0.01 0.25 5.0 0 1.0 1.0"
  "0.01 0.01 0.25 5.0 3 0.0 10.0"
  "0.01 0.01 0.25 5.0 5 0.0 10.0"
  "0.005 0.005 0.25 5.0 5 0.0 10.0"
)

TASK=${SLURM_ARRAY_TASK_ID:-0}
if [ "$TASK" -ge "${#CONFIGS[@]}" ]; then
  echo "TASK=$TASK out of range"
  exit 1
fi

read -r BASE_LR UPDATE_CLIP LR_W_RATIO LR_BAR_W_RATIO STAGE1_EPOCHS STAGE1_W_SCALE STAGE1_BAR_W_SCALE <<< "${CONFIGS[$TASK]}"
RUN_NAME="sal_barwtrack_job${SLURM_ARRAY_JOB_ID}_task${TASK}_lr${BASE_LR}_clip${UPDATE_CLIP}_w${LR_W_RATIO}_bw${LR_BAR_W_RATIO}_s${STAGE1_EPOCHS}_seed${SEED}"

echo "Config: task=$TASK base_lr=$BASE_LR clip=$UPDATE_CLIP lr_w=$LR_W_RATIO lr_barw=$LR_BAR_W_RATIO stage1=($STAGE1_EPOCHS,$STAGE1_W_SCALE,$STAGE1_BAR_W_SCALE)"

python -u experiments/cifar10_train.py \
  --method sal \
  --seed "$SEED" \
  --epochs "$EPOCHS" \
  --batch-size "$BATCH_SIZE" \
  --num-workers "$NUM_WORKERS" \
  --train-subset "$TRAIN_SUBSET" \
  --test-subset "$TEST_SUBSET" \
  --depth 5 \
  --hidden-width 200 \
  --downstream-width 200 \
  --input-normalization standard \
  --downstream-layout aligned \
  --init-mode random \
  --init-dist gaussian \
  --sgd-like-alpha 0.0 \
  --sgd-like-alpha-v 1.0 \
  --sgd-like-alpha-bar-w 0.0 \
  --sgd-like-alpha-bar-v 1.0 \
  --base-lr "$BASE_LR" \
  --weight-decay "$WEIGHT_DECAY" \
  --loss-type ce \
  --downstream-activation linear \
  --output-activation linear \
  --sal-update-variant equation \
  --lr-w-ratio "$LR_W_RATIO" \
  --lr-v-ratio 0.01 \
  --lr-bar-w-ratio "$LR_BAR_W_RATIO" \
  --lr-bar-v-ratio 0.01 \
  --update-clip "$UPDATE_CLIP" \
  --stage1-epochs "$STAGE1_EPOCHS" \
  --stage1-w-scale "$STAGE1_W_SCALE" \
  --stage1-v-scale 1.0 \
  --stage1-bar-w-scale "$STAGE1_BAR_W_SCALE" \
  --stage1-bar-v-scale 1.0 \
  --run-name "$RUN_NAME" \
  --data-root "$DATA_ROOT" \
  --output-dir "$OUTPUT_ROOT" \
  --log-every "$LOG_EVERY"
