#!/bin/bash
#SBATCH --job-name=sal_rand_dbg
#SBATCH --partition=ou_bcs_normal
#SBATCH --time=04:00:00
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --array=0-23%6
#SBATCH --output=/orcd/data/tpoggio/001/cheungb/Projects/self_assemble/logs/%x_%A_%a.out
#SBATCH --error=/orcd/data/tpoggio/001/cheungb/Projects/self_assemble/logs/%x_%A_%a.err

set -euo pipefail

PROJECT_ROOT=${PROJECT_ROOT:-/orcd/data/tpoggio/001/cheungb/Projects/self_assemble}
DATA_ROOT=${DATA_ROOT:-${PROJECT_ROOT}/data}
OUTPUT_ROOT=${OUTPUT_ROOT:-/orcd/scratch/bcs/001/$USER/self_assemble}
CONDA_ENV=${CONDA_ENV:-resnet-cifar10}

EPOCHS=${EPOCHS:-10}
SEED=${SEED:-0}
BATCH_SIZE=${BATCH_SIZE:-256}
NUM_WORKERS=${NUM_WORKERS:-8}
TRAIN_SUBSET=${TRAIN_SUBSET:-10000}
TEST_SUBSET=${TEST_SUBSET:-2000}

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

LOSS_ACTS=(
  "ce linear"
  "mse relu"
)
INIT_SCALES=(0.2 0.5 1.0)
# base_lr, lr_w_ratio, lr_v_ratio, lr_bar_w_ratio, lr_bar_v_ratio, update_clip, sal_update_variant
PROFILES=(
  "0.05 1.0 0.01 0.01 0.01 0.10 equation"
  "0.01 1.0 0.01 0.10 0.10 0.10 equation"
  "0.005 1.0 0.05 1.00 0.50 0.05 pseudocode"
  "0.005 1.0 0.01 1.00 1.00 0.05 pseudocode"
)

TASK=${SLURM_ARRAY_TASK_ID:-0}
N_LOSS=${#LOSS_ACTS[@]}
N_INIT=${#INIT_SCALES[@]}
N_PROFILE=${#PROFILES[@]}
TOTAL=$((N_LOSS * N_INIT * N_PROFILE))

if [ "$TASK" -ge "$TOTAL" ]; then
  echo "TASK=$TASK out of range TOTAL=$TOTAL"
  exit 1
fi

tmp=$TASK
profile_idx=$((tmp % N_PROFILE)); tmp=$((tmp / N_PROFILE))
init_idx=$((tmp % N_INIT)); tmp=$((tmp / N_INIT))
loss_idx=$((tmp % N_LOSS))

read -r LOSS_TYPE OUTPUT_ACTIVATION <<< "${LOSS_ACTS[$loss_idx]}"
INIT_SCALE=${INIT_SCALES[$init_idx]}
read -r BASE_LR LR_W_RATIO LR_V_RATIO LR_BAR_W_RATIO LR_BAR_V_RATIO UPDATE_CLIP SAL_UPDATE_VARIANT <<< "${PROFILES[$profile_idx]}"

RUN_NAME="sal_randdbg_job${SLURM_ARRAY_JOB_ID}_task${TASK}_loss${LOSS_TYPE}_out${OUTPUT_ACTIVATION}_init${INIT_SCALE}_p${profile_idx}_seed${SEED}"

echo "Config: task=$TASK loss=$LOSS_TYPE out=$OUTPUT_ACTIVATION init=$INIT_SCALE base_lr=$BASE_LR ratios=($LR_W_RATIO,$LR_V_RATIO,$LR_BAR_W_RATIO,$LR_BAR_V_RATIO) clip=$UPDATE_CLIP variant=$SAL_UPDATE_VARIANT"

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
  --init-mode random \
  --init-scale "$INIT_SCALE" \
  --base-lr "$BASE_LR" \
  --weight-decay "${WEIGHT_DECAY:-0.0005}" \
  --loss-type "$LOSS_TYPE" \
  --downstream-activation "${DOWNSTREAM_ACTIVATION:-linear}" \
  --output-activation "$OUTPUT_ACTIVATION" \
  --sal-update-variant "$SAL_UPDATE_VARIANT" \
  --lr-w-ratio "$LR_W_RATIO" \
  --lr-v-ratio "$LR_V_RATIO" \
  --lr-bar-w-ratio "$LR_BAR_W_RATIO" \
  --lr-bar-v-ratio "$LR_BAR_V_RATIO" \
  --update-clip "$UPDATE_CLIP" \
  --run-name "$RUN_NAME" \
  --data-root "$DATA_ROOT" \
  --output-dir "$OUTPUT_ROOT"
