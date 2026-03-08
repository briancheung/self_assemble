#!/bin/bash
#SBATCH --job-name=sal_tune
#SBATCH --partition=ou_bcs_normal
#SBATCH --time=04:00:00
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --array=0-63%8
#SBATCH --output=/orcd/data/tpoggio/001/cheungb/Projects/self_assemble/logs/%x_%A_%a.out
#SBATCH --error=/orcd/data/tpoggio/001/cheungb/Projects/self_assemble/logs/%x_%A_%a.err

set -euo pipefail

PROJECT_ROOT=${PROJECT_ROOT:-/orcd/data/tpoggio/001/cheungb/Projects/self_assemble}
DATA_ROOT=${DATA_ROOT:-${PROJECT_ROOT}/data}
OUTPUT_ROOT=${OUTPUT_ROOT:-/orcd/scratch/bcs/001/$USER/self_assemble}
CONDA_ENV=${CONDA_ENV:-resnet-cifar10}

EPOCHS=${EPOCHS:-20}
SEED=${SEED:-0}
BATCH_SIZE=${BATCH_SIZE:-256}
NUM_WORKERS=${NUM_WORKERS:-8}

export HF_HOME=${HF_HOME:-/orcd/scratch/bcs/001/$USER/.cache/huggingface}
export TORCH_HOME=${TORCH_HOME:-/orcd/scratch/bcs/001/$USER/.cache/torch}
export CONDA_PKGS_DIRS=${CONDA_PKGS_DIRS:-/orcd/scratch/bcs/001/$USER/.conda/pkgs}

/bin/mkdir -p "$PROJECT_ROOT/logs" "$DATA_ROOT" "$OUTPUT_ROOT"

set +u
source "$HOME/miniconda3/etc/profile.d/conda.sh"
set -u
conda activate "$CONDA_ENV"

cd "$PROJECT_ROOT"

BASE_LRS=(1e-4 3e-4 1e-3 3e-3)
INIT_SCALES=(0.3 0.5)
CLIPS=(0.05 0.1)
RATIO_SETS=(
  "1.0 0.1 1.0 1.0"
  "0.5 0.1 1.0 2.0"
  "0.2 0.05 0.5 1.0"
  "1.0 0.5 2.0 1.0"
)

TASK=${SLURM_ARRAY_TASK_ID:-0}
N_BASE=${#BASE_LRS[@]}
N_INIT=${#INIT_SCALES[@]}
N_CLIP=${#CLIPS[@]}
N_RATIO=${#RATIO_SETS[@]}
TOTAL=$((N_BASE * N_INIT * N_CLIP * N_RATIO))

if [ "$TASK" -ge "$TOTAL" ]; then
  echo "TASK=$TASK out of range TOTAL=$TOTAL"
  exit 1
fi

tmp=$TASK
ratio_idx=$((tmp % N_RATIO)); tmp=$((tmp / N_RATIO))
clip_idx=$((tmp % N_CLIP)); tmp=$((tmp / N_CLIP))
init_idx=$((tmp % N_INIT)); tmp=$((tmp / N_INIT))
base_idx=$((tmp % N_BASE))

BASE_LR=${BASE_LRS[$base_idx]}
INIT_SCALE=${INIT_SCALES[$init_idx]}
UPDATE_CLIP=${CLIPS[$clip_idx]}
read -r LR_W_RATIO LR_V_RATIO LR_BAR_W_RATIO LR_BAR_V_RATIO <<< "${RATIO_SETS[$ratio_idx]}"

RUN_NAME="sal_tune_job${SLURM_ARRAY_JOB_ID}_task${TASK}_lr${BASE_LR}_init${INIT_SCALE}_clip${UPDATE_CLIP}_r${ratio_idx}_seed${SEED}"

echo "Running config: task=$TASK base_lr=$BASE_LR init_scale=$INIT_SCALE clip=$UPDATE_CLIP ratios=($LR_W_RATIO,$LR_V_RATIO,$LR_BAR_W_RATIO,$LR_BAR_V_RATIO)"

python -u experiments/cifar10_train.py \
  --method sal \
  --seed "$SEED" \
  --epochs "$EPOCHS" \
  --batch-size "$BATCH_SIZE" \
  --num-workers "$NUM_WORKERS" \
  --depth 5 \
  --hidden-width 200 \
  --downstream-width 200 \
  --init-mode "${INIT_MODE:-random}" \
  --init-scale "$INIT_SCALE" \
  --base-lr "$BASE_LR" \
  --weight-decay "${WEIGHT_DECAY:-0.0005}" \
  --loss-type "${LOSS_TYPE:-ce}" \
  --downstream-activation "${DOWNSTREAM_ACTIVATION:-linear}" \
  --output-activation "${OUTPUT_ACTIVATION:-linear}" \
  --sal-update-variant "${SAL_UPDATE_VARIANT:-equation}" \
  --lr-w-ratio "$LR_W_RATIO" \
  --lr-v-ratio "$LR_V_RATIO" \
  --lr-bar-w-ratio "$LR_BAR_W_RATIO" \
  --lr-bar-v-ratio "$LR_BAR_V_RATIO" \
  --update-clip "$UPDATE_CLIP" \
  --run-name "$RUN_NAME" \
  --data-root "$DATA_ROOT" \
  --output-dir "$OUTPUT_ROOT"
