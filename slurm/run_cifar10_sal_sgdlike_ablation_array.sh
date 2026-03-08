#!/bin/bash
#SBATCH --job-name=sal_sgdlike_ablate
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
BASE_LR=${BASE_LR:-0.05}
WEIGHT_DECAY=${WEIGHT_DECAY:-0.0005}
LOSS_TYPE=${LOSS_TYPE:-ce}
SAL_UPDATE_VARIANT=${SAL_UPDATE_VARIANT:-equation}
LR_W_RATIO=${LR_W_RATIO:-1.0}
LR_V_RATIO=${LR_V_RATIO:-0.01}
LR_BAR_W_RATIO=${LR_BAR_W_RATIO:-0.01}
LR_BAR_V_RATIO=${LR_BAR_V_RATIO:-0.01}
LOG_EVERY=${LOG_EVERY:-50}
INIT_SCALE=${INIT_SCALE:-1.0}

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

ABLATIONS=(
  "1 1 1 all_structured"
  "0 1 1 no_v"
  "1 0 1 no_barw"
  "1 1 0 no_barv"
  "1 0 0 only_v"
  "0 1 0 only_barw"
  "0 0 1 only_barv"
  "0 0 0 all_random"
)

TASK=${SLURM_ARRAY_TASK_ID:-0}
if [ "$TASK" -ge "${#ABLATIONS[@]}" ]; then
  echo "TASK=$TASK out of range"
  exit 1
fi

read -r SGD_LIKE_ALPHA_V SGD_LIKE_ALPHA_BAR_W SGD_LIKE_ALPHA_BAR_V TAG <<< "${ABLATIONS[$TASK]}"
RUN_NAME="sal_sgdlikeablate_job${SLURM_ARRAY_JOB_ID}_task${TASK}_${TAG}_seed${SEED}"

echo "Config: task=$TASK tag=$TAG v=$SGD_LIKE_ALPHA_V barw=$SGD_LIKE_ALPHA_BAR_W barv=$SGD_LIKE_ALPHA_BAR_V"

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
  --init-scale "$INIT_SCALE" \
  --sgd-like-alpha 0.0 \
  --sgd-like-alpha-v "$SGD_LIKE_ALPHA_V" \
  --sgd-like-alpha-bar-w "$SGD_LIKE_ALPHA_BAR_W" \
  --sgd-like-alpha-bar-v "$SGD_LIKE_ALPHA_BAR_V" \
  --base-lr "$BASE_LR" \
  --weight-decay "$WEIGHT_DECAY" \
  --loss-type "$LOSS_TYPE" \
  --downstream-activation linear \
  --output-activation linear \
  --sal-update-variant "$SAL_UPDATE_VARIANT" \
  --lr-w-ratio "$LR_W_RATIO" \
  --lr-v-ratio "$LR_V_RATIO" \
  --lr-bar-w-ratio "$LR_BAR_W_RATIO" \
  --lr-bar-v-ratio "$LR_BAR_V_RATIO" \
  --run-name "$RUN_NAME" \
  --data-root "$DATA_ROOT" \
  --output-dir "$OUTPUT_ROOT" \
  --log-every "$LOG_EVERY"
