#!/bin/bash
#SBATCH --job-name=sal_rand_xport
#SBATCH --partition=ou_bcs_normal
#SBATCH --time=00:30:00
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --array=0-15%4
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
NUM_WORKERS=${NUM_WORKERS:-4}
TRAIN_SUBSET=${TRAIN_SUBSET:-2000}
TEST_SUBSET=${TEST_SUBSET:-1000}
BASE_LR=${BASE_LR:-0.01}
WEIGHT_DECAY=${WEIGHT_DECAY:-0.0}
LOSS_TYPE=${LOSS_TYPE:-ce}
SAL_UPDATE_VARIANT=${SAL_UPDATE_VARIANT:-equation}
LR_W_RATIO=${LR_W_RATIO:-1.0}
LR_V_RATIO=${LR_V_RATIO:-0.05}
LR_BAR_W_RATIO=${LR_BAR_W_RATIO:-0.5}
LR_BAR_V_RATIO=${LR_BAR_V_RATIO:-0.5}
UPDATE_CLIP=${UPDATE_CLIP:-0.005}
WEIGHT_CLIP=${WEIGHT_CLIP:-1.0}
LOG_EVERY=${LOG_EVERY:-50}
INIT_SCALE=${INIT_SCALE:-1.0}
FORWARD_INIT_SCALE=${FORWARD_INIT_SCALE:-0.1}
FEEDBACK_INIT_SCALE=${FEEDBACK_INIT_SCALE:-0.5}
FORWARD_INIT_DIST=${FORWARD_INIT_DIST:-gaussian}
FEEDBACK_INIT_DIST=${FEEDBACK_INIT_DIST:-orthogonal}
STAGE1_EPOCHS=${STAGE1_EPOCHS:-5}
STAGE1_W_SCALE=${STAGE1_W_SCALE:-0.0}
STAGE1_V_SCALE=${STAGE1_V_SCALE:-10.0}
STAGE1_BAR_W_SCALE=${STAGE1_BAR_W_SCALE:-10.0}
STAGE1_BAR_V_SCALE=${STAGE1_BAR_V_SCALE:-10.0}
FEEDBACK_RENORM=${FEEDBACK_RENORM:-none}
DOWNSTREAM_LAYOUT=${DOWNSTREAM_LAYOUT:-aligned}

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

WIDTH_RATIOS=(1 2 4 8)
RAMP_PROFILES=(
  "10 0.1 5.0 5.0 5.0"
  "10 0.1 2.0 2.0 2.0"
)
MOD_PROFILES=(
  "off 1.0"
  "one_step 0.5"
)

TASK=${SLURM_ARRAY_TASK_ID:-0}
N_WIDTH=${#WIDTH_RATIOS[@]}
N_RAMP=${#RAMP_PROFILES[@]}
N_MOD=${#MOD_PROFILES[@]}
TOTAL=$((N_WIDTH * N_RAMP * N_MOD))

if [ "$TASK" -ge "$TOTAL" ]; then
  echo "TASK=$TASK out of range TOTAL=$TOTAL"
  exit 1
fi

tmp=$TASK
mod_idx=$((tmp % N_MOD)); tmp=$((tmp / N_MOD))
ramp_idx=$((tmp % N_RAMP)); tmp=$((tmp / N_RAMP))
width_idx=$((tmp % N_WIDTH))

WIDTH_RATIO=${WIDTH_RATIOS[$width_idx]}
DOWNSTREAM_WIDTH=$((200 * WIDTH_RATIO))
read -r STAGE2_RAMP_EPOCHS STAGE2_W_START_SCALE STAGE2_V_START_SCALE STAGE2_BAR_W_START_SCALE STAGE2_BAR_V_START_SCALE <<< "${RAMP_PROFILES[$ramp_idx]}"
read -r FORWARD_MODULATION MODULATION_STRENGTH <<< "${MOD_PROFILES[$mod_idx]}"

RUN_NAME="sal_randxport_job${SLURM_ARRAY_JOB_ID}_task${TASK}_layout${DOWNSTREAM_LAYOUT}_dw${DOWNSTREAM_WIDTH}_rp${ramp_idx}_mod${FORWARD_MODULATION}_seed${SEED}"

echo "Config: task=$TASK dw=$DOWNSTREAM_WIDTH ramp=($STAGE2_RAMP_EPOCHS,$STAGE2_W_START_SCALE,$STAGE2_V_START_SCALE,$STAGE2_BAR_W_START_SCALE,$STAGE2_BAR_V_START_SCALE) mod=($FORWARD_MODULATION,$MODULATION_STRENGTH)"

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
  --downstream-width "$DOWNSTREAM_WIDTH" \
  --input-normalization "${INPUT_NORMALIZATION:-standard}" \
  --downstream-layout "$DOWNSTREAM_LAYOUT" \
  --init-mode random \
  --init-dist "${INIT_DIST:-gaussian}" \
  --forward-init-dist "$FORWARD_INIT_DIST" \
  --feedback-init-dist "$FEEDBACK_INIT_DIST" \
  --init-scale "$INIT_SCALE" \
  --forward-init-scale "$FORWARD_INIT_SCALE" \
  --feedback-init-scale "$FEEDBACK_INIT_SCALE" \
  --sgd-like-alpha 0.0 \
  --feedback-renorm "$FEEDBACK_RENORM" \
  --base-lr "$BASE_LR" \
  --weight-decay "$WEIGHT_DECAY" \
  --loss-type "$LOSS_TYPE" \
  --downstream-activation "${DOWNSTREAM_ACTIVATION:-linear}" \
  --output-activation "${OUTPUT_ACTIVATION:-linear}" \
  --forward-modulation "$FORWARD_MODULATION" \
  --modulation-strength "$MODULATION_STRENGTH" \
  --sal-update-variant "$SAL_UPDATE_VARIANT" \
  --lr-w-ratio "$LR_W_RATIO" \
  --lr-v-ratio "$LR_V_RATIO" \
  --lr-bar-w-ratio "$LR_BAR_W_RATIO" \
  --lr-bar-v-ratio "$LR_BAR_V_RATIO" \
  --update-clip "$UPDATE_CLIP" \
  --weight-clip "$WEIGHT_CLIP" \
  --stage1-epochs "$STAGE1_EPOCHS" \
  --stage1-w-scale "$STAGE1_W_SCALE" \
  --stage1-v-scale "$STAGE1_V_SCALE" \
  --stage1-bar-w-scale "$STAGE1_BAR_W_SCALE" \
  --stage1-bar-v-scale "$STAGE1_BAR_V_SCALE" \
  --stage2-ramp-epochs "$STAGE2_RAMP_EPOCHS" \
  --stage2-w-start-scale "$STAGE2_W_START_SCALE" \
  --stage2-v-start-scale "$STAGE2_V_START_SCALE" \
  --stage2-bar-w-start-scale "$STAGE2_BAR_W_START_SCALE" \
  --stage2-bar-v-start-scale "$STAGE2_BAR_V_START_SCALE" \
  --run-name "$RUN_NAME" \
  --data-root "$DATA_ROOT" \
  --output-dir "$OUTPUT_ROOT" \
  --log-every "$LOG_EVERY"
