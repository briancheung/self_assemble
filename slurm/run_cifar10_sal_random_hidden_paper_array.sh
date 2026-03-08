#!/bin/bash
#SBATCH --job-name=sal_rand_hidden_paper
#SBATCH --partition=ou_bcs_normal
#SBATCH --time=00:20:00
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --array=0-5%4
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
BASE_LR=${BASE_LR:-0.01}
WEIGHT_DECAY=${WEIGHT_DECAY:-0.0}
LOSS_TYPE=${LOSS_TYPE:-ce}
SAL_UPDATE_VARIANT=${SAL_UPDATE_VARIANT:-equation}
UPDATE_CLIP=${UPDATE_CLIP:-0.005}
WEIGHT_CLIP=${WEIGHT_CLIP:-1.0}
LOG_EVERY=${LOG_EVERY:-50}
INIT_SCALE=${INIT_SCALE:-1.0}
FORWARD_INIT_DIST=${FORWARD_INIT_DIST:-gaussian}
FORWARD_INIT_SCALE=${FORWARD_INIT_SCALE:-0.1}
FEEDBACK_INIT_DIST=${FEEDBACK_INIT_DIST:-orthogonal}
FEEDBACK_INIT_SCALE=${FEEDBACK_INIT_SCALE:-0.5}
FORWARD_MODULATION=${FORWARD_MODULATION:-one_step}
FORWARD_MODULATION_STEPS=${FORWARD_MODULATION_STEPS:-1}
MODULATION_STRENGTH=${MODULATION_STRENGTH:-1.0}

STAGE1_EPOCHS=${STAGE1_EPOCHS:-5}
STAGE1_W_SCALE=${STAGE1_W_SCALE:-0.0}
STAGE1_V_SCALE=${STAGE1_V_SCALE:-10.0}
STAGE1_BAR_W_SCALE=${STAGE1_BAR_W_SCALE:-10.0}
STAGE1_BAR_V_SCALE=${STAGE1_BAR_V_SCALE:-10.0}
STAGE2_RAMP_EPOCHS=${STAGE2_RAMP_EPOCHS:-10}
STAGE2_W_START_SCALE=${STAGE2_W_START_SCALE:-0.1}
STAGE2_V_START_SCALE=${STAGE2_V_START_SCALE:-5.0}
STAGE2_BAR_W_START_SCALE=${STAGE2_BAR_W_START_SCALE:-5.0}
STAGE2_BAR_V_START_SCALE=${STAGE2_BAR_V_START_SCALE:-5.0}
STAGE3_EPOCH=${STAGE3_EPOCH:-22}
STAGE3_W_SCALE=${STAGE3_W_SCALE:-0.25}
STAGE3_V_SCALE=${STAGE3_V_SCALE:-1.0}
STAGE3_BAR_W_SCALE=${STAGE3_BAR_W_SCALE:-1.0}
STAGE3_BAR_V_SCALE=${STAGE3_BAR_V_SCALE:-1.0}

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

WIDTHS=(600 800)
LR_FAMILIES=(
  "0.5 0.05 0.5 0.5 current"
  "0.1 0.5 0.5 1.0 paper_sloww"
  "0.05 0.5 1.0 1.0 paper_slowerw"
)

TASK=${SLURM_ARRAY_TASK_ID:-0}
N_WIDTH=${#WIDTHS[@]}
N_FAMILY=${#LR_FAMILIES[@]}
TOTAL=$((N_WIDTH * N_FAMILY))

if [ "$TASK" -ge "$TOTAL" ]; then
  echo "TASK=$TASK out of range TOTAL=$TOTAL"
  exit 1
fi

tmp=$TASK
family_idx=$((tmp % N_FAMILY)); tmp=$((tmp / N_FAMILY))
width_idx=$((tmp % N_WIDTH))

DOWNSTREAM_WIDTH=${WIDTHS[$width_idx]}
read -r LR_W_RATIO LR_V_RATIO LR_BAR_W_RATIO LR_BAR_V_RATIO FAMILY_NAME <<< "${LR_FAMILIES[$family_idx]}"

RUN_NAME="sal_randhiddenpaper_job${SLURM_ARRAY_JOB_ID}_task${TASK}_dw${DOWNSTREAM_WIDTH}_${FAMILY_NAME}_seed${SEED}"

echo "Config: task=$TASK width=$DOWNSTREAM_WIDTH family=$FAMILY_NAME lr=($LR_W_RATIO,$LR_V_RATIO,$LR_BAR_W_RATIO,$LR_BAR_V_RATIO)"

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
  --downstream-layout hidden \
  --init-mode random \
  --init-dist gaussian \
  --forward-init-dist "$FORWARD_INIT_DIST" \
  --feedback-init-dist "$FEEDBACK_INIT_DIST" \
  --init-scale "$INIT_SCALE" \
  --forward-init-scale "$FORWARD_INIT_SCALE" \
  --feedback-init-scale "$FEEDBACK_INIT_SCALE" \
  --sgd-like-alpha 0.0 \
  --feedback-renorm none \
  --base-lr "$BASE_LR" \
  --weight-decay "$WEIGHT_DECAY" \
  --loss-type "$LOSS_TYPE" \
  --downstream-activation linear \
  --output-activation linear \
  --forward-modulation "$FORWARD_MODULATION" \
  --modulation-strength "$MODULATION_STRENGTH" \
  --forward-modulation-steps "$FORWARD_MODULATION_STEPS" \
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
  --stage3-epoch "$STAGE3_EPOCH" \
  --stage3-w-scale "$STAGE3_W_SCALE" \
  --stage3-v-scale "$STAGE3_V_SCALE" \
  --stage3-bar-w-scale "$STAGE3_BAR_W_SCALE" \
  --stage3-bar-v-scale "$STAGE3_BAR_V_SCALE" \
  --run-name "$RUN_NAME" \
  --data-root "$DATA_ROOT" \
  --output-dir "$OUTPUT_ROOT" \
  --log-every "$LOG_EVERY"
