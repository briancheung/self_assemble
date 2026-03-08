#!/bin/bash
#SBATCH --job-name=sal_rand_stage1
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

EPOCHS=${EPOCHS:-20}
SEED=${SEED:-0}
BATCH_SIZE=${BATCH_SIZE:-256}
NUM_WORKERS=${NUM_WORKERS:-8}
TRAIN_SUBSET=${TRAIN_SUBSET:-2000}
TEST_SUBSET=${TEST_SUBSET:-1000}
BASE_LR=${BASE_LR:-0.01}
WEIGHT_DECAY=${WEIGHT_DECAY:-0.0}
LOSS_TYPE=${LOSS_TYPE:-ce}
DOWNSTREAM_ACTIVATION=${DOWNSTREAM_ACTIVATION:-linear}
OUTPUT_ACTIVATION=${OUTPUT_ACTIVATION:-linear}
SAL_UPDATE_VARIANT=${SAL_UPDATE_VARIANT:-equation}
LR_W_RATIO=${LR_W_RATIO:-1.0}
LR_V_RATIO=${LR_V_RATIO:-0.05}
LR_BAR_W_RATIO=${LR_BAR_W_RATIO:-0.5}
LR_BAR_V_RATIO=${LR_BAR_V_RATIO:-0.5}
UPDATE_CLIP=${UPDATE_CLIP:-0.005}
WEIGHT_CLIP=${WEIGHT_CLIP:-1.0}
LOG_EVERY=${LOG_EVERY:-50}
INIT_SCALE=${INIT_SCALE:-1.0}
FEEDBACK_INIT_SCALE=${FEEDBACK_INIT_SCALE:-0.5}
FORWARD_INIT_DIST=${FORWARD_INIT_DIST:-gaussian}
FEEDBACK_INIT_DIST=${FEEDBACK_INIT_DIST:-orthogonal}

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
FORWARD_INIT_SCALES=(0.1 0.2)
STAGE1_PROFILES=(
  "5 0.0 10.0 10.0 10.0"
  "10 0.0 20.0 20.0 20.0"
)
RENORMS=(none fro_init)

TASK=${SLURM_ARRAY_TASK_ID:-0}
N_DEPTH=${#DEPTHS[@]}
N_FORWARD=${#FORWARD_INIT_SCALES[@]}
N_STAGE1=${#STAGE1_PROFILES[@]}
N_RENORM=${#RENORMS[@]}
TOTAL=$((N_DEPTH * N_FORWARD * N_STAGE1 * N_RENORM))

if [ "$TASK" -ge "$TOTAL" ]; then
  echo "TASK=$TASK out of range TOTAL=$TOTAL"
  exit 1
fi

tmp=$TASK
renorm_idx=$((tmp % N_RENORM)); tmp=$((tmp / N_RENORM))
stage1_idx=$((tmp % N_STAGE1)); tmp=$((tmp / N_STAGE1))
forward_idx=$((tmp % N_FORWARD)); tmp=$((tmp / N_FORWARD))
depth_idx=$((tmp % N_DEPTH))

DEPTH=${DEPTHS[$depth_idx]}
FORWARD_INIT_SCALE=${FORWARD_INIT_SCALES[$forward_idx]}
FEEDBACK_RENORM=${RENORMS[$renorm_idx]}
read -r STAGE1_EPOCHS STAGE1_W_SCALE STAGE1_V_SCALE STAGE1_BAR_W_SCALE STAGE1_BAR_V_SCALE <<< "${STAGE1_PROFILES[$stage1_idx]}"

RUN_NAME="sal_randstage1_job${SLURM_ARRAY_JOB_ID}_task${TASK}_d${DEPTH}_fw${FORWARD_INIT_SCALE}_r${FEEDBACK_RENORM}_p${stage1_idx}_seed${SEED}"

echo "Config: task=$TASK depth=$DEPTH fw=$FORWARD_INIT_SCALE fb=$FEEDBACK_INIT_SCALE renorm=$FEEDBACK_RENORM stage1=($STAGE1_EPOCHS,$STAGE1_W_SCALE,$STAGE1_V_SCALE,$STAGE1_BAR_W_SCALE,$STAGE1_BAR_V_SCALE)"

python -u experiments/cifar10_train.py \
  --method sal \
  --seed "$SEED" \
  --epochs "$EPOCHS" \
  --batch-size "$BATCH_SIZE" \
  --num-workers "$NUM_WORKERS" \
  --train-subset "$TRAIN_SUBSET" \
  --test-subset "$TEST_SUBSET" \
  --depth "$DEPTH" \
  --hidden-width 200 \
  --downstream-width 200 \
  --input-normalization "${INPUT_NORMALIZATION:-standard}" \
  --downstream-layout "${DOWNSTREAM_LAYOUT:-aligned}" \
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
  --downstream-activation "$DOWNSTREAM_ACTIVATION" \
  --output-activation "$OUTPUT_ACTIVATION" \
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
  --run-name "$RUN_NAME" \
  --data-root "$DATA_ROOT" \
  --output-dir "$OUTPUT_ROOT" \
  --log-every "$LOG_EVERY"
