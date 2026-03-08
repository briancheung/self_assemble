#!/bin/bash
#SBATCH --job-name=sal_rand_recover
#SBATCH --partition=ou_bcs_normal
#SBATCH --time=04:00:00
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --array=0-35%6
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
UPDATE_CLIP=${UPDATE_CLIP:-0.01}
WEIGHT_CLIP=${WEIGHT_CLIP:-1.0}
LOG_EVERY=${LOG_EVERY:-50}
INIT_SCALE=${INIT_SCALE:-1.0}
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

FORWARD_INIT_SCALES=(0.05 0.1 0.2)
FEEDBACK_INIT_SCALES=(0.5 1.0)
SGD_LIKE_ALPHAS=(0.0 0.25 0.5)
WARMUP_PROFILES=(
  "0 1.0 1.0 1.0 1.0"
  "8 0.1 4.0 4.0 4.0"
)

TASK=${SLURM_ARRAY_TASK_ID:-0}
N_FORWARD=${#FORWARD_INIT_SCALES[@]}
N_FEEDBACK=${#FEEDBACK_INIT_SCALES[@]}
N_ALPHA=${#SGD_LIKE_ALPHAS[@]}
N_WARMUP=${#WARMUP_PROFILES[@]}
TOTAL=$((N_FORWARD * N_FEEDBACK * N_ALPHA * N_WARMUP))

if [ "$TASK" -ge "$TOTAL" ]; then
  echo "TASK=$TASK out of range TOTAL=$TOTAL"
  exit 1
fi

tmp=$TASK
warmup_idx=$((tmp % N_WARMUP)); tmp=$((tmp / N_WARMUP))
alpha_idx=$((tmp % N_ALPHA)); tmp=$((tmp / N_ALPHA))
feedback_idx=$((tmp % N_FEEDBACK)); tmp=$((tmp / N_FEEDBACK))
forward_idx=$((tmp % N_FORWARD))

FORWARD_INIT_SCALE=${FORWARD_INIT_SCALES[$forward_idx]}
FEEDBACK_INIT_SCALE=${FEEDBACK_INIT_SCALES[$feedback_idx]}
SGD_LIKE_ALPHA=${SGD_LIKE_ALPHAS[$alpha_idx]}
read -r WARMUP_EPOCHS WARMUP_W_SCALE WARMUP_V_SCALE WARMUP_BAR_W_SCALE WARMUP_BAR_V_SCALE <<< "${WARMUP_PROFILES[$warmup_idx]}"

RUN_NAME="sal_randrecover_job${SLURM_ARRAY_JOB_ID}_task${TASK}_fw${FORWARD_INIT_SCALE}_fb${FEEDBACK_INIT_SCALE}_a${SGD_LIKE_ALPHA}_p${warmup_idx}_seed${SEED}"

echo "Config: task=$TASK fw=$FORWARD_INIT_SCALE fb=$FEEDBACK_INIT_SCALE alpha=$SGD_LIKE_ALPHA warmup=($WARMUP_EPOCHS,$WARMUP_W_SCALE,$WARMUP_V_SCALE,$WARMUP_BAR_W_SCALE,$WARMUP_BAR_V_SCALE)"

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
  --input-normalization "${INPUT_NORMALIZATION:-standard}" \
  --downstream-layout "${DOWNSTREAM_LAYOUT:-aligned}" \
  --init-mode random \
  --init-dist "${INIT_DIST:-gaussian}" \
  --forward-init-dist "$FORWARD_INIT_DIST" \
  --feedback-init-dist "$FEEDBACK_INIT_DIST" \
  --init-scale "$INIT_SCALE" \
  --forward-init-scale "$FORWARD_INIT_SCALE" \
  --feedback-init-scale "$FEEDBACK_INIT_SCALE" \
  --sgd-like-alpha "$SGD_LIKE_ALPHA" \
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
  --warmup-epochs "$WARMUP_EPOCHS" \
  --warmup-w-scale "$WARMUP_W_SCALE" \
  --warmup-v-scale "$WARMUP_V_SCALE" \
  --warmup-bar-w-scale "$WARMUP_BAR_W_SCALE" \
  --warmup-bar-v-scale "$WARMUP_BAR_V_SCALE" \
  --run-name "$RUN_NAME" \
  --data-root "$DATA_ROOT" \
  --output-dir "$OUTPUT_ROOT" \
  --log-every "$LOG_EVERY"
