#!/bin/bash
#SBATCH --job-name=sal_cifar10
#SBATCH --partition=ou_bcs_normal
#SBATCH --time=12:00:00
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --output=/orcd/data/tpoggio/001/cheungb/Projects/self_assemble/logs/%x_%j.out
#SBATCH --error=/orcd/data/tpoggio/001/cheungb/Projects/self_assemble/logs/%x_%j.err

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

echo "Host: $(hostname)"
echo "Job: ${SLURM_JOB_ID:-none}"
nvidia-smi -L || true

DEFAULT_RUN_NAME="sal_cifar10_seed${SEED:-0}_job${SLURM_JOB_ID}"
if [ -n "${RUN_NAME_TAG:-}" ]; then
  DEFAULT_RUN_NAME="${RUN_NAME_TAG}_seed${SEED:-0}_job${SLURM_JOB_ID}"
fi
RUN_NAME=${RUN_NAME:-$DEFAULT_RUN_NAME}
RUN_OUTPUT_DIR="$OUTPUT_ROOT/$RUN_NAME"

echo "Run name: $RUN_NAME"
echo "Metrics path: $RUN_OUTPUT_DIR/metrics.json"

EXTRA_ARGS=()
if [ -n "${UPDATE_CLIP:-}" ]; then
  EXTRA_ARGS+=(--update-clip "$UPDATE_CLIP")
fi
if [ -n "${WEIGHT_CLIP:-}" ]; then
  EXTRA_ARGS+=(--weight-clip "$WEIGHT_CLIP")
fi
if [ -n "${FORWARD_INIT_DIST:-}" ]; then
  EXTRA_ARGS+=(--forward-init-dist "$FORWARD_INIT_DIST")
fi
if [ -n "${FEEDBACK_INIT_DIST:-}" ]; then
  EXTRA_ARGS+=(--feedback-init-dist "$FEEDBACK_INIT_DIST")
fi
if [ -n "${FORWARD_INIT_SCALE:-}" ]; then
  EXTRA_ARGS+=(--forward-init-scale "$FORWARD_INIT_SCALE")
fi
if [ -n "${FEEDBACK_INIT_SCALE:-}" ]; then
  EXTRA_ARGS+=(--feedback-init-scale "$FEEDBACK_INIT_SCALE")
fi
if [ -n "${BAR_W_INIT_SCALE:-}" ]; then
  EXTRA_ARGS+=(--bar-w-init-scale "$BAR_W_INIT_SCALE")
fi
if [ -n "${BAR_V_INIT_SCALE:-}" ]; then
  EXTRA_ARGS+=(--bar-v-init-scale "$BAR_V_INIT_SCALE")
fi
if [ -n "${SGD_LIKE_ALPHA:-}" ]; then
  EXTRA_ARGS+=(--sgd-like-alpha "$SGD_LIKE_ALPHA")
fi
if [ -n "${SGD_LIKE_ALPHA_V:-}" ]; then
  EXTRA_ARGS+=(--sgd-like-alpha-v "$SGD_LIKE_ALPHA_V")
fi
if [ -n "${SGD_LIKE_ALPHA_BAR_W:-}" ]; then
  EXTRA_ARGS+=(--sgd-like-alpha-bar-w "$SGD_LIKE_ALPHA_BAR_W")
fi
if [ -n "${SGD_LIKE_ALPHA_BAR_V:-}" ]; then
  EXTRA_ARGS+=(--sgd-like-alpha-bar-v "$SGD_LIKE_ALPHA_BAR_V")
fi
if [ -n "${FEEDBACK_RENORM:-}" ]; then
  EXTRA_ARGS+=(--feedback-renorm "$FEEDBACK_RENORM")
fi
if [ -n "${STAGE1_EPOCHS:-}" ]; then
  EXTRA_ARGS+=(--stage1-epochs "$STAGE1_EPOCHS")
fi
if [ -n "${STAGE1_W_SCALE:-}" ]; then
  EXTRA_ARGS+=(--stage1-w-scale "$STAGE1_W_SCALE")
fi
if [ -n "${STAGE1_V_SCALE:-}" ]; then
  EXTRA_ARGS+=(--stage1-v-scale "$STAGE1_V_SCALE")
fi
if [ -n "${STAGE1_BAR_W_SCALE:-}" ]; then
  EXTRA_ARGS+=(--stage1-bar-w-scale "$STAGE1_BAR_W_SCALE")
fi
if [ -n "${STAGE1_BAR_V_SCALE:-}" ]; then
  EXTRA_ARGS+=(--stage1-bar-v-scale "$STAGE1_BAR_V_SCALE")
fi
if [ -n "${STAGE2_RAMP_EPOCHS:-}" ]; then
  EXTRA_ARGS+=(--stage2-ramp-epochs "$STAGE2_RAMP_EPOCHS")
fi
if [ -n "${STAGE2_W_START_SCALE:-}" ]; then
  EXTRA_ARGS+=(--stage2-w-start-scale "$STAGE2_W_START_SCALE")
fi
if [ -n "${STAGE2_V_START_SCALE:-}" ]; then
  EXTRA_ARGS+=(--stage2-v-start-scale "$STAGE2_V_START_SCALE")
fi
if [ -n "${STAGE2_BAR_W_START_SCALE:-}" ]; then
  EXTRA_ARGS+=(--stage2-bar-w-start-scale "$STAGE2_BAR_W_START_SCALE")
fi
if [ -n "${STAGE2_BAR_V_START_SCALE:-}" ]; then
  EXTRA_ARGS+=(--stage2-bar-v-start-scale "$STAGE2_BAR_V_START_SCALE")
fi
if [ -n "${STAGE3_EPOCH:-}" ]; then
  EXTRA_ARGS+=(--stage3-epoch "$STAGE3_EPOCH")
fi
if [ -n "${STAGE3_W_SCALE:-}" ]; then
  EXTRA_ARGS+=(--stage3-w-scale "$STAGE3_W_SCALE")
fi
if [ -n "${STAGE3_V_SCALE:-}" ]; then
  EXTRA_ARGS+=(--stage3-v-scale "$STAGE3_V_SCALE")
fi
if [ -n "${STAGE3_BAR_W_SCALE:-}" ]; then
  EXTRA_ARGS+=(--stage3-bar-w-scale "$STAGE3_BAR_W_SCALE")
fi
if [ -n "${STAGE3_BAR_V_SCALE:-}" ]; then
  EXTRA_ARGS+=(--stage3-bar-v-scale "$STAGE3_BAR_V_SCALE")
fi
if [ -n "${STAGE3_UPDATE_CLIP:-}" ]; then
  EXTRA_ARGS+=(--stage3-update-clip "$STAGE3_UPDATE_CLIP")
fi
if [ -n "${STAGE4_EPOCH:-}" ]; then
  EXTRA_ARGS+=(--stage4-epoch "$STAGE4_EPOCH")
fi
if [ -n "${STAGE4_W_SCALE:-}" ]; then
  EXTRA_ARGS+=(--stage4-w-scale "$STAGE4_W_SCALE")
fi
if [ -n "${STAGE4_V_SCALE:-}" ]; then
  EXTRA_ARGS+=(--stage4-v-scale "$STAGE4_V_SCALE")
fi
if [ -n "${STAGE4_BAR_W_SCALE:-}" ]; then
  EXTRA_ARGS+=(--stage4-bar-w-scale "$STAGE4_BAR_W_SCALE")
fi
if [ -n "${STAGE4_BAR_V_SCALE:-}" ]; then
  EXTRA_ARGS+=(--stage4-bar-v-scale "$STAGE4_BAR_V_SCALE")
fi
if [ -n "${STAGE4_UPDATE_CLIP:-}" ]; then
  EXTRA_ARGS+=(--stage4-update-clip "$STAGE4_UPDATE_CLIP")
fi
if [ -n "${STAGE4_SGD_LIKE_ALPHA_BAR_W:-}" ]; then
  EXTRA_ARGS+=(--stage4-sgd-like-alpha-bar-w "$STAGE4_SGD_LIKE_ALPHA_BAR_W")
fi
if [ -n "${WARMUP_EPOCHS:-}" ]; then
  EXTRA_ARGS+=(--warmup-epochs "$WARMUP_EPOCHS")
fi
if [ -n "${WARMUP_W_SCALE:-}" ]; then
  EXTRA_ARGS+=(--warmup-w-scale "$WARMUP_W_SCALE")
fi
if [ -n "${WARMUP_V_SCALE:-}" ]; then
  EXTRA_ARGS+=(--warmup-v-scale "$WARMUP_V_SCALE")
fi
if [ -n "${WARMUP_BAR_W_SCALE:-}" ]; then
  EXTRA_ARGS+=(--warmup-bar-w-scale "$WARMUP_BAR_W_SCALE")
fi
if [ -n "${WARMUP_BAR_V_SCALE:-}" ]; then
  EXTRA_ARGS+=(--warmup-bar-v-scale "$WARMUP_BAR_V_SCALE")
fi
if [ "${UPSTREAM_BIAS:-0}" = "1" ]; then
  EXTRA_ARGS+=(--upstream-bias)
fi
if [ -n "${TRAIN_SUBSET:-}" ]; then
  EXTRA_ARGS+=(--train-subset "$TRAIN_SUBSET")
fi
if [ -n "${TEST_SUBSET:-}" ]; then
  EXTRA_ARGS+=(--test-subset "$TEST_SUBSET")
fi

python -u experiments/cifar10_train.py \
  --method sal \
  --seed "${SEED:-0}" \
  --epochs "${EPOCHS:-50}" \
  --batch-size "${BATCH_SIZE:-256}" \
  --num-workers "${NUM_WORKERS:-8}" \
  --input-normalization "${INPUT_NORMALIZATION:-standard}" \
  --depth "${DEPTH:-5}" \
  --hidden-width "${HIDDEN_WIDTH:-200}" \
  --downstream-width "${DOWNSTREAM_WIDTH:-200}" \
  --downstream-layout "${DOWNSTREAM_LAYOUT:-aligned}" \
  --init-mode "${INIT_MODE:-random}" \
  --init-dist "${INIT_DIST:-gaussian}" \
  --init-scale "${INIT_SCALE:-1.0}" \
  --base-lr "${BASE_LR:-0.005}" \
  --weight-decay "${WEIGHT_DECAY:-0.0005}" \
  --loss-type "${LOSS_TYPE:-ce}" \
  --downstream-activation "${DOWNSTREAM_ACTIVATION:-linear}" \
  --output-activation "${OUTPUT_ACTIVATION:-linear}" \
  --forward-modulation "${FORWARD_MODULATION:-off}" \
  --modulation-strength "${MODULATION_STRENGTH:-1.0}" \
  --forward-modulation-steps "${FORWARD_MODULATION_STEPS:-1}" \
  --sal-update-variant "${SAL_UPDATE_VARIANT:-equation}" \
  --lr-w-ratio "${LR_W_RATIO:-1.0}" \
  --lr-v-ratio "${LR_V_RATIO:-0.5}" \
  --lr-bar-w-ratio "${LR_BAR_W_RATIO:-2.0}" \
  --lr-bar-v-ratio "${LR_BAR_V_RATIO:-1.0}" \
  --run-name "$RUN_NAME" \
  --data-root "$DATA_ROOT" \
  --output-dir "$OUTPUT_ROOT" \
  --log-every "${LOG_EVERY:-50}" \
  "${EXTRA_ARGS[@]}"
