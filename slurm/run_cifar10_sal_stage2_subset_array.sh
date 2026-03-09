#!/bin/bash
#SBATCH --job-name=sal_stage2_sub
#SBATCH --partition=ou_bcs_normal
#SBATCH --time=00:30:00
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --array=0-5%3
#SBATCH --output=/orcd/data/tpoggio/001/cheungb/Projects/self_assemble/logs/%x_%A_%a.out
#SBATCH --error=/orcd/data/tpoggio/001/cheungb/Projects/self_assemble/logs/%x_%A_%a.err

set -euo pipefail

PROJECT_ROOT=${PROJECT_ROOT:-/orcd/data/tpoggio/001/cheungb/Projects/self_assemble}
DATA_ROOT=${DATA_ROOT:-${PROJECT_ROOT}/data}
OUTPUT_ROOT=${OUTPUT_ROOT:-/orcd/scratch/bcs/001/$USER/self_assemble}
CONDA_ENV=${CONDA_ENV:-resnet-cifar10}

EPOCHS=${EPOCHS:-60}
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
  "control 0 1.0 1.0"
  "r10_w0_bw2 10 0.0 2.0"
  "r10_w0_bw4 10 0.0 4.0"
  "r20_w0_bw2 20 0.0 2.0"
  "r20_w0_bw4 20 0.0 4.0"
  "r10_w025_bw2 10 0.25 2.0"
)

TASK=${SLURM_ARRAY_TASK_ID:-0}
if [ "$TASK" -ge "${#CONFIGS[@]}" ]; then
  echo "TASK=$TASK out of range"
  exit 1
fi

read -r LABEL STAGE2_RAMP_EPOCHS STAGE2_W_START_SCALE STAGE2_BAR_W_START_SCALE <<< "${CONFIGS[$TASK]}"
RUN_NAME="sal_stage2sub_job${SLURM_ARRAY_JOB_ID}_task${TASK}_${LABEL}_seed${SEED}"

echo "Config: task=$TASK label=$LABEL stage2_ramp_epochs=$STAGE2_RAMP_EPOCHS stage2_w_start_scale=$STAGE2_W_START_SCALE stage2_bar_w_start_scale=$STAGE2_BAR_W_START_SCALE alpha_bar_v=0.75"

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
  --forward-init-scale 0.05 \
  --feedback-init-scale 1.0 \
  --bar-w-init-scale 80.0 \
  --sgd-like-alpha 0.0 \
  --sgd-like-alpha-v 0.0 \
  --sgd-like-alpha-bar-w 0.0 \
  --sgd-like-alpha-bar-v 0.75 \
  --base-lr 0.005 \
  --weight-decay "$WEIGHT_DECAY" \
  --loss-type ce \
  --downstream-activation linear \
  --output-activation linear \
  --sal-update-variant equation \
  --lr-w-ratio 0.25 \
  --lr-v-ratio 0.01 \
  --lr-bar-w-ratio 5.0 \
  --lr-bar-v-ratio 0.01 \
  --update-clip 0.005 \
  --stage1-epochs 5 \
  --stage1-w-scale 0.0 \
  --stage1-v-scale 1.0 \
  --stage1-bar-w-scale 10.0 \
  --stage1-bar-v-scale 1.0 \
  --stage2-ramp-epochs "$STAGE2_RAMP_EPOCHS" \
  --stage2-w-start-scale "$STAGE2_W_START_SCALE" \
  --stage2-v-start-scale 1.0 \
  --stage2-bar-w-start-scale "$STAGE2_BAR_W_START_SCALE" \
  --stage2-bar-v-start-scale 1.0 \
  --run-name "$RUN_NAME" \
  --data-root "$DATA_ROOT" \
  --output-dir "$OUTPUT_ROOT" \
  --log-every "$LOG_EVERY"
