#!/bin/bash
#SBATCH --job-name=sal_barv_paper
#SBATCH --partition=ou_bcs_normal
#SBATCH --time=00:25:00
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --array=0-5%3
#SBATCH --output=/orcd/data/tpoggio/001/cheungb/Projects/self_assemble/logs/%x_%A_%a.out
#SBATCH --error=/orcd/data/tpoggio/001/cheungb/Projects/self_assemble/logs/%x_%A_%a.err

set -euo pipefail

PROJECT_ROOT=${PROJECT_ROOT:-/orcd/data/tpoggio/001/cheungb/Projects/self_assemble}
DATA_ROOT=${DATA_ROOT:-${PROJECT_ROOT}/data}
OUTPUT_ROOT=${OUTPUT_ROOT:-/orcd/scratch/bcs/001/$USER/self_assemble}
CONDA_ENV=${CONDA_ENV:-resnet-cifar10}

EPOCHS=${EPOCHS:-200}
SEED=${SEED:-0}
BATCH_SIZE=${BATCH_SIZE:-256}
NUM_WORKERS=${NUM_WORKERS:-8}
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
  "200 0.01 0.01 1.0 1.0 control_w200"
  "600 0.01 0.05 1.0 5.0 wide600_barv0p05"
  "600 0.01 0.10 1.0 10.0 wide600_barv0p10"
  "800 0.01 0.05 1.0 5.0 wide800_barv0p05"
  "800 0.01 0.10 1.0 10.0 wide800_barv0p10"
  "800 0.005 0.05 1.0 10.0 wide800_vslow_barv0p05"
)

TASK=${SLURM_ARRAY_TASK_ID:-0}
if [ "$TASK" -ge "${#CONFIGS[@]}" ]; then
  echo "TASK=$TASK out of range"
  exit 1
fi

read -r DOWNSTREAM_WIDTH LR_V_RATIO LR_BAR_V_RATIO STAGE1_V_SCALE STAGE1_BAR_V_SCALE LABEL <<< "${CONFIGS[$TASK]}"

RUN_NAME="sal_barvpaper_job${SLURM_ARRAY_JOB_ID}_task${TASK}_${LABEL}_seed${SEED}"

echo "Config: task=$TASK label=$LABEL width=$DOWNSTREAM_WIDTH lr_v=$LR_V_RATIO lr_bar_v=$LR_BAR_V_RATIO stage1_v=$STAGE1_V_SCALE stage1_bar_v=$STAGE1_BAR_V_SCALE"

python -u experiments/cifar10_train.py \
  --method sal \
  --seed "$SEED" \
  --epochs "$EPOCHS" \
  --batch-size "$BATCH_SIZE" \
  --num-workers "$NUM_WORKERS" \
  --depth 5 \
  --hidden-width 200 \
  --downstream-width "$DOWNSTREAM_WIDTH" \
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
  --sgd-like-alpha-bar-v 0.0 \
  --base-lr 0.005 \
  --weight-decay "$WEIGHT_DECAY" \
  --loss-type ce \
  --downstream-activation linear \
  --output-activation linear \
  --sal-update-variant equation \
  --lr-w-ratio 0.25 \
  --lr-v-ratio "$LR_V_RATIO" \
  --lr-bar-w-ratio 5.0 \
  --lr-bar-v-ratio "$LR_BAR_V_RATIO" \
  --update-clip 0.005 \
  --stage1-epochs 5 \
  --stage1-w-scale 0.0 \
  --stage1-v-scale "$STAGE1_V_SCALE" \
  --stage1-bar-w-scale 10.0 \
  --stage1-bar-v-scale "$STAGE1_BAR_V_SCALE" \
  --run-name "$RUN_NAME" \
  --data-root "$DATA_ROOT" \
  --output-dir "$OUTPUT_ROOT" \
  --log-every "$LOG_EVERY"
