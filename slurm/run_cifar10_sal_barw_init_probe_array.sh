#!/bin/bash
#SBATCH --job-name=sal_barw_initprobe
#SBATCH --partition=ou_bcs_normal
#SBATCH --time=00:12:00
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --array=0-15%6
#SBATCH --output=/orcd/data/tpoggio/001/cheungb/Projects/self_assemble/logs/%x_%A_%a.out
#SBATCH --error=/orcd/data/tpoggio/001/cheungb/Projects/self_assemble/logs/%x_%A_%a.err

set -euo pipefail

PROJECT_ROOT=${PROJECT_ROOT:-/orcd/data/tpoggio/001/cheungb/Projects/self_assemble}
DATA_ROOT=${DATA_ROOT:-${PROJECT_ROOT}/data}
OUTPUT_ROOT=${OUTPUT_ROOT:-/orcd/scratch/bcs/001/$USER/self_assemble}
CONDA_ENV=${CONDA_ENV:-resnet-cifar10}

EPOCHS=${EPOCHS:-40}
SEED=${SEED:-0}
BATCH_SIZE=${BATCH_SIZE:-256}
NUM_WORKERS=${NUM_WORKERS:-4}
TRAIN_SUBSET=${TRAIN_SUBSET:-2000}
TEST_SUBSET=${TEST_SUBSET:-1000}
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

W_SCALES=(0.05 0.1 0.3 1.0)
BARW_SCALES=(0.1 0.3 1.0 3.0)

TASK=${SLURM_ARRAY_TASK_ID:-0}
N_BARW=${#BARW_SCALES[@]}
W_IDX=$((TASK / N_BARW))
BARW_IDX=$((TASK % N_BARW))

if [ "$W_IDX" -ge "${#W_SCALES[@]}" ]; then
  echo "TASK=$TASK out of range"
  exit 1
fi

FORWARD_INIT_SCALE=${W_SCALES[$W_IDX]}
BAR_W_INIT_SCALE=${BARW_SCALES[$BARW_IDX]}
RUN_NAME="sal_barwinit_job${SLURM_ARRAY_JOB_ID}_task${TASK}_winit${FORWARD_INIT_SCALE}_barwinit${BAR_W_INIT_SCALE}_seed${SEED}"

echo "Config: task=$TASK w_init=$FORWARD_INIT_SCALE bar_w_init=$BAR_W_INIT_SCALE"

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
  --forward-init-scale "$FORWARD_INIT_SCALE" \
  --feedback-init-scale 1.0 \
  --bar-w-init-scale "$BAR_W_INIT_SCALE" \
  --sgd-like-alpha 0.0 \
  --sgd-like-alpha-v 1.0 \
  --sgd-like-alpha-bar-w 0.0 \
  --sgd-like-alpha-bar-v 1.0 \
  --base-lr 0.005 \
  --weight-decay 0.0005 \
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
  --run-name "$RUN_NAME" \
  --data-root "$DATA_ROOT" \
  --output-dir "$OUTPUT_ROOT" \
  --log-every "$LOG_EVERY"
