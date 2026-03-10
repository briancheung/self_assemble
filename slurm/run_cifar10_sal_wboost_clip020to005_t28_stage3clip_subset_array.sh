#!/bin/bash
#SBATCH --job-name=sal_wb28s3clip
#SBATCH --partition=ou_bcs_normal
#SBATCH --time=01:00:00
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

TASK=${SLURM_ARRAY_TASK_ID:-0}
SEEDS=(0 1)
CONFIGS=(
  "control 0.0200"
  "s3c0150 0.0150"
  "s3c0125 0.0125"
  "s3c0100 0.0100"
)

N_CONFIGS=${#CONFIGS[@]}
SEED_IDX=$((TASK / N_CONFIGS))
CONFIG_IDX=$((TASK % N_CONFIGS))

if [ "$SEED_IDX" -ge "${#SEEDS[@]}" ]; then
  echo "TASK=$TASK out of range"
  exit 1
fi

SEED=${SEEDS[$SEED_IDX]}
read -r LABEL STAGE3_UPDATE_CLIP <<< "${CONFIGS[$CONFIG_IDX]}"

export PROJECT_ROOT
export DATA_ROOT
export OUTPUT_ROOT

export SEED
export EPOCHS=${EPOCHS:-140}
export BATCH_SIZE=${BATCH_SIZE:-256}
export NUM_WORKERS=${NUM_WORKERS:-4}
export TRAIN_SUBSET=${TRAIN_SUBSET:-2000}
export TEST_SUBSET=${TEST_SUBSET:-1000}
export LOG_EVERY=${LOG_EVERY:-50}

export INPUT_NORMALIZATION=${INPUT_NORMALIZATION:-standard}
export DEPTH=${DEPTH:-5}
export HIDDEN_WIDTH=${HIDDEN_WIDTH:-200}
export DOWNSTREAM_WIDTH=${DOWNSTREAM_WIDTH:-200}
export DOWNSTREAM_LAYOUT=${DOWNSTREAM_LAYOUT:-aligned}
export INIT_MODE=${INIT_MODE:-random}
export INIT_DIST=${INIT_DIST:-gaussian}

export FORWARD_INIT_SCALE=${FORWARD_INIT_SCALE:-0.05}
export FEEDBACK_INIT_SCALE=${FEEDBACK_INIT_SCALE:-1.0}
export BAR_W_INIT_SCALE=${BAR_W_INIT_SCALE:-80.0}
export SGD_LIKE_ALPHA=${SGD_LIKE_ALPHA:-0.0}
export SGD_LIKE_ALPHA_V=${SGD_LIKE_ALPHA_V:-0.0}
export SGD_LIKE_ALPHA_BAR_W=${SGD_LIKE_ALPHA_BAR_W:-0.0}
export SGD_LIKE_ALPHA_BAR_V=${SGD_LIKE_ALPHA_BAR_V:-0.75}
export BASE_LR=${BASE_LR:-0.005}
export WEIGHT_DECAY=${WEIGHT_DECAY:-0.0005}
export LOSS_TYPE=${LOSS_TYPE:-ce}
export DOWNSTREAM_ACTIVATION=${DOWNSTREAM_ACTIVATION:-linear}
export OUTPUT_ACTIVATION=${OUTPUT_ACTIVATION:-linear}
export SAL_UPDATE_VARIANT=${SAL_UPDATE_VARIANT:-equation}
export LR_W_RATIO=${LR_W_RATIO:-0.25}
export LR_V_RATIO=${LR_V_RATIO:-0.01}
export LR_BAR_W_RATIO=${LR_BAR_W_RATIO:-5.0}
export LR_BAR_V_RATIO=${LR_BAR_V_RATIO:-0.01}
export UPDATE_CLIP=${UPDATE_CLIP:-0.02}

export STAGE1_EPOCHS=${STAGE1_EPOCHS:-5}
export STAGE1_W_SCALE=${STAGE1_W_SCALE:-0.0}
export STAGE1_V_SCALE=${STAGE1_V_SCALE:-1.0}
export STAGE1_BAR_W_SCALE=${STAGE1_BAR_W_SCALE:-10.0}
export STAGE1_BAR_V_SCALE=${STAGE1_BAR_V_SCALE:-1.0}

export STAGE3_EPOCH=${STAGE3_EPOCH:-28}
export STAGE3_W_SCALE=${STAGE3_W_SCALE:-2.5}
export STAGE3_V_SCALE=${STAGE3_V_SCALE:-1.0}
export STAGE3_BAR_W_SCALE=${STAGE3_BAR_W_SCALE:-1.0}
export STAGE3_BAR_V_SCALE=${STAGE3_BAR_V_SCALE:-1.0}
export STAGE3_UPDATE_CLIP

export STAGE4_EPOCH=${STAGE4_EPOCH:-100}
export STAGE4_W_SCALE=${STAGE4_W_SCALE:-2.5}
export STAGE4_V_SCALE=${STAGE4_V_SCALE:-1.0}
export STAGE4_BAR_W_SCALE=${STAGE4_BAR_W_SCALE:-1.0}
export STAGE4_BAR_V_SCALE=${STAGE4_BAR_V_SCALE:-1.0}
export STAGE4_UPDATE_CLIP=${STAGE4_UPDATE_CLIP:-0.005}

export RUN_NAME="sal_wboost28stage3clipsub_job${SLURM_ARRAY_JOB_ID}_task${TASK}_${LABEL}_seed${SEED}"

echo "Config: task=$TASK seed=$SEED label=$LABEL stage3_epoch=${STAGE3_EPOCH} stage3_w_scale=${STAGE3_W_SCALE} stage3_update_clip=${STAGE3_UPDATE_CLIP} stage4_epoch=${STAGE4_EPOCH} stage4_update_clip=${STAGE4_UPDATE_CLIP} base_update_clip=${UPDATE_CLIP}"

bash "$PROJECT_ROOT/slurm/run_cifar10_sal.sh"
