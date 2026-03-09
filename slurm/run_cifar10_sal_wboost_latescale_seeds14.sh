#!/bin/bash
#SBATCH --job-name=sal_wboost25x25_s14
#SBATCH --partition=ou_bcs_normal
#SBATCH --time=12:00:00
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --array=1-4%4
#SBATCH --output=/orcd/data/tpoggio/001/cheungb/Projects/self_assemble/logs/%x_%A_%a.out
#SBATCH --error=/orcd/data/tpoggio/001/cheungb/Projects/self_assemble/logs/%x_%A_%a.err

set -euo pipefail

PROJECT_ROOT=${PROJECT_ROOT:-/orcd/data/tpoggio/001/cheungb/Projects/self_assemble}
DATA_ROOT=${DATA_ROOT:-${PROJECT_ROOT}/data}
OUTPUT_ROOT=${OUTPUT_ROOT:-/orcd/scratch/bcs/001/$USER/self_assemble}

export PROJECT_ROOT
export DATA_ROOT
export OUTPUT_ROOT

export EPOCHS=${EPOCHS:-200}
export BATCH_SIZE=${BATCH_SIZE:-256}
export NUM_WORKERS=${NUM_WORKERS:-8}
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
export UPDATE_CLIP=${UPDATE_CLIP:-0.005}

export STAGE1_EPOCHS=${STAGE1_EPOCHS:-5}
export STAGE1_W_SCALE=${STAGE1_W_SCALE:-0.0}
export STAGE1_V_SCALE=${STAGE1_V_SCALE:-1.0}
export STAGE1_BAR_W_SCALE=${STAGE1_BAR_W_SCALE:-10.0}
export STAGE1_BAR_V_SCALE=${STAGE1_BAR_V_SCALE:-1.0}

export STAGE3_EPOCH=${STAGE3_EPOCH:-25}
export STAGE3_W_SCALE=${STAGE3_W_SCALE:-2.5}
export STAGE3_V_SCALE=${STAGE3_V_SCALE:-1.0}
export STAGE3_BAR_W_SCALE=${STAGE3_BAR_W_SCALE:-1.0}
export STAGE3_BAR_V_SCALE=${STAGE3_BAR_V_SCALE:-1.0}

export RUN_NAME_TAG=${RUN_NAME_TAG:-sal_wboost25x25val}

bash "$PROJECT_ROOT/slurm/run_cifar10_sal_seeds5.sh"
