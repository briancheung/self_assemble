#!/bin/bash
#SBATCH --job-name=sal_wb28_bwa0010_s1
#SBATCH --partition=ou_bcs_normal
#SBATCH --time=12:00:00
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --output=/orcd/data/tpoggio/001/cheungb/Projects/self_assemble/logs/%x_%j.out
#SBATCH --error=/orcd/data/tpoggio/001/cheungb/Projects/self_assemble/logs/%x_%j.err

set -euo pipefail

PROJECT_ROOT=${PROJECT_ROOT:-/orcd/data/tpoggio/001/cheungb/Projects/self_assemble}

export PROJECT_ROOT
export SEED=${SEED:-1}
export RUN_NAME_TAG=${RUN_NAME_TAG:-sal_wboost28bwa0010clip020to005e100val}

bash "$PROJECT_ROOT/slurm/run_cifar10_sal_wboost_clip020to005_e100_t28_bwa0010_full.sh"
