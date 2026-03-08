#!/bin/bash
#SBATCH --job-name=sal_loop
#SBATCH --partition=ou_bcs_normal
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --output=/orcd/data/tpoggio/001/cheungb/Projects/self_assemble/logs/%x_%j.out
#SBATCH --error=/orcd/data/tpoggio/001/cheungb/Projects/self_assemble/logs/%x_%j.err

set -euo pipefail

PROJECT_ROOT=${PROJECT_ROOT:-/orcd/data/tpoggio/001/cheungb/Projects/self_assemble}
OUTPUT_ROOT=${OUTPUT_ROOT:-/orcd/scratch/bcs/001/$USER/self_assemble}
CONDA_ENV=${CONDA_ENV:-resnet-cifar10}
STATE_FILE=${STATE_FILE:-$PROJECT_ROOT/logs/experiment_loop_state.json}
LOOP_LOG=${LOOP_LOG:-$PROJECT_ROOT/logs/experiment_loop_events.log}
POLL_SECONDS=${POLL_SECONDS:-300}
RUNTIME_MINUTES=${RUNTIME_MINUTES:-690}
INIT_PHASE=${INIT_PHASE:-barv_alpha_full}
INIT_JOB_ID=${INIT_JOB_ID:-10242594}
RESUBMIT=${RESUBMIT:-1}

/bin/mkdir -p "$PROJECT_ROOT/logs" "$OUTPUT_ROOT"

set +u
source "$HOME/miniconda3/etc/profile.d/conda.sh"
set -u
conda activate "$CONDA_ENV"

cd "$PROJECT_ROOT"

echo "Host: $(hostname)"
echo "Loop job: ${SLURM_JOB_ID:-none}"
echo "State file: $STATE_FILE"

python -u experiments/autoloop.py \
  --project-root "$PROJECT_ROOT" \
  --output-root "$OUTPUT_ROOT" \
  --state-file "$STATE_FILE" \
  --log-file "$LOOP_LOG" \
  --poll-seconds "$POLL_SECONDS" \
  --runtime-minutes "$RUNTIME_MINUTES" \
  --init-phase "$INIT_PHASE" \
  --init-job-id "$INIT_JOB_ID"

if [ "$RESUBMIT" = "1" ]; then
  sbatch \
    --export=ALL,PROJECT_ROOT="$PROJECT_ROOT",OUTPUT_ROOT="$OUTPUT_ROOT",CONDA_ENV="$CONDA_ENV",STATE_FILE="$STATE_FILE",LOOP_LOG="$LOOP_LOG",POLL_SECONDS="$POLL_SECONDS",RUNTIME_MINUTES="$RUNTIME_MINUTES",INIT_PHASE="$INIT_PHASE",INIT_JOB_ID="$INIT_JOB_ID",RESUBMIT="$RESUBMIT" \
    "$0"
fi
