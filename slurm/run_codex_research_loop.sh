#!/bin/bash
#SBATCH --job-name=codex_research_loop
#SBATCH --partition=ou_bcs_normal
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --output=/orcd/data/tpoggio/001/cheungb/Projects/self_assemble/logs/%x_%j.out
#SBATCH --error=/orcd/data/tpoggio/001/cheungb/Projects/self_assemble/logs/%x_%j.err

set -euo pipefail

PROJECT_ROOT=${PROJECT_ROOT:-/orcd/data/tpoggio/001/cheungb/Projects/self_assemble}
OUTPUT_ROOT=${OUTPUT_ROOT:-/orcd/scratch/bcs/001/$USER/self_assemble}
PROGRAM_FILE=${PROGRAM_FILE:-$PROJECT_ROOT/program.md}
AGENTS_FILE=${AGENTS_FILE:-$PROJECT_ROOT/AGENTS.md}
STATE_FILE=${STATE_FILE:-$PROJECT_ROOT/logs/codex_research_loop_state.json}
LOOP_LOG=${LOOP_LOG:-$PROJECT_ROOT/logs/codex_research_loop_events.log}
JOURNAL_FILE=${JOURNAL_FILE:-$PROJECT_ROOT/logs/codex_research_journal.md}
ARTIFACTS_DIR=${ARTIFACTS_DIR:-$PROJECT_ROOT/logs/codex_research_loop}
RUNTIME_MINUTES=${RUNTIME_MINUTES:-690}
ITERATION_TIMEOUT_MINUTES=${ITERATION_TIMEOUT_MINUTES:-90}
POLL_SECONDS=${POLL_SECONDS:-60}
FAILURE_BACKOFF_SECONDS=${FAILURE_BACKOFF_SECONDS:-120}
SHUTDOWN_GRACE_SECONDS=${SHUTDOWN_GRACE_SECONDS:-300}
MAX_CONSECUTIVE_FAILURES=${MAX_CONSECUTIVE_FAILURES:-5}
CODEX_SANDBOX=${CODEX_SANDBOX:-danger-full-access}
CODEX_APPROVAL_POLICY=${CODEX_APPROVAL_POLICY:-never}
CODEX_SEARCH=${CODEX_SEARCH:-0}
CODEX_BYPASS_SANDBOX=${CODEX_BYPASS_SANDBOX:-1}
CODEX_MODEL=${CODEX_MODEL:-}
CODEX_PROFILE=${CODEX_PROFILE:-}
CODEX_BIN=${CODEX_BIN:-}
EXTRA_INSTRUCTION_FILE=${EXTRA_INSTRUCTION_FILE:-}
EXTRA_INSTRUCTION=${EXTRA_INSTRUCTION:-}
RESUBMIT=${RESUBMIT:-1}
RESUBMIT_PARTITION=${RESUBMIT_PARTITION:-${SLURM_JOB_PARTITION:-ou_bcs_normal}}
PYTHON_BIN=${PYTHON_BIN:-python3}

/bin/mkdir -p "$PROJECT_ROOT/logs" "$OUTPUT_ROOT" "$ARTIFACTS_DIR"

if [ -z "$CODEX_BIN" ]; then
  if command -v codex >/dev/null 2>&1; then
    CODEX_BIN=$(command -v codex)
  else
    CODEX_BIN=$(find "$HOME/.nvm/versions/node" -path '*/bin/codex' -type f 2>/dev/null | sort | tail -n 1)
  fi
fi

if [ -z "$CODEX_BIN" ] || [ ! -x "$CODEX_BIN" ]; then
  echo "Could not find an executable codex binary. Set CODEX_BIN explicitly." >&2
  exit 1
fi

cd "$PROJECT_ROOT"

echo "Host: $(hostname)"
echo "Loop job: ${SLURM_JOB_ID:-none}"
echo "Project root: $PROJECT_ROOT"
echo "Output root: $OUTPUT_ROOT"
echo "Codex bin: $CODEX_BIN"
"$CODEX_BIN" --version

ARGS=(
  --project-root "$PROJECT_ROOT"
  --output-root "$OUTPUT_ROOT"
  --program-file "$PROGRAM_FILE"
  --agents-file "$AGENTS_FILE"
  --state-file "$STATE_FILE"
  --log-file "$LOOP_LOG"
  --journal-file "$JOURNAL_FILE"
  --artifacts-dir "$ARTIFACTS_DIR"
  --codex-bin "$CODEX_BIN"
  --sandbox "$CODEX_SANDBOX"
  --approval-policy "$CODEX_APPROVAL_POLICY"
  --runtime-minutes "$RUNTIME_MINUTES"
  --iteration-timeout-minutes "$ITERATION_TIMEOUT_MINUTES"
  --poll-seconds "$POLL_SECONDS"
  --failure-backoff-seconds "$FAILURE_BACKOFF_SECONDS"
  --shutdown-grace-seconds "$SHUTDOWN_GRACE_SECONDS"
  --max-consecutive-failures "$MAX_CONSECUTIVE_FAILURES"
)

if [ "$CODEX_SEARCH" = "1" ]; then
  ARGS+=(--search)
fi
if [ "$CODEX_BYPASS_SANDBOX" = "1" ]; then
  ARGS+=(--bypass-sandbox)
fi
if [ -n "$CODEX_MODEL" ]; then
  ARGS+=(--model "$CODEX_MODEL")
fi
if [ -n "$CODEX_PROFILE" ]; then
  ARGS+=(--profile "$CODEX_PROFILE")
fi
if [ -n "$EXTRA_INSTRUCTION_FILE" ]; then
  ARGS+=(--extra-instruction-file "$EXTRA_INSTRUCTION_FILE")
fi
if [ -n "$EXTRA_INSTRUCTION" ]; then
  ARGS+=(--extra-instruction "$EXTRA_INSTRUCTION")
fi

set +e
"$PYTHON_BIN" -u experiments/codex_research_loop.py "${ARGS[@]}"
RC=$?
set -e

echo "Supervisor exit code: $RC"

if [ "$RESUBMIT" = "1" ] && [ "$RC" -eq 0 ]; then
  sbatch \
    --partition="$RESUBMIT_PARTITION" \
    --export=ALL,RESUBMIT_PARTITION="$RESUBMIT_PARTITION",PROJECT_ROOT="$PROJECT_ROOT",OUTPUT_ROOT="$OUTPUT_ROOT",PROGRAM_FILE="$PROGRAM_FILE",AGENTS_FILE="$AGENTS_FILE",STATE_FILE="$STATE_FILE",LOOP_LOG="$LOOP_LOG",JOURNAL_FILE="$JOURNAL_FILE",ARTIFACTS_DIR="$ARTIFACTS_DIR",RUNTIME_MINUTES="$RUNTIME_MINUTES",ITERATION_TIMEOUT_MINUTES="$ITERATION_TIMEOUT_MINUTES",POLL_SECONDS="$POLL_SECONDS",FAILURE_BACKOFF_SECONDS="$FAILURE_BACKOFF_SECONDS",SHUTDOWN_GRACE_SECONDS="$SHUTDOWN_GRACE_SECONDS",MAX_CONSECUTIVE_FAILURES="$MAX_CONSECUTIVE_FAILURES",CODEX_SANDBOX="$CODEX_SANDBOX",CODEX_APPROVAL_POLICY="$CODEX_APPROVAL_POLICY",CODEX_SEARCH="$CODEX_SEARCH",CODEX_BYPASS_SANDBOX="$CODEX_BYPASS_SANDBOX",CODEX_MODEL="$CODEX_MODEL",CODEX_PROFILE="$CODEX_PROFILE",CODEX_BIN="$CODEX_BIN",EXTRA_INSTRUCTION_FILE="$EXTRA_INSTRUCTION_FILE",EXTRA_INSTRUCTION="$EXTRA_INSTRUCTION",RESUBMIT="$RESUBMIT",PYTHON_BIN="$PYTHON_BIN" \
    "$0"
fi

exit "$RC"
