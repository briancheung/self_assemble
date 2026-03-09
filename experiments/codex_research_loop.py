#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import os
import shlex
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def run_cmd(args: list[str], cwd: Path | None = None, check: bool = True) -> str:
    proc = subprocess.run(args, cwd=cwd, capture_output=True, text=True)
    if check and proc.returncode != 0:
        raise RuntimeError(
            f"command failed ({proc.returncode}): {' '.join(args)}\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
        )
    return proc.stdout.strip()


def log_event(log_path: Path, message: str) -> None:
    line = f"[{now_utc()}] {message}"
    print(line, flush=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def load_state(state_path: Path) -> dict[str, Any]:
    if not state_path.exists():
        return {}
    return json.loads(state_path.read_text(encoding="utf-8"))


def save_state(state_path: Path, payload: dict[str, Any]) -> None:
    state_path.parent.mkdir(parents=True, exist_ok=True)
    state_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def current_git_branch(project_root: Path) -> str:
    return run_cmd(["git", "branch", "--show-current"], cwd=project_root, check=False)


def current_git_commit(project_root: Path) -> str:
    return run_cmd(["git", "rev-parse", "HEAD"], cwd=project_root, check=False)


def current_git_status(project_root: Path) -> list[str]:
    stdout = run_cmd(["git", "status", "--short"], cwd=project_root, check=False)
    return [line for line in stdout.splitlines() if line.strip()]


def active_jobs_snapshot() -> list[str]:
    user = os.environ.get("USER", "")
    if not user:
        return []
    stdout = run_cmd(["squeue", "-u", user, "-h", "-o", "%i|%T|%j"], check=False)
    return [line for line in stdout.splitlines() if line.strip()]


def summarize_text(text: str, limit: int = 1200) -> str:
    compact = " ".join(text.split())
    if len(compact) <= limit:
        return compact
    return compact[: limit - 3] + "..."


def ensure_journal(journal_path: Path) -> None:
    if journal_path.exists():
        return
    journal_path.parent.mkdir(parents=True, exist_ok=True)
    journal_path.write_text(
        "# Codex Research Journal\n\n"
        "Append one section per autonomous pass.\n"
        "Record the commit, run name, key hyperparameters, best/final accuracy, failure mode, and next step.\n",
        encoding="utf-8",
    )


def _best_metrics_summary(output_root: Path, method_filter: str = "") -> dict[str, Any] | None:
    best_row: dict[str, Any] | None = None
    for metrics_path in sorted(output_root.glob("*/metrics.json")):
        try:
            payload = json.loads(metrics_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        method = str(payload.get("method", ""))
        if method_filter and method != method_filter:
            continue
        best_test_acc = float(payload.get("best_test_acc", float("nan")))
        final_test_acc = float(payload.get("final_test_acc", float("nan")))
        if not (math.isfinite(best_test_acc) and math.isfinite(final_test_acc)):
            continue
        row = {
            "run_name": payload.get("run_name", metrics_path.parent.name),
            "best_test_acc": best_test_acc,
            "final_test_acc": final_test_acc,
            "metrics_path": str(metrics_path),
            "method": method,
        }
        if best_row is None or (row["final_test_acc"], row["best_test_acc"]) > (
            best_row["final_test_acc"],
            best_row["best_test_acc"],
        ):
            best_row = row
    return best_row


def init_state(
    state_path: Path,
    project_root: Path,
    output_root: Path,
    program_path: Path,
    journal_path: Path,
    artifacts_dir: Path,
) -> dict[str, Any]:
    payload = {
        "version": 1,
        "created_at": now_utc(),
        "project_root": str(project_root),
        "output_root": str(output_root),
        "program_path": str(program_path),
        "journal_path": str(journal_path),
        "artifacts_dir": str(artifacts_dir),
        "last_iteration_index": 0,
        "last_summary": "",
        "last_success_at": "",
        "consecutive_failures": 0,
        "iterations": [],
    }
    save_state(state_path, payload)
    return payload


def _load_extra_instructions(args: argparse.Namespace) -> str:
    chunks: list[str] = []
    if args.extra_instruction:
        chunks.append(args.extra_instruction.strip())
    if args.extra_instruction_file:
        chunks.append(Path(args.extra_instruction_file).read_text(encoding="utf-8").strip())
    return "\n\n".join(chunk for chunk in chunks if chunk)


def build_prompt(
    args: argparse.Namespace,
    state: dict[str, Any],
    iteration_index: int,
    project_root: Path,
    output_root: Path,
    program_path: Path,
    agents_path: Path,
    journal_path: Path,
) -> str:
    branch = current_git_branch(project_root) or "(unknown)"
    commit = current_git_commit(project_root) or "(unknown)"
    git_status = current_git_status(project_root)
    best_sal_row = _best_metrics_summary(output_root, method_filter="sal")
    best_overall_row = _best_metrics_summary(output_root)
    active_jobs = active_jobs_snapshot()

    git_status_block = "\n".join(f"- {line}" for line in git_status[:20]) if git_status else "- clean working tree"
    if len(git_status) > 20:
        git_status_block += f"\n- ... {len(git_status) - 20} more entries"

    def _format_best_block(row: dict[str, Any] | None) -> str:
        if row is None:
            return "- No readable metrics.json files found."
        return (
            f"- run_name: {row['run_name']}\n"
            f"- method: {row['method']}\n"
            f"- final_test_acc: {row['final_test_acc']:.4f}\n"
            f"- best_test_acc: {row['best_test_acc']:.4f}\n"
            f"- metrics: {row['metrics_path']}"
        )

    best_sal_block = _format_best_block(best_sal_row)
    best_overall_block = _format_best_block(best_overall_row)

    active_jobs_block = "\n".join(f"- {line}" for line in active_jobs[:10]) if active_jobs else "- none"
    if len(active_jobs) > 10:
        active_jobs_block += f"\n- ... {len(active_jobs) - 10} more active jobs"

    previous_summary = state.get("last_summary", "").strip() or "No previous Codex loop summary recorded."
    extra_instructions = _load_extra_instructions(args)

    prompt = f"""
You are Codex running inside a supervisor for continuous autonomous SAL research in this repository.

This invocation is one bounded pass of an endless loop. Make concrete forward progress and then stop so the supervisor can call you again.

Read and follow these files before doing anything else:
- {agents_path}
- {program_path}

Repo landmarks:
- `sal/` contains the SAL model, runner, CIFAR-10 data loader, and SGD baseline.
- `experiments/cifar10_train.py` is the main single-run training entrypoint.
- `slurm/run_cifar10_sal.sh`, `slurm/run_cifar10_sgd.sh`, and the other `slurm/*.sh` files are the cluster launch surface.
- `experiments/autoloop.py` is an older narrow monitor for a single sweep, not the generic research loop.
- Metrics live at `{output_root}/<run_name>/metrics.json`.

Durable files for this outer loop:
- Append experiment notes to `{journal_path}`.
- The supervisor state file is `{args.state_file}`.

Current repo snapshot from the supervisor:
- branch: {branch}
- commit: {commit}
- iteration: {iteration_index}

Git status:
{git_status_block}

Current active Slurm jobs:
{active_jobs_block}

Best observed SAL metrics under the output root:
{best_sal_block}

Best observed overall metrics under the output root:
{best_overall_block}

Previous loop summary:
{previous_summary}

Working rules for this pass:
- Do not stop at planning.
- If relevant jobs are active, monitor them, inspect logs and metrics, and either finish the analysis or leave the repo in a clean handoff state for the next pass.
- If no useful jobs are active, pick one concrete idea, implement it directly, commit it, submit it with `sbatch`, and monitor to a meaningful checkpoint.
- Never train on the login node. Use `sbatch`, not direct local training commands.
- Keep changes attributable and focused.
- Do not ask the human whether to continue.
- Respect the dedicated-branch requirement from `program.md`.

When you finish this pass, respond with a concise plain-text summary covering:
- what you changed
- current git state or commit
- submitted, running, or completed job ids
- the best result observed this pass
- the next thing the next pass should do
""".strip()

    if extra_instructions:
        prompt += "\n\nAdditional operator instructions:\n" + extra_instructions

    return prompt + "\n"


def build_codex_command(
    args: argparse.Namespace,
    project_root: Path,
    output_root: Path,
    last_message_path: Path,
) -> list[str]:
    cmd = [
        args.codex_bin,
        "-C",
        str(project_root),
    ]
    if args.bypass_sandbox:
        cmd.append("--dangerously-bypass-approvals-and-sandbox")
    else:
        cmd.extend(
            [
                "-a",
                args.approval_policy,
                "-s",
                args.sandbox,
            ]
        )
    if args.search:
        cmd.append("--search")
    if args.profile:
        cmd.extend(["-p", args.profile])
    if args.model:
        cmd.extend(["-m", args.model])
    seen_add_dirs: set[str] = set()
    for raw_dir in [str(output_root), *args.add_dir]:
        resolved = str(Path(raw_dir).resolve())
        if resolved in seen_add_dirs or resolved == str(project_root):
            continue
        seen_add_dirs.add(resolved)
        cmd.extend(["--add-dir", resolved])

    cmd.extend(
        [
            "exec",
            "--json",
            "--color",
            "never",
            "-o",
            str(last_message_path),
        ]
    )
    if args.ephemeral:
        cmd.append("--ephemeral")
    cmd.append("-")
    return cmd


def run_iteration(
    args: argparse.Namespace,
    state: dict[str, Any],
    iteration_index: int,
    project_root: Path,
    output_root: Path,
    program_path: Path,
    agents_path: Path,
    journal_path: Path,
    artifacts_dir: Path,
    remaining_budget_seconds: float,
) -> dict[str, Any]:
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    prompt_path = artifacts_dir / f"iteration_{iteration_index:05d}_prompt.txt"
    jsonl_path = artifacts_dir / f"iteration_{iteration_index:05d}_stdout.jsonl"
    stderr_path = artifacts_dir / f"iteration_{iteration_index:05d}_stderr.log"
    last_message_path = artifacts_dir / f"iteration_{iteration_index:05d}_last_message.txt"

    prompt_text = build_prompt(
        args=args,
        state=state,
        iteration_index=iteration_index,
        project_root=project_root,
        output_root=output_root,
        program_path=program_path,
        agents_path=agents_path,
        journal_path=journal_path,
    )
    prompt_path.write_text(prompt_text, encoding="utf-8")

    timeout_seconds = min(
        float(args.iteration_timeout_minutes) * 60.0,
        remaining_budget_seconds - float(args.shutdown_grace_seconds),
    )
    cmd = build_codex_command(args, project_root, output_root, last_message_path)

    record: dict[str, Any] = {
        "index": iteration_index,
        "started_at": now_utc(),
        "prompt_path": str(prompt_path),
        "stdout_path": str(jsonl_path),
        "stderr_path": str(stderr_path),
        "last_message_path": str(last_message_path),
        "command": shlex.join(cmd),
        "timeout_seconds": timeout_seconds,
        "dry_run": bool(args.dry_run),
    }

    if args.dry_run:
        last_message_path.write_text(
            "Dry run only. No Codex invocation was executed.\n",
            encoding="utf-8",
        )
        jsonl_path.write_text("", encoding="utf-8")
        stderr_path.write_text("", encoding="utf-8")
        record["finished_at"] = now_utc()
        record["duration_seconds"] = 0.0
        record["returncode"] = 0
        record["status"] = "dry_run"
        record["summary_excerpt"] = "Dry run only. No Codex invocation was executed."
        return record

    start = time.monotonic()
    with jsonl_path.open("w", encoding="utf-8") as stdout_handle, stderr_path.open(
        "w", encoding="utf-8"
    ) as stderr_handle:
        try:
            completed = subprocess.run(
                cmd,
                cwd=project_root,
                input=prompt_text,
                text=True,
                stdout=stdout_handle,
                stderr=stderr_handle,
                timeout=timeout_seconds,
                check=False,
            )
            record["returncode"] = completed.returncode
            record["status"] = "succeeded" if completed.returncode == 0 else "failed"
        except subprocess.TimeoutExpired:
            record["returncode"] = None
            record["status"] = "timed_out"

    duration_seconds = time.monotonic() - start
    record["finished_at"] = now_utc()
    record["duration_seconds"] = duration_seconds

    last_message = ""
    if last_message_path.exists():
        last_message = last_message_path.read_text(encoding="utf-8").strip()
    if not last_message and stderr_path.exists():
        last_message = stderr_path.read_text(encoding="utf-8").strip()
    record["summary_excerpt"] = summarize_text(last_message) if last_message else ""
    return record


def update_state_after_iteration(
    state: dict[str, Any],
    record: dict[str, Any],
    project_root: Path,
    output_root: Path,
) -> dict[str, Any]:
    state = dict(state)
    iterations = list(state.get("iterations", []))
    iterations.append(record)
    state["iterations"] = iterations
    state["last_iteration_index"] = int(record["index"])
    state["updated_at"] = now_utc()
    state["branch"] = current_git_branch(project_root)
    state["commit"] = current_git_commit(project_root)
    state["git_status"] = current_git_status(project_root)
    state["active_jobs"] = active_jobs_snapshot()
    state["best_metrics"] = _best_metrics_summary(output_root)
    state["best_sal_metrics"] = _best_metrics_summary(output_root, method_filter="sal")

    if record["status"] in {"succeeded", "dry_run"}:
        state["consecutive_failures"] = 0
        state["last_success_at"] = record["finished_at"]
        if record.get("summary_excerpt"):
            state["last_summary"] = record["summary_excerpt"]
    else:
        state["consecutive_failures"] = int(state.get("consecutive_failures", 0)) + 1

    return state


def run_loop(args: argparse.Namespace) -> int:
    project_root = Path(args.project_root).resolve()
    output_root = Path(args.output_root).resolve()
    program_path = Path(args.program_file).resolve()
    agents_path = Path(args.agents_file).resolve()
    state_path = Path(args.state_file).resolve()
    log_path = Path(args.log_file).resolve()
    journal_path = Path(args.journal_file).resolve()
    artifacts_dir = Path(args.artifacts_dir).resolve()

    if not project_root.exists():
        raise RuntimeError(f"project root does not exist: {project_root}")
    if not program_path.exists():
        raise RuntimeError(f"program file does not exist: {program_path}")
    if not agents_path.exists():
        raise RuntimeError(f"AGENTS file does not exist: {agents_path}")

    output_root.mkdir(parents=True, exist_ok=True)
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    ensure_journal(journal_path)

    if state_path.exists():
        state = load_state(state_path)
    else:
        state = init_state(
            state_path=state_path,
            project_root=project_root,
            output_root=output_root,
            program_path=program_path,
            journal_path=journal_path,
            artifacts_dir=artifacts_dir,
        )
        log_event(log_path, f"initialized Codex research loop state at {state_path}")

    deadline = time.monotonic() + float(args.runtime_minutes) * 60.0
    min_iteration_seconds = 60.0
    while True:
        remaining_budget_seconds = deadline - time.monotonic()
        if remaining_budget_seconds <= float(args.shutdown_grace_seconds) + min_iteration_seconds:
            log_event(log_path, "runtime budget reached; stopping this supervisor instance")
            return 0

        iteration_index = int(state.get("last_iteration_index", 0)) + 1
        log_event(log_path, f"starting Codex iteration {iteration_index}")
        record = run_iteration(
            args=args,
            state=state,
            iteration_index=iteration_index,
            project_root=project_root,
            output_root=output_root,
            program_path=program_path,
            agents_path=agents_path,
            journal_path=journal_path,
            artifacts_dir=artifacts_dir,
            remaining_budget_seconds=remaining_budget_seconds,
        )
        state = update_state_after_iteration(state, record, project_root, output_root)
        save_state(state_path, state)

        status = record["status"]
        summary_excerpt = record.get("summary_excerpt", "")
        summary_suffix = f" summary={summary_excerpt}" if summary_excerpt else ""
        log_event(
            log_path,
            f"finished iteration {iteration_index} status={status} returncode={record.get('returncode')} "
            f"duration={record.get('duration_seconds', 0.0):.1f}s{summary_suffix}",
        )

        max_failures = int(args.max_consecutive_failures)
        if max_failures > 0 and int(state.get("consecutive_failures", 0)) >= max_failures:
            log_event(
                log_path,
                f"stopping after {state['consecutive_failures']} consecutive failures",
            )
            return 1

        if args.once:
            return 0
        if args.max_iterations > 0 and iteration_index >= args.max_iterations:
            log_event(log_path, f"reached max iterations for this supervisor instance: {args.max_iterations}")
            return 0

        sleep_seconds = args.poll_seconds if status in {"succeeded", "dry_run"} else args.failure_backoff_seconds
        if sleep_seconds > 0:
            time.sleep(float(sleep_seconds))


def parse_args() -> argparse.Namespace:
    project_root = Path(__file__).resolve().parents[1]
    user = os.environ.get("USER", "")
    default_output_root = os.environ.get(
        "OUTPUT_ROOT",
        f"/orcd/scratch/bcs/001/{user}/self_assemble" if user else str(project_root / "outputs"),
    )

    parser = argparse.ArgumentParser(description="Run a continuous autonomous research loop via codex exec.")
    parser.add_argument("--project-root", type=str, default=str(project_root))
    parser.add_argument("--output-root", type=str, default=default_output_root)
    parser.add_argument("--program-file", type=str, default=str(project_root / "program.md"))
    parser.add_argument("--agents-file", type=str, default=str(project_root / "AGENTS.md"))
    parser.add_argument("--state-file", type=str, default=str(project_root / "logs/codex_research_loop_state.json"))
    parser.add_argument("--log-file", type=str, default=str(project_root / "logs/codex_research_loop_events.log"))
    parser.add_argument("--journal-file", type=str, default=str(project_root / "logs/codex_research_journal.md"))
    parser.add_argument("--artifacts-dir", type=str, default=str(project_root / "logs/codex_research_loop"))

    parser.add_argument("--codex-bin", type=str, default=os.environ.get("CODEX_BIN", "codex"))
    parser.add_argument("--model", type=str, default=os.environ.get("CODEX_MODEL", ""))
    parser.add_argument("--profile", type=str, default=os.environ.get("CODEX_PROFILE", ""))
    parser.add_argument("--sandbox", type=str, default=os.environ.get("CODEX_SANDBOX", "danger-full-access"))
    parser.add_argument(
        "--approval-policy",
        type=str,
        default=os.environ.get("CODEX_APPROVAL_POLICY", "never"),
    )
    parser.add_argument("--search", action="store_true", default=os.environ.get("CODEX_SEARCH", "0") == "1")
    parser.add_argument(
        "--bypass-sandbox",
        action="store_true",
        default=os.environ.get("CODEX_BYPASS_SANDBOX", "0") == "1",
    )
    parser.add_argument("--ephemeral", action="store_true", default=False)
    parser.add_argument("--add-dir", action="append", default=[])

    parser.add_argument("--runtime-minutes", type=float, default=float(os.environ.get("RUNTIME_MINUTES", "690")))
    parser.add_argument(
        "--iteration-timeout-minutes",
        type=float,
        default=float(os.environ.get("ITERATION_TIMEOUT_MINUTES", "90")),
    )
    parser.add_argument("--poll-seconds", type=float, default=float(os.environ.get("POLL_SECONDS", "60")))
    parser.add_argument(
        "--failure-backoff-seconds",
        type=float,
        default=float(os.environ.get("FAILURE_BACKOFF_SECONDS", "120")),
    )
    parser.add_argument(
        "--shutdown-grace-seconds",
        type=float,
        default=float(os.environ.get("SHUTDOWN_GRACE_SECONDS", "300")),
    )
    parser.add_argument(
        "--max-consecutive-failures",
        type=int,
        default=int(os.environ.get("MAX_CONSECUTIVE_FAILURES", "5")),
    )
    parser.add_argument("--max-iterations", type=int, default=0)
    parser.add_argument("--once", action="store_true", default=False)
    parser.add_argument("--dry-run", action="store_true", default=False)

    parser.add_argument("--extra-instruction", type=str, default="")
    parser.add_argument("--extra-instruction-file", type=str, default="")
    return parser.parse_args()


def main() -> None:
    try:
        raise SystemExit(run_loop(parse_args()))
    except SystemExit:
        raise
    except Exception as exc:
        print(f"[codex_research_loop] fatal: {exc}", file=sys.stderr)
        raise


if __name__ == "__main__":
    main()
