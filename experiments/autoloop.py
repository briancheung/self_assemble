#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import math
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
    with log_path.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def load_state(state_path: Path) -> dict[str, Any]:
    return json.loads(state_path.read_text(encoding="utf-8"))


def save_state(state_path: Path, payload: dict[str, Any]) -> None:
    state_path.parent.mkdir(parents=True, exist_ok=True)
    state_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def current_git_branch(project_root: Path) -> str:
    return run_cmd(["git", "branch", "--show-current"], cwd=project_root)


def current_git_commit(project_root: Path) -> str:
    return run_cmd(["git", "rev-parse", "HEAD"], cwd=project_root)


def init_state(
    state_path: Path,
    project_root: Path,
    output_root: Path,
    phase_name: str,
    init_job_ids: list[int],
) -> dict[str, Any]:
    payload = {
        "version": 1,
        "created_at": now_utc(),
        "project_root": str(project_root),
        "output_root": str(output_root),
        "branch": current_git_branch(project_root),
        "commit": current_git_commit(project_root),
        "current_phase": {
            "name": phase_name,
            "job_ids": init_job_ids,
            "submitted_at": now_utc(),
            "submitted_commit": current_git_commit(project_root),
            "status": "running",
            "notes": "Bootstrapped from an already-submitted experiment.",
        },
        "history": [],
    }
    save_state(state_path, payload)
    return payload


def active_slurm_entries(job_ids: list[int]) -> list[str]:
    if not job_ids:
        return []
    stdout = run_cmd(["squeue", "-h", "-j", ",".join(str(x) for x in job_ids), "-o", "%i|%T|%j"], check=False)
    return [line for line in stdout.splitlines() if line.strip()]


def find_metrics_for_job_ids(output_root: Path, job_ids: list[int]) -> list[Path]:
    seen: set[Path] = set()
    matches: list[Path] = []
    for job_id in job_ids:
        for path in sorted(output_root.glob(f"*job{job_id}*/metrics.json")):
            if path not in seen:
                seen.add(path)
                matches.append(path)
    return matches


def load_rows(metrics_paths: list[Path]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in metrics_paths:
        payload = json.loads(path.read_text(encoding="utf-8"))
        config = payload.get("config", {})
        rows.append(
            {
                "metrics_path": str(path),
                "run_name": payload.get("run_name", ""),
                "job_id": _extract_job_id(payload.get("run_name", "")),
                "best_test_acc": float(payload.get("best_test_acc", float("nan"))),
                "final_test_acc": float(payload.get("final_test_acc", float("nan"))),
                "config": config,
                "seed": int(config.get("seed", -1)),
                "alpha_bar_v": float(config.get("sgd_like_alpha_bar_v", 0.0)),
                "alpha_v": float(config.get("sgd_like_alpha_v", 0.0)),
                "lr_bar_v_ratio": float(config.get("lr_bar_v_ratio", 0.0)),
            }
        )
    return rows


def _extract_job_id(run_name: str) -> int | None:
    marker = "_job"
    if marker not in run_name:
        return None
    suffix = run_name.split(marker, 1)[1]
    digits = []
    for ch in suffix:
        if ch.isdigit():
            digits.append(ch)
        else:
            break
    return int("".join(digits)) if digits else None


def submit_sbatch(script_path: Path, job_name: str, env: dict[str, Any], project_root: Path) -> int:
    export_kvs = [f"{key}={value}" for key, value in env.items()]
    cmd = [
        "sbatch",
        f"--job-name={job_name}",
        "--export=ALL," + ",".join(export_kvs),
        str(script_path),
    ]
    stdout = run_cmd(cmd, cwd=project_root)
    return int(stdout.strip().split()[-1])


def _sort_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(rows, key=lambda row: (row["final_test_acc"], row["best_test_acc"]), reverse=True)


def _unique_rounded(values: list[float]) -> list[float]:
    out: list[float] = []
    for value in values:
        clipped = min(max(value, 0.0), 1.0)
        rounded = round(clipped, 2)
        if all(abs(rounded - existing) > 1e-9 for existing in out):
            out.append(rounded)
    return sorted(out)


def _best_baseline(rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    baseline_rows = [row for row in rows if math.isclose(row["alpha_bar_v"], 1.0, abs_tol=1e-9)]
    sorted_rows = _sort_rows(baseline_rows)
    return sorted_rows[0] if sorted_rows else None


def _best_partial(rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    partial_rows = [row for row in rows if row["alpha_bar_v"] < 1.0 - 1e-9]
    sorted_rows = _sort_rows(partial_rows)
    return sorted_rows[0] if sorted_rows else None


def decide_from_barv_alpha(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        raise RuntimeError("no metrics found for barV alpha phase")

    baseline = _best_baseline(rows)
    best_partial = _best_partial(rows)
    best_overall = _sort_rows(rows)[0]

    if best_partial is None:
        raise RuntimeError("barV alpha phase did not produce any partial-structure rows")

    if baseline is None:
        baseline = best_overall

    if best_partial["final_test_acc"] >= baseline["final_test_acc"] - 0.01:
        return {
            "kind": "validate_candidate",
            "candidate": best_partial,
            "reason": (
                f"best partial alpha={best_partial['alpha_bar_v']:.2f} is within 1 point of the best "
                f"alpha=1.0 control"
            ),
        }

    lr_options = _unique_rounded([best_partial["lr_bar_v_ratio"], 0.005, 0.01])
    fine_alphas = _unique_rounded(
        [
            best_partial["alpha_bar_v"],
            (3 * best_partial["alpha_bar_v"] + 1.0) / 4.0,
            (best_partial["alpha_bar_v"] + 1.0) / 2.0,
            (best_partial["alpha_bar_v"] + 3.0) / 4.0,
            1.0,
        ]
    )
    return {
        "kind": "fine_sweep",
        "base_candidate": best_partial,
        "alphas": fine_alphas,
        "lr_bar_v_ratios": lr_options,
        "reason": (
            f"best partial alpha={best_partial['alpha_bar_v']:.2f} still trails the best alpha=1.0 control; "
            "tighten the scaffold sweep between the current best partial setting and full structure"
        ),
    }


def decide_from_barv_validation(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        raise RuntimeError("no metrics found for validation phase")

    mean_final = sum(row["final_test_acc"] for row in rows) / len(rows)
    best_row = _sort_rows(rows)[0]
    return {
        "kind": "idle",
        "reason": (
            f"validation complete for alpha={best_row['alpha_bar_v']:.2f}, "
            f"lr_bar_v={best_row['lr_bar_v_ratio']:.3f}, mean_final={mean_final:.4f}"
        ),
        "summary": {
            "n_runs": len(rows),
            "mean_final_test_acc": mean_final,
            "best_final_test_acc": best_row["final_test_acc"],
            "best_best_test_acc": best_row["best_test_acc"],
        },
    }


def submit_phase_from_decision(
    decision: dict[str, Any],
    project_root: Path,
    output_root: Path,
    log_path: Path,
) -> dict[str, Any] | None:
    if decision["kind"] == "idle":
        log_event(log_path, f"loop entering idle state: {decision['reason']}")
        return None

    base_env = {
        "EPOCHS": 200,
        "BATCH_SIZE": 256,
        "NUM_WORKERS": 8,
        "DEPTH": 5,
        "HIDDEN_WIDTH": 200,
        "DOWNSTREAM_WIDTH": 200,
        "DOWNSTREAM_LAYOUT": "aligned",
        "INPUT_NORMALIZATION": "standard",
        "INIT_MODE": "random",
        "INIT_DIST": "gaussian",
        "FORWARD_INIT_SCALE": 0.05,
        "FEEDBACK_INIT_SCALE": 1.0,
        "BAR_W_INIT_SCALE": 80.0,
        "BASE_LR": 0.005,
        "WEIGHT_DECAY": 0.0005,
        "LOSS_TYPE": "ce",
        "DOWNSTREAM_ACTIVATION": "linear",
        "OUTPUT_ACTIVATION": "linear",
        "SAL_UPDATE_VARIANT": "equation",
        "LR_W_RATIO": 0.25,
        "LR_V_RATIO": 0.01,
        "LR_BAR_W_RATIO": 5.0,
        "UPDATE_CLIP": 0.005,
        "STAGE1_EPOCHS": 5,
        "STAGE1_W_SCALE": 0.0,
        "STAGE1_V_SCALE": 1.0,
        "STAGE1_BAR_W_SCALE": 10.0,
        "STAGE1_BAR_V_SCALE": 1.0,
        "SGD_LIKE_ALPHA": 0.0,
        "SGD_LIKE_ALPHA_V": 0.0,
        "SGD_LIKE_ALPHA_BAR_W": 0.0,
        "OUTPUT_ROOT": str(output_root),
        "PROJECT_ROOT": str(project_root),
    }
    single_run_script = project_root / "slurm" / "run_cifar10_sal.sh"
    job_ids: list[int] = []

    if decision["kind"] == "fine_sweep":
        for alpha in decision["alphas"]:
            for lr_bar_v in decision["lr_bar_v_ratios"]:
                env = base_env | {
                    "SEED": 0,
                    "SGD_LIKE_ALPHA_BAR_V": alpha,
                    "LR_BAR_V_RATIO": lr_bar_v,
                }
                job_name = f"sal_barv_fine_a{str(alpha).replace('.', 'p')}_lr{str(lr_bar_v).replace('.', 'p')}"
                job_id = submit_sbatch(single_run_script, job_name, env, project_root)
                job_ids.append(job_id)
                log_event(
                    log_path,
                    f"submitted fine sweep job {job_id} alpha_bar_v={alpha:.2f} lr_bar_v={lr_bar_v:.3f}",
                )
        return {
            "name": "barv_alpha_fine",
            "job_ids": job_ids,
            "submitted_at": now_utc(),
            "status": "running",
            "decision_reason": decision["reason"],
            "alphas": decision["alphas"],
            "lr_bar_v_ratios": decision["lr_bar_v_ratios"],
        }

    if decision["kind"] == "validate_candidate":
        candidate = decision["candidate"]
        for seed in (1, 2, 3):
            env = base_env | {
                "SEED": seed,
                "SGD_LIKE_ALPHA_BAR_V": candidate["alpha_bar_v"],
                "LR_BAR_V_RATIO": candidate["lr_bar_v_ratio"],
            }
            job_name = (
                f"sal_barv_val_a{str(candidate['alpha_bar_v']).replace('.', 'p')}"
                f"_lr{str(candidate['lr_bar_v_ratio']).replace('.', 'p')}_s{seed}"
            )
            job_id = submit_sbatch(single_run_script, job_name, env, project_root)
            job_ids.append(job_id)
            log_event(
                log_path,
                f"submitted validation job {job_id} seed={seed} alpha_bar_v={candidate['alpha_bar_v']:.2f} "
                f"lr_bar_v={candidate['lr_bar_v_ratio']:.3f}",
            )
        return {
            "name": "barv_alpha_validate",
            "job_ids": job_ids,
            "submitted_at": now_utc(),
            "status": "running",
            "decision_reason": decision["reason"],
            "candidate": {
                "alpha_bar_v": candidate["alpha_bar_v"],
                "lr_bar_v_ratio": candidate["lr_bar_v_ratio"],
            },
        }

    raise RuntimeError(f"unsupported decision kind: {decision['kind']}")


def analyze_phase(phase: dict[str, Any], output_root: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows = load_rows(find_metrics_for_job_ids(output_root, phase["job_ids"]))
    if phase["name"] in {"barv_alpha_full", "barv_alpha_fine"}:
        return rows, decide_from_barv_alpha(rows)
    if phase["name"] == "barv_alpha_validate":
        return rows, decide_from_barv_validation(rows)
    raise RuntimeError(f"unsupported phase: {phase['name']}")


def run_loop(args: argparse.Namespace) -> None:
    project_root = Path(args.project_root).resolve()
    output_root = Path(args.output_root).resolve()
    state_path = Path(args.state_file).resolve()
    log_path = Path(args.log_file).resolve()

    if state_path.exists():
        state = load_state(state_path)
    else:
        if not args.init_phase or not args.init_job_id:
            raise RuntimeError("state file is missing; provide --init-phase and --init-job-id to bootstrap it")
        state = init_state(
            state_path=state_path,
            project_root=project_root,
            output_root=output_root,
            phase_name=args.init_phase,
            init_job_ids=[int(args.init_job_id)],
        )
        log_event(log_path, f"initialized loop state with phase={args.init_phase} job_id={args.init_job_id}")

    deadline = time.monotonic() + args.runtime_minutes * 60.0
    while True:
        state = load_state(state_path)
        phase = state.get("current_phase")

        if phase is None:
            log_event(log_path, "no active phase configured; sleeping")
        else:
            entries = active_slurm_entries([int(job_id) for job_id in phase["job_ids"]])
            if entries:
                log_event(
                    log_path,
                    f"phase={phase['name']} still active for jobs={phase['job_ids']} entries={entries[:4]}",
                )
            else:
                rows, decision = analyze_phase(phase, output_root)
                phase_record = dict(phase)
                phase_record["completed_at"] = now_utc()
                phase_record["status"] = "completed"
                phase_record["n_metrics"] = len(rows)
                phase_record["top_rows"] = [
                    {
                        "run_name": row["run_name"],
                        "best_test_acc": row["best_test_acc"],
                        "final_test_acc": row["final_test_acc"],
                        "alpha_bar_v": row["alpha_bar_v"],
                        "lr_bar_v_ratio": row["lr_bar_v_ratio"],
                        "seed": row["seed"],
                    }
                    for row in _sort_rows(rows)[:5]
                ]
                phase_record["decision"] = decision
                state.setdefault("history", []).append(phase_record)
                next_phase = submit_phase_from_decision(decision, project_root, output_root, log_path)
                state["current_phase"] = next_phase
                state["last_updated_at"] = now_utc()
                save_state(state_path, state)
                if next_phase is None:
                    log_event(log_path, "no new phase submitted; loop will continue idling")
                else:
                    log_event(
                        log_path,
                        f"advanced loop to phase={next_phase['name']} jobs={next_phase['job_ids']}",
                    )

        if args.once:
            return
        if time.monotonic() >= deadline:
            log_event(log_path, "runtime budget reached for this monitor instance")
            return
        time.sleep(args.poll_seconds)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Monitor SAL experiment phases and submit the next step.")
    parser.add_argument("--project-root", type=str, default=".")
    parser.add_argument("--output-root", type=str, required=True)
    parser.add_argument("--state-file", type=str, required=True)
    parser.add_argument("--log-file", type=str, required=True)
    parser.add_argument("--poll-seconds", type=int, default=300)
    parser.add_argument("--runtime-minutes", type=int, default=690)
    parser.add_argument("--init-phase", type=str, default="")
    parser.add_argument("--init-job-id", type=int, default=0)
    parser.add_argument("--once", action="store_true", default=False)
    return parser.parse_args()


def main() -> None:
    try:
        run_loop(parse_args())
    except Exception as exc:
        print(f"[autoloop] fatal: {exc}", file=sys.stderr)
        raise


if __name__ == "__main__":
    main()
