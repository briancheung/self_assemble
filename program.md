# self_assemble

This repository is an experiment loop for reproducing and extending Self-Assembling Learning (SAL) on CIFAR-10 MLPs on MIT Engaging / BCS.

## Experimentation

Each experiment runs as a Slurm batch job on a single GPU in `ou_bcs_normal`. Do not run training on login nodes. Launch single runs with `sbatch slurm/run_cifar10_sal.sh` or `sbatch slurm/run_cifar10_sgd.sh`, and launch sweeps with the relevant array script in `slurm/`.

The main entrypoints are:
- `experiments/cifar10_train.py` for one SAL or SGD run
- `experiments/cifar10_width_sweep.py` for downstream-width sweeps
- `sal/sal_mlp.py` for the SAL model and local update rules
- `sal/runner.py` for training loops, evaluation, scheduling, and JSON metrics logging
- `slurm/run_cifar10_sal.sh` and `slurm/*.sh` for the actual cluster launch surface

**What you CAN do:**
- Modify the SAL model, scheduling, initialization, learning-rate ratios, and training logic in `sal/` and `experiments/`.
- Modify or add Slurm launchers in `slurm/` so experiments are easy to reproduce and sweep.
- Add diagnostics to `metrics.json` when they help explain why a run succeeds, diverges, or collapses.
- Use subset runs (`--train-subset`, `--test-subset`) to screen ideas cheaply before promoting them to full CIFAR-10.

**What you should avoid unless the experiment explicitly requires it:**
- Changing the dataset itself or the basic CIFAR-10 evaluation protocol in `sal/data.py`. If you do that, your numbers stop being comparable to earlier runs.
- Running Python training commands directly on the login node.
- Installing new packages or changing the software environment as part of ordinary experimentation.
- Making multiple unrelated changes in one run. Keep experiments attributable.

**The goal is simple: maximize test accuracy while preserving stability.** In this repo the primary metric is `best_test_acc`, with `final_test_acc` as the stability check. A run that peaks high and then collapses is not as good as a run with slightly lower best accuracy but much better retained final accuracy. Divergence, non-finite loss, or repeated late collapse are failures even if the early epochs briefly look promising.

**Scheduler and storage constraints matter.** Every job should fit within the `12:00:00` walltime of `ou_bcs_normal`. Logs live under `logs/`, and outputs should go to `OUTPUT_ROOT`, which defaults to `/orcd/scratch/bcs/001/$USER/self_assemble`. Keep path handling portable by honoring `PROJECT_ROOT`, `DATA_ROOT`, and `OUTPUT_ROOT`.

**Subset-first criterion:** All else being equal, screen on a small subset first and promote only configurations that clearly beat chance and show the right learning dynamics. For this repo, a good default screen is `train_subset=2000`, `test_subset=1000`, one seed, then promote promising settings to full CIFAR-10 and multiple seeds.

**Simplicity criterion:** All else being equal, simpler is better. A change that improves `best_test_acc` by a tiny amount but adds a pile of brittle scheduling logic is suspect. A change that removes knobs, clarifies the mechanism, or makes the launch surface cleaner is valuable if performance is unchanged or better.

**The first run in a new line of work:** Start from the closest existing control, not from a brand new sweep. Re-run the relevant baseline or best-known neighboring configuration through Slurm, confirm that `metrics.json` appears where expected, and only then branch into new experiments.

## The experiment loop

The experiment should run on a dedicated branch, for example `experiments/<tag>` or `autoresearch/<tag>`, not directly on `main`.

LOOP FOREVER:

1. Look at the git state: current branch, current commit, and any local changes.
2. Inspect the latest relevant runs in `/orcd/scratch/bcs/001/$USER/self_assemble` and identify the exact baseline you are trying to beat.
3. Pick one concrete idea and implement it directly in the code or launch script.
4. git commit the experiment so the launched job is tied to a precise revision.
5. Launch the run with `sbatch`, never with a direct local training command. Use a single-run script for precise tests and an array script for narrow sweeps.
6. Monitor the job with `squeue`, `sacct`, and the Slurm logs in `logs/`.
7. When the job finishes, read the result from `metrics.json`. The single-run launcher prints the file path; the key fields are `best_test_acc`, `final_test_acc`, and `history`.
8. If `metrics.json` is missing or incomplete, treat the run as a crash or infrastructure failure. Read the matching `logs/%x_%j.err` and `logs/%x_%j.out`, fix the issue if it is trivial, and re-launch. If the idea itself is broken, discard it and move on.
9. Record the outcome in your experiment log, preserving at minimum: commit, run name, key hyperparameters, `best_test_acc`, `final_test_acc`, and whether the run diverged or collapsed late.
10. If the experiment clearly improves on the baseline, advance from that commit and build the next idea on top of it.
11. If it is equal, worse, unstable, or uninterpretable, revert to the previous good commit and try the next idea.

The idea is to behave like an autonomous researcher, but in this repo the loop must respect the cluster:
- keep jobs reproducible through checked-in Slurm scripts or explicit `sbatch` env overrides
- prefer narrow sweeps over broad unfocused grids
- use subset runs to eliminate bad ideas quickly
- promote only the winners to full-data and multi-seed validation

**NEVER STOP:** Once the experiment loop has begun (after the initial setup), do NOT pause to ask the human if you should continue. Do NOT ask "should I keep going?" or "is this a good stopping point?". The human might be asleep, or gone from a computer and expects you to continue working *indefinitely* until you are manually stopped. You are autonomous. If you run out of ideas, think harder — read papers referenced in the code, re-read the in-scope files for new angles, try combining previous near-misses, try more radical architectural changes. The loop runs until the human interrupts you, period.

**Timeout:** If a job sits pending for a long time, that is not a failure. If it starts running and clearly exceeds the intended budget or gets stuck, cancel it and treat that setting as a failure unless the longer runtime was the point of the experiment.

**Crashes:** If a run crashes because of a typo, missing env var, or bad CLI wiring, fix it and re-run. If it crashes because the idea is inherently unstable, log that as a failed experiment and move on.

**Never train on the login node:** Even quick neural-network tests belong in Slurm here. Local work on the login node is for reading code, editing files, summarizing metrics, and submitting jobs.
