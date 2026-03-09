# Self-Assembling Learning (SAL) Reproduction Starter

This repository now contains a first-pass reproduction scaffold for:
- Paper: "A Biological Circuit for Gradient Learning and Self-Assembly" (arXiv:2412.20018)
- URL: https://arxiv.org/abs/2412.20018

Current scope:
- CIFAR-10, 5-layer MLP (input/output included), hidden width 200
- SAL training with four plastic matrices (`W`, `V`, `barW`, `barV`)
- SGD baseline with matched MLP shape
- Downstream-width sweep to reproduce the overparameterization trend (Figure 2 style)

## Files

- `experiments/cifar10_train.py`: run one SAL or SGD training run
- `experiments/cifar10_width_sweep.py`: sweep downstream width ratios for SAL
- `sal/sal_mlp.py`: SAL model and update rules
- `sal/runner.py`: training/evaluation loops and JSON metrics logging
- `slurm/run_cifar10_sal.sh`: batch script for one SAL run
- `slurm/run_cifar10_sal_random_recovery_array.sh`: subset-only array to debug random-init SAL
- `slurm/run_cifar10_sal_random_stage1_depth_array.sh`: strict-random array for staged coupling training + depth diagnostics
- `slurm/run_cifar10_sal_random_transport_array.sh`: depth-5 strict-random transport sweep over downstream width and stage-2 ramp
- `slurm/run_cifar10_sgd.sh`: batch script for one SGD baseline run
- `slurm/run_cifar10_width_sweep.sh`: Slurm array for width-ratio sweep

## Local smoke run

```bash
python experiments/cifar10_train.py \
  --method sal \
  --epochs 1 \
  --train-subset 1024 \
  --test-subset 1024 \
  --batch-size 256 \
  --run-name smoke_sal
```

## Cluster usage (Engaging/BCS)

Run a single SAL benchmark job:

```bash
sbatch slurm/run_cifar10_sal.sh
```

Run matched SGD baseline:

```bash
sbatch slurm/run_cifar10_sgd.sh
```

Run downstream-width sweep as an array job:

```bash
sbatch slurm/run_cifar10_width_sweep.sh
```

Run the random-init recovery subset sweep:

```bash
sbatch slurm/run_cifar10_sal_random_recovery_array.sh
```

Run the staged strict-random follow-up sweep:

```bash
sbatch slurm/run_cifar10_sal_random_stage1_depth_array.sh
```

Run the depth-5 strict-random transport sweep:

```bash
sbatch slurm/run_cifar10_sal_random_transport_array.sh
```

## Autonomous Codex Loop

For a generic autonomous research loop driven by the local `codex` CLI and [`program.md`](program.md), use:

```bash
python experiments/codex_research_loop.py \
  --output-root /orcd/scratch/bcs/001/$USER/self_assemble
```

On Engaging / BCS, the recommended launcher is:

```bash
sbatch slurm/run_codex_research_loop.sh
```

Notes:
- `codex` must already be installed and authenticated on the node that runs the loop.
- The loop appends durable experiment notes to `logs/codex_research_journal.md`.
- Supervisor state and per-iteration Codex transcripts are written under `logs/codex_research_loop/`.
- The default loop mode is fully autonomous: `CODEX_SANDBOX=danger-full-access` and `CODEX_APPROVAL_POLICY=never`.
- Useful submit-time overrides include `CODEX_MODEL=...`, `CODEX_SEARCH=1`, `ITERATION_TIMEOUT_MINUTES=...`, and `EXTRA_INSTRUCTION_FILE=...`.

Useful overrides (at submit time):

```bash
SEED=0 EPOCHS=50 BASE_LR=0.005 sbatch slurm/run_cifar10_sal.sh
SEEDS=0,1,2 RATIO_LIST=1.0,2.0,4.0,5.0,7.5,8.0,10.0 sbatch slurm/run_cifar10_width_sweep.sh
FORWARD_INIT_SCALE=0.1 FEEDBACK_INIT_SCALE=1.0 SGD_LIKE_ALPHA=0.25 WARMUP_EPOCHS=8 WARMUP_W_SCALE=0.1 WARMUP_V_SCALE=4 WARMUP_BAR_W_SCALE=4 WARMUP_BAR_V_SCALE=4 sbatch slurm/run_cifar10_sal.sh
```

Initialization modes:
- `init_mode=random`: initialize `W`, `V`, `barW`, and `barV` from the requested random distribution.
- `init_mode=sgd_like`: keep `W` random, but set `V` and `barV` near rectangular identity and `barW` near the overlapping block of `W^T`.
- `sgd_like_alpha`: interpolate the coupling path between fully random (`0.0`) and `sgd_like` couplings (`1.0`) while leaving `W` randomly initialized.

## Outputs

Each run writes:
- `metrics.json` under `$OUTPUT_ROOT/<run_name>/metrics.json`

Sweep summary files:
- `$OUTPUT_ROOT/<run_name>/summary.json`
- `$OUTPUT_ROOT/<run_name>/summary.csv`

## Notes on faithfulness to the paper

Implemented details aligned to paper text and appendix:
- Batch size default `256`
- Upstream ReLU in hidden layers with linear output, downstream default linear (`D_d = I`)
- Local SAL updates for `W, V, barW, barV`
- Default SAL LR ratio initialized from the paper's CIFAR heatmap trend:
  - `eta_W : eta_V : eta_barW : eta_barV = 1.0 : 0.5 : 2.0 : 1.0`

Open choices not fully specified in the paper text (kept configurable):
- Objective (`ce` default, `mse` option)
- Exact regularization strength and optimizer schedule
- Exact number of seeds for final table matching
