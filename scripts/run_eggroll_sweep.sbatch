#!/usr/bin/env bash
# EGGROLL ES ablation sweep for URM as a SLURM job array — one array task per
# ablation cell. Each cell maps to a set of env knobs and delegates to
# scripts/run_eggroll.sbatch (run as plain bash, so its #SBATCH lines are inert)
# for provisioning + resumable launch. Every cell checkpoints independently and
# resumes on requeue.
#
# Axes: A population, B Pass@k-train k, C {antithetic}x{shaping}, D train metric.
# Pass@k EVAL (ARC pass_Ks) is reported every run via the shared default.
#
#   sbatch scripts/run_eggroll_sweep.sbatch                 # full grid (21 cells)
#   sbatch --array=0-5 scripts/run_eggroll_sweep.sbatch     # just Axis A
#
#SBATCH --job-name=eggroll-sweep
#SBATCH --output=logs/eggroll-sweep-%A_%a.out
#SBATCH --error=logs/eggroll-sweep-%A_%a.out
#SBATCH --open-mode=append
#SBATCH --time=24:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --gres=gpu:4
#SBATCH --account=disco-all
#SBATCH --partition=disco.all.scratch
#SBATCH --array=0-20%4

set -euo pipefail

PROJECT_DIR="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/.." && pwd)}"
cd "$PROJECT_DIR"
mkdir -p logs

# One entry per ablation cell (temperature tracks k: 0.05 -> argmax baseline, 1.0 -> stochastic).
CELLS=(
  # Axis A: population (k=1, antithetic, centered_rank, token_acc)
  "RUN_NAME=axisA_pop8   ES_POPULATION=8   ES_PASS_K=1 ES_TEMPERATURE=0.05 ES_ANTITHETIC=True ES_FITNESS_TRANSFORM=centered_rank ES_FITNESS_METRIC=token_acc"
  "RUN_NAME=axisA_pop16  ES_POPULATION=16  ES_PASS_K=1 ES_TEMPERATURE=0.05 ES_ANTITHETIC=True ES_FITNESS_TRANSFORM=centered_rank ES_FITNESS_METRIC=token_acc"
  "RUN_NAME=axisA_pop32  ES_POPULATION=32  ES_PASS_K=1 ES_TEMPERATURE=0.05 ES_ANTITHETIC=True ES_FITNESS_TRANSFORM=centered_rank ES_FITNESS_METRIC=token_acc"
  "RUN_NAME=axisA_pop64  ES_POPULATION=64  ES_PASS_K=1 ES_TEMPERATURE=0.05 ES_ANTITHETIC=True ES_FITNESS_TRANSFORM=centered_rank ES_FITNESS_METRIC=token_acc"
  "RUN_NAME=axisA_pop128 ES_POPULATION=128 ES_PASS_K=1 ES_TEMPERATURE=0.05 ES_ANTITHETIC=True ES_FITNESS_TRANSFORM=centered_rank ES_FITNESS_METRIC=token_acc"
  "RUN_NAME=axisA_pop256 ES_POPULATION=256 ES_PASS_K=1 ES_TEMPERATURE=0.05 ES_ANTITHETIC=True ES_FITNESS_TRANSFORM=centered_rank ES_FITNESS_METRIC=token_acc"
  # Axis B: Pass@k train k (pop=64, antithetic, centered_rank, token_acc)
  "RUN_NAME=axisB_pop64_k1 ES_POPULATION=64 ES_PASS_K=1 ES_TEMPERATURE=0.05 ES_ANTITHETIC=True ES_FITNESS_TRANSFORM=centered_rank ES_FITNESS_METRIC=token_acc"
  "RUN_NAME=axisB_pop64_k2 ES_POPULATION=64 ES_PASS_K=2 ES_TEMPERATURE=1.0  ES_ANTITHETIC=True ES_FITNESS_TRANSFORM=centered_rank ES_FITNESS_METRIC=token_acc"
  "RUN_NAME=axisB_pop64_k4 ES_POPULATION=64 ES_PASS_K=4 ES_TEMPERATURE=1.0  ES_ANTITHETIC=True ES_FITNESS_TRANSFORM=centered_rank ES_FITNESS_METRIC=token_acc"
  "RUN_NAME=axisB_pop64_k8 ES_POPULATION=64 ES_PASS_K=8 ES_TEMPERATURE=1.0  ES_ANTITHETIC=True ES_FITNESS_TRANSFORM=centered_rank ES_FITNESS_METRIC=token_acc"
  # Axis C: {antithetic} x {shaping} (pop=64, k=2, token_acc)
  "RUN_NAME=axisC_antiFalse_raw           ES_POPULATION=64 ES_PASS_K=2 ES_TEMPERATURE=1.0 ES_ANTITHETIC=False ES_FITNESS_TRANSFORM=raw           ES_FITNESS_METRIC=token_acc"
  "RUN_NAME=axisC_antiFalse_mean_centered ES_POPULATION=64 ES_PASS_K=2 ES_TEMPERATURE=1.0 ES_ANTITHETIC=False ES_FITNESS_TRANSFORM=mean_centered ES_FITNESS_METRIC=token_acc"
  "RUN_NAME=axisC_antiFalse_zscore        ES_POPULATION=64 ES_PASS_K=2 ES_TEMPERATURE=1.0 ES_ANTITHETIC=False ES_FITNESS_TRANSFORM=zscore        ES_FITNESS_METRIC=token_acc"
  "RUN_NAME=axisC_antiFalse_centered_rank ES_POPULATION=64 ES_PASS_K=2 ES_TEMPERATURE=1.0 ES_ANTITHETIC=False ES_FITNESS_TRANSFORM=centered_rank ES_FITNESS_METRIC=token_acc"
  "RUN_NAME=axisC_antiTrue_raw            ES_POPULATION=64 ES_PASS_K=2 ES_TEMPERATURE=1.0 ES_ANTITHETIC=True  ES_FITNESS_TRANSFORM=raw           ES_FITNESS_METRIC=token_acc"
  "RUN_NAME=axisC_antiTrue_mean_centered  ES_POPULATION=64 ES_PASS_K=2 ES_TEMPERATURE=1.0 ES_ANTITHETIC=True  ES_FITNESS_TRANSFORM=mean_centered ES_FITNESS_METRIC=token_acc"
  "RUN_NAME=axisC_antiTrue_zscore         ES_POPULATION=64 ES_PASS_K=2 ES_TEMPERATURE=1.0 ES_ANTITHETIC=True  ES_FITNESS_TRANSFORM=zscore        ES_FITNESS_METRIC=token_acc"
  "RUN_NAME=axisC_antiTrue_centered_rank  ES_POPULATION=64 ES_PASS_K=2 ES_TEMPERATURE=1.0 ES_ANTITHETIC=True  ES_FITNESS_TRANSFORM=centered_rank ES_FITNESS_METRIC=token_acc"
  # Axis D: Pass@k train metric (pop=64, k=4, antithetic, centered_rank)
  "RUN_NAME=axisD_metric_token_acc ES_POPULATION=64 ES_PASS_K=4 ES_TEMPERATURE=1.0 ES_ANTITHETIC=True ES_FITNESS_TRANSFORM=centered_rank ES_FITNESS_METRIC=token_acc"
  "RUN_NAME=axisD_metric_exact_acc ES_POPULATION=64 ES_PASS_K=4 ES_TEMPERATURE=1.0 ES_ANTITHETIC=True ES_FITNESS_TRANSFORM=centered_rank ES_FITNESS_METRIC=exact_acc"
  "RUN_NAME=axisD_metric_neg_loss  ES_POPULATION=64 ES_PASS_K=4 ES_TEMPERATURE=1.0 ES_ANTITHETIC=True ES_FITNESS_TRANSFORM=zscore        ES_FITNESS_METRIC=neg_loss"
)

idx="${SLURM_ARRAY_TASK_ID:?run under sbatch --array, or set SLURM_ARRAY_TASK_ID}"
[ "$idx" -lt "${#CELLS[@]}" ] || { echo "array index $idx out of range (have ${#CELLS[@]} cells)"; exit 1; }

echo "cell $idx/${#CELLS[@]}: ${CELLS[$idx]}"
env ${CELLS[$idx]} bash scripts/run_eggroll.sbatch
