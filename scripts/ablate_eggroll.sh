#!/usr/bin/env bash
# scripts/ablate_eggroll.sh
#
# EGGROLL ES ablation sweep for URM (pretrain_eggroll.py).
#
# FACTORED, axis-decomposed grid: each ES step costs N*(antithetic?2:1) full ACT
# rollouts, so the full Cartesian product (6 pops x 4 ks x 2 anti x 4 transforms
# = 192 runs) is impractical AND cannot attribute effects. Instead we sweep each
# axis INDEPENDENTLY around fixed baselines:
#   Axis A: population size N        (baseline: k=1, anti=True, centered_rank)
#   Axis B: Pass@k TRAIN k           (baseline: N=64, anti=True, centered_rank)
#   Axis C: FULL fitness-shaping cross {antithetic on/off} x
#           {raw, mean_centered, zscore, centered_rank}  (N=64, k=2)
#   Axis D: Pass@k TRAIN metric      {token_acc, exact_acc, neg_loss}
#           (N=64, k=4) -- swept as a first-class axis
#   Pass@k EVAL (ARC pass_Ks)        : EVAL_PASS_KS, same for every run.
#
# Every run_name is AXIS-PREFIXED (axisA/axisB/axisC/axisD) so that no two axes
# can ever collide on run_name / checkpoint_path / wandb run, even when their
# descriptive suffixes coincide (e.g. the N=64 point in Axis A and the k=1 point
# in Axis B). This guarantees len(unique run_names) == len(total runs).
#
# Usage:
#   bash scripts/ablate_eggroll.sh quick
#   NPROC=8 DATA=data/arc-aug-1000 bash scripts/ablate_eggroll.sh full
set -euo pipefail

MODE="${1:-quick}"
NPROC="${NPROC:-8}"
DATA="${DATA:-data/arc-aug-1000}"
GBS="${GBS:-768}"
PROJECT="${PROJECT:-arcagi-eggroll}"
CKPT_ROOT="${CKPT_ROOT:-checkpoints/eggroll_ablation}"
EXTRA="${EXTRA:-}"                      # any additional hydra overrides

# Pass@k EVAL list handed to the ARC evaluator (wired via evaluators[0].pass_Ks).
# NOTE: verify this list-index override applies to the EvaluatorConfig extra
# field before the full sweep; if hydra rejects it, the value is already set in
# cfg_pretrain_eggroll.yaml, so drop this override and rely on the YAML default.
EVAL_PASS_KS="${EVAL_PASS_KS:-[1,2,5,10,100,1000]}"

if [[ "${MODE}" == "quick" ]]; then
  EPOCHS="${EPOCHS:-2000}"
  EVAL_INTERVAL="${EVAL_INTERVAL:-200}"
else
  EPOCHS="${EPOCHS:-200000}"
  EVAL_INTERVAL="${EVAL_INTERVAL:-10}"
fi

mkdir -p "${CKPT_ROOT}"

# Sampling temperature is coupled to the Pass@k TRAIN k: at k<=1 we want the
# deterministic low-variance argmax baseline (T<=0.05 triggers the argmax fast
# path in pass_at_k_fitness), while k>1 needs a real stochastic temperature so
# the k samples are diverse enough for best-of-k to matter. Callers that vary k
# MUST pass es_temperature themselves (see temp_for_k); the default below is the
# argmax baseline so a forgotten override never silently becomes a noisy T=1.0
# single draw.
K1_TEMP="${K1_TEMP:-0.05}"     # temperature for the k=1 argmax baseline
KK_TEMP="${KK_TEMP:-1.0}"      # temperature for stochastic k>1 sampling
temp_for_k() { if [[ "${1}" -le 1 ]]; then echo "${K1_TEMP}"; else echo "${KK_TEMP}"; fi; }

run_one() {
  # run_one <run_name> <extra hydra overrides...>
  local run_name="$1"; shift
  local ckpt="${CKPT_ROOT}/${run_name}"
  mkdir -p "${ckpt}"

  echo "=================================================================="
  echo "RUN: ${run_name}"
  echo "  overrides: $*"
  echo "  eval_pass_Ks=${EVAL_PASS_KS}"
  echo "=================================================================="

  # project_name is a declared top-level key in cfg_pretrain_eggroll.yaml, so a
  # plain (non-'+') override is valid against the struct-locked DictConfig.
  # ema is also a top-level key now, so ema=True is a plain override too.
  torchrun --nproc-per-node "${NPROC}" pretrain_eggroll.py \
    --config-name cfg_pretrain_eggroll \
    data_path="${DATA}" \
    global_batch_size="${GBS}" \
    epochs="${EPOCHS}" \
    eval_interval="${EVAL_INTERVAL}" \
    checkpoint_every_eval=True \
    es_sigma=0.02 \
    es_alpha=0.05 \
    es_rank=1 \
    puzzle_emb_mode=gradient \
    "evaluators.0.pass_Ks=${EVAL_PASS_KS}" \
    project_name="${PROJECT}" \
    run_name="${run_name}" \
    checkpoint_path="${ckpt}" \
    ema=True \
    "$@" ${EXTRA}
}

if [[ "${MODE}" == "quick" ]]; then
  echo "### QUICK GRID (smoke test: poke one axis at a time) ###"

  # Axis A (population), small
  for N in 8 32; do
    run_one "axisA_q_pop${N}" \
      es_population="${N}" es_pass_k=1 es_temperature="$(temp_for_k 1)" \
      es_antithetic=True es_fitness_transform=centered_rank \
      es_fitness_metric=token_acc
  done

  # Axis B (pass@k TRAIN k), fixed N=32
  for K in 1 4; do
    run_one "axisB_q_k${K}" \
      es_population=32 es_pass_k="${K}" es_temperature="$(temp_for_k "${K}")" \
      es_antithetic=True es_fitness_transform=centered_rank \
      es_fitness_metric=token_acc
  done

  # Axis C (fitness-shaping cross), N=32, k=2, reduced
  for ANTI in False True; do
    for T in raw centered_rank; do
      run_one "axisC_q_anti${ANTI}_${T}" \
        es_population=32 es_pass_k=2 es_temperature="$(temp_for_k 2)" \
        es_antithetic="${ANTI}" es_fitness_transform="${T}" \
        es_fitness_metric=token_acc
    done
  done

  echo "### QUICK GRID DONE ###"
  exit 0
fi

if [[ "${MODE}" == "full" ]]; then
  echo "### FULL FACTORED GRID (independent axes around fixed baselines) ###"

  # --- Axis A: population sweep (baseline: k=1, anti=True, centered_rank) ---
  for N in 8 16 32 64 128 256; do
    run_one "axisA_pop${N}_k1_antiTrue_centered_rank" \
      es_population="${N}" es_pass_k=1 es_temperature="$(temp_for_k 1)" \
      es_antithetic=True es_fitness_transform=centered_rank \
      es_fitness_metric=token_acc
  done

  # --- Axis B: Pass@k TRAIN k sweep (baseline: N=64, anti=True, centered_rank) ---
  for K in 1 2 4 8; do
    run_one "axisB_pop64_k${K}_antiTrue_centered_rank" \
      es_population=64 es_pass_k="${K}" es_temperature="$(temp_for_k "${K}")" \
      es_antithetic=True es_fitness_transform=centered_rank \
      es_fitness_metric=token_acc
  done

  # --- Axis C: FULL fitness-shaping cross {antithetic} x {transform}, N=64 k=2 ---
  for ANTI in False True; do
    for T in raw mean_centered zscore centered_rank; do
      run_one "axisC_pop64_k2_anti${ANTI}_${T}" \
        es_population=64 es_pass_k=2 es_temperature="$(temp_for_k 2)" \
        es_antithetic="${ANTI}" es_fitness_transform="${T}" \
        es_fitness_metric=token_acc
    done
  done

  # --- Axis D: Pass@k TRAIN metric sweep (first-class axis), N=64, k=4 ---
  for M in token_acc exact_acc neg_loss; do
    run_one "axisD_pop64_k4_metric_${M}" \
      es_population=64 es_pass_k=4 es_temperature="$(temp_for_k 4)" \
      es_antithetic=True es_fitness_transform=centered_rank \
      es_fitness_metric="${M}"
  done

  echo "### FULL FACTORED GRID DONE ###"
  exit 0
fi

echo "Unknown mode '${MODE}'. Use 'quick' or 'full'." >&2
exit 1
