#!/usr/bin/env bash
# EGGROLL ES training for URM (pretrain_eggroll.py) — one configuration, resumable.
# Checkpoints to checkpoints/$RUN_NAME every eval; re-submitting after a timeout
# resumes from the latest checkpoint, so the 24 h cap just means "run, requeue,
# continue". Every ES/Pass@k knob is env-overridable.
#
# Submit from the project root:
#   sbatch scripts/run_eggroll.sbatch
#   RUN_NAME=pop128_k4 ES_POPULATION=128 ES_PASS_K=4 sbatch scripts/run_eggroll.sbatch
#
#SBATCH --job-name=eggroll
#SBATCH --output=logs/eggroll-%j.out
#SBATCH --error=logs/eggroll-%j.out
#SBATCH --open-mode=append
#SBATCH --time=24:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --gres=gpu:4
#SBATCH --account=disco-all
#SBATCH --partition=disco.all.scratch

set -euo pipefail

PROJECT_DIR="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/.." && pwd)}"
cd "$PROJECT_DIR"
mkdir -p logs
set -a; [ -f .env ] && source .env; set +a          # WANDB_API_KEY etc.
export PYTHONUNBUFFERED=1

# ---- run knobs (override via env) -----------------------------------------
RUN_NAME="${RUN_NAME:-eggroll_pop32_k1}"
DATA="${DATA:-data/arc1concept-aug-1000}"
GBS="${GBS:-768}"
EPOCHS="${EPOCHS:-200000}"
EVAL_INTERVAL="${EVAL_INTERVAL:-2000}"
SEED="${SEED:-0}"

ES_POPULATION="${ES_POPULATION:-32}"
ES_PASS_K="${ES_PASS_K:-1}"
ES_TEMPERATURE="${ES_TEMPERATURE:-0.05}"      # low -> argmax baseline; raise for k>1
ES_ANTITHETIC="${ES_ANTITHETIC:-True}"
ES_FITNESS_TRANSFORM="${ES_FITNESS_TRANSFORM:-centered_rank}"
ES_FITNESS_METRIC="${ES_FITNESS_METRIC:-token_acc}"
ES_SIGMA="${ES_SIGMA:-0.02}"
ES_ALPHA="${ES_ALPHA:-0.05}"
ES_RANK="${ES_RANK:-1}"
PUZZLE_EMB_MODE="${PUZZLE_EMB_MODE:-gradient}"
EVAL_PASS_KS="${EVAL_PASS_KS:-[1,2,5,10,100,1000]}"

CKPT="checkpoints/${RUN_NAME}"
mkdir -p "$CKPT"

# GPUs actually allocated -> torchrun ranks (override with NPROC=...)
NPROC="${NPROC:-$(nvidia-smi -L 2>/dev/null | wc -l)}"
[ "${NPROC:-0}" -ge 1 ] || NPROC=1

[ -d "$DATA" ] || { echo "ERROR: dataset '$DATA' not found. Build it first, e.g.:"; \
  echo "  uv run python -m data.build_arc_dataset --input-file-prefix kaggle/combined/arc-agi --output-dir $DATA --subsets training evaluation concept --test-set-name evaluation"; exit 1; }

# resume only when a checkpoint already exists (load_checkpoint=latest would fail on a fresh run)
RESUME=""
if compgen -G "$CKPT/step_*.pt" >/dev/null 2>&1; then RESUME="load_checkpoint=latest"; fi

echo "host=$(hostname) gpus=$NPROC run=$RUN_NAME data=$DATA seed=$SEED start=$(date -Is)"
echo "${RESUME:+resuming from $CKPT}${RESUME:-fresh run}"

# ---- env provisioning (uv; first run only, then reused across requeues) ----
[ -d .venv ] || { uv python install 3.12; uv venv --python 3.12 .venv; }
source .venv/bin/activate
uv pip install -q -r requirements.txt
python -c "import flash_attn" 2>/dev/null || uv pip install flash-attn --no-build-isolation   # needs a CUDA toolchain (nvcc)

# ---- launch ----------------------------------------------------------------
rc=0
torchrun --nproc-per-node "$NPROC" pretrain_eggroll.py \
  --config-name cfg_pretrain_eggroll \
  data_path="$DATA" global_batch_size="$GBS" \
  epochs="$EPOCHS" eval_interval="$EVAL_INTERVAL" seed="$SEED" \
  es_population="$ES_POPULATION" es_pass_k="$ES_PASS_K" es_temperature="$ES_TEMPERATURE" \
  es_antithetic="$ES_ANTITHETIC" es_fitness_transform="$ES_FITNESS_TRANSFORM" \
  es_fitness_metric="$ES_FITNESS_METRIC" \
  es_sigma="$ES_SIGMA" es_alpha="$ES_ALPHA" es_rank="$ES_RANK" \
  puzzle_emb_mode="$PUZZLE_EMB_MODE" \
  "evaluators.0.pass_Ks=$EVAL_PASS_KS" \
  project_name="${WANDB_PROJECT:-arcagi-eggroll}" run_name="$RUN_NAME" \
  checkpoint_path="$CKPT" ema=True ${RESUME} || rc=$?

echo "exit=$rc end=$(date -Is)"
exit $rc
