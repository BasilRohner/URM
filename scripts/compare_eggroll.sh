#!/usr/bin/env bash
# Run the EGGROLL-vs-gradient CPU comparison and write eggroll_vs_grad.png.
#   bash scripts/compare_eggroll.sh
# Hyperparams are env-overridable, e.g.:
#   ES_POP=48 ES_STEPS=300 GRAD_STEPS=600 bash scripts/compare_eggroll.sh
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]:-$0}")/.."
VENV=.venv-smoke

if [ ! -x "$VENV/bin/python" ]; then
  SYS=$(python3 -c 'import sys; print(sys.executable)')
  uv venv "$VENV" --python "$SYS"
  uv pip install --python "$VENV" --index-url https://download.pytorch.org/whl/cpu torch
  uv pip install --python "$VENV" einops pydantic numpy
fi
"$VENV/bin/python" -c "import matplotlib" 2>/dev/null || uv pip install --python "$VENV" matplotlib

if [ ! -s "$VENV/LD_LIBS.txt" ]; then
  dirname "$(find /nix/store -maxdepth 3 -name libstdc++.so.6 -path '*gcc*lib*' 2>/dev/null | head -1)" \
    2>/dev/null > "$VENV/LD_LIBS.txt" || echo > "$VENV/LD_LIBS.txt"
fi
LIBS=$(cat "$VENV/LD_LIBS.txt")
[ -n "$LIBS" ] && export LD_LIBRARY_PATH="$LIBS${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

# tiny tensors: single-threaded is far faster than 12-way BLAS thrash. Stream output.
export TORCH_THREADS="${TORCH_THREADS:-1}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONUNBUFFERED=1

set +e
"$VENV/bin/python" scripts/compare_eggroll_vs_grad.py 2>&1 | grep --line-buffered -v "Failed to initialize NumPy"
rc=${PIPESTATUS[0]}
set -e
exit "$rc"
