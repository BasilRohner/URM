#!/usr/bin/env bash
# Provision a CPU venv (once) and run the EGGROLL ES smoke test.
#   bash scripts/smoke_eggroll.sh
#
# CPU-only, no GPU/flash-attn needed. Validates ES correctness against the real
# URM model (exact restore, seed determinism, weights move, finite Pass@k fitness).
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]:-$0}")/.."
VENV=.venv-smoke

# 1) venv from the SYSTEM python (uv's managed CPython won't run on NixOS)
if [ ! -x "$VENV/bin/python" ]; then
  SYS=$(python3 -c 'import sys; print(sys.executable)')
  echo "[smoke] creating $VENV from $SYS"
  uv venv "$VENV" --python "$SYS"
  uv pip install --python "$VENV" --index-url https://download.pytorch.org/whl/cpu torch
  uv pip install --python "$VENV" einops pydantic numpy
fi

# 2) NixOS: torch's manylinux wheels need libstdc++/libgomp from nix's gcc lib.
#    (No-op on distros where torch finds them via the default loader path.)
if [ ! -s "$VENV/LD_LIBS.txt" ]; then
  dirname "$(find /nix/store -maxdepth 3 -name libstdc++.so.6 -path '*gcc*lib*' 2>/dev/null | head -1)" \
    2>/dev/null > "$VENV/LD_LIBS.txt" || echo > "$VENV/LD_LIBS.txt"
fi
LIBS=$(cat "$VENV/LD_LIBS.txt")
[ -n "$LIBS" ] && export LD_LIBRARY_PATH="$LIBS${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

# 3) run (filter the harmless "Failed to initialize NumPy" torch notice, keep exit code)
set +e
"$VENV/bin/python" scripts/smoke_eggroll.py 2>&1 | grep --line-buffered -v "Failed to initialize NumPy"
rc=${PIPESTATUS[0]}
set -e
exit "$rc"
