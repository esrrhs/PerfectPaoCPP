#!/bin/bash
set -e
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"
mkdir -p logs ckpt_long

if command -v python3.12 >/dev/null 2>&1; then
    TORCH_LIB=$(python3.12 -c "import os,torch; print(os.path.join(os.path.dirname(torch.__file__), 'lib'))" 2>/dev/null || true)
    if [ -n "$TORCH_LIB" ]; then
        export LD_LIBRARY_PATH="$TORCH_LIB:${LD_LIBRARY_PATH:-}"
    fi
fi
export CUDA_VISIBLE_DEVICES=""
export PYTHONUNBUFFERED=1

if ! pgrep -f "tools/plot_eval.py" >/dev/null 2>&1; then
    echo "[$(date -Is)] Starting plotter..."
    PYTHON_BIN="python3.12"
    if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
        PYTHON_BIN="python3"
    fi
    nohup "$PYTHON_BIN" tools/plot_eval.py \
        --csv ckpt_long/eval_vs_rule.csv ckpt_long/eval_vs_pimc.csv \
        --labels "vs PlanAgent" "vs PIMC" \
        --out ckpt_long/eval_curves.png \
        --watch 300 >> logs/plotter.log 2>&1 &
fi

RESUME_FLAG=""
if [ -f "ckpt_long/meta.txt" ]; then
    echo "[$(date -Is)] Resuming ckpt_long: $(cat ckpt_long/meta.txt | tr '\n' ' ')"
    RESUME_FLAG="--resume ckpt_long"
else
    echo "[$(date -Is)] Starting fresh training into ckpt_long"
fi

echo "[$(date -Is)] Launching perfectpao_train..."
exec ./build/perfectpao_train \
    --backend cpu \
    --threads 2 \
    --games 64 \
    --mb 512 \
    --updates 5000000 \
    --eval-every 200 \
    --eval-decks 150 \
    --eval-max-snapshots 10 \
    --snapshot-every 50 \
    --pimc-every 500 \
    --pimc-decks 50 \
    --pimc-worlds 16 \
    --pimc-iters 400 \
    --pimc-threads 2 \
    --out ckpt_long \
    $RESUME_FLAG
