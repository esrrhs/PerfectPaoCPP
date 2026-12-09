#!/bin/bash
# PerfectPao CPP - GPU launch script (Linux + NVIDIA/CUDA).
# Mirrors PerfectDouCPP scripts/run_all_linux.sh: plotter + training, auto-resume.
set -e
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"
mkdir -p logs ckpt_long

# LibTorch CUDA runtime libs (pip torch or extracted libtorch both work)
TORCH_LIB=$(python3 -c "import os,torch; print(os.path.join(os.path.dirname(torch.__file__), 'lib'))" 2>/dev/null || true)
if [ -n "$TORCH_LIB" ]; then
    export LD_LIBRARY_PATH="$TORCH_LIB:${LD_LIBRARY_PATH:-}"
fi

if ! pgrep -f "tools/plot_eval.py" >/dev/null 2>&1; then
    echo "[$(date -Is)] starting plotter"
    nohup python3 tools/plot_eval.py \
        --csv ckpt_long/eval_vs_rule.csv ckpt_long/eval_vs_pimc.csv \
        --labels "vs PlanAgent" "vs PIMC" \
        --out ckpt_long/eval_curves.png \
        --watch 30 >> logs/plotter.log 2>&1 &
fi

RESUME_FLAG=""
if [ -f ckpt_long/meta.txt ]; then
    echo "[$(date -Is)] resuming ckpt_long: $(tr '\n' ' ' < ckpt_long/meta.txt)"
    RESUME_FLAG="--resume ckpt_long"
fi

# threads: leave 2 cores for OS/plotter; games 768 + mb 2048 match the sibling
# project's benchmarked GPU recipe; lr/ent/oracle are fixed constants in code
echo "[$(date -Is)] launching perfectpao_train (cuda)"
exec ./build/perfectpao_train \
    --backend cuda --threads 16 --games 768 --mb 2048 \
    --out ckpt_long \
    --eval-every 200 --eval-decks 300 --eval-max-snapshots 10 \
    --pimc-every 500 --pimc-decks 30 --pimc-worlds 8 --pimc-iters 100 \
    --pimc-threads 4 --pimc-max-snapshots 10 \
    --snapshot-every 100 \
    $RESUME_FLAG "$@"