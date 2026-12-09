#!/bin/bash
# PerfectPao CPP - CPU launch script for the local Mac (half-resource budget).
# The launchd-managed variant lives in ../train_daemon.sh; this one is the
# portable nohup version for machines without launchd.
set -u
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

export DYLD_LIBRARY_PATH="$HOME/Library/Python/3.7/lib/python/site-packages/torch/lib:${DYLD_LIBRARY_PATH:-}"
export PATH="/usr/bin:/bin:/usr/sbin:/sbin:$HOME/Library/Python/3.7/bin"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
mkdir -p ckpt_demo/logs

if [ -f ckpt_demo/train.pid ] && kill -0 "$(cat ckpt_demo/train.pid)" 2>/dev/null; then
    echo "[skip] training already running: pid=$(cat ckpt_demo/train.pid)"
    exit 0
fi

RESUME_FLAG=""
[ -f ckpt_demo/meta.txt ] && RESUME_FLAG="--resume ckpt_demo"

LOG="ckpt_demo/logs/train_$(date +%Y%m%d_%H%M%S).log"
# half of 4 logical cores: 2 rollout threads + single-core learn (OMP=1),
# nice 10 so interactive apps win; lr fixed, step size governed by KL early stop
nohup nice -n 10 ./build/perfectpao_train \
    --backend cpu --threads 2 --games 256 --epochs 1 --lr 0.00011 \
    --updates 24000 --out ckpt_demo $RESUME_FLAG \
    --pimc-opp-prob 0.35 --pimc-opp-worlds 4 --pimc-opp-iters 60 \
    --eval-every 50 --eval-decks 100 \
    --pimc-every 250 --pimc-decks 30 --pimc-worlds 8 --pimc-iters 100 --pimc-threads 1 \
    --snapshot-every 100 > "$LOG" 2>&1 &
echo $! > ckpt_demo/train.pid
echo "[started] pid=$(cat ckpt_demo/train.pid) log=$LOG"