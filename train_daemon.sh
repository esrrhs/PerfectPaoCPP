#!/bin/bash
# launchd 守护：等待现有训练退出后接管，从最近存档续训
# 由 launchctl 托管，退出 Trae / 关闭终端都不影响

set -u
PROJ_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$PROJ_DIR"

export DYLD_LIBRARY_PATH="$HOME/Library/Python/3.7/lib/python/site-packages/torch/lib:${DYLD_LIBRARY_PATH:-}"
export PATH="/usr/bin:/bin:/usr/sbin:/sbin:$HOME/Library/Python/3.7/bin"
# 与 PerfectDouCPP 一致：torch/LibTorch 推理与训练不另开线程池，
# 多核全部交给手动 rollout 线程（--threads）
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
mkdir -p ckpt_demo/logs

# 参数扫描（com.perfectpao.bench）未结束时先等它，避免两边互相等待/抢核
while /bin/launchctl list 2>/dev/null | awk '{print $3}' | grep -qx com.perfectpao.bench; do
  sleep 30
done

# 等待已在运行的训练退出，避免两个进程同时写同一 out 目录
while pgrep -f 'perfectpao_train --backend cpu' >/dev/null 2>&1; do
  sleep 20
done

# 已达到目标 update 则挂起，避免 launchd keepalive 空转刷日志
TARGET=24000
LAST="$(sed -n 's/^update //p' ckpt_demo/meta.txt 2>/dev/null)"
if [[ -n "$LAST" ]] && (( LAST >= TARGET )); then
  echo "[$(date '+%F %T')] target reached ($LAST/$TARGET), idling" >> ckpt_demo/logs/daemon.log
  exec sleep 86400
fi

LOG="ckpt_demo/logs/train_$(date +%Y%m%d_%H%M%S).log"
echo "$$" > ckpt_demo/train.pid

# 续训 u20000→u24000：运行参数沿用我们自己的上一段配置
# （games 256、epochs 1、threads 2、PIMC 联赛 0.35 @4x60、rule 0.15、
#   评估 Rule 300 局/50 轮 + PIMC 90 局/250 轮）
# lr 取上一段的 1.1e-4 恒定（退火机制已删），步长由 KL 早停控制
# 资源上限：4 逻辑核只用一半 —— rollout 2 线程 + 学习单核(OMP=1)，
# 评估 1 线程；nice 10 让交互应用优先，避免整机过热降频
exec nice -n 10 ./build/perfectpao_train \
  --backend cpu --threads 2 --games 256 --epochs 1 --lr 0.00011 \
  --updates $TARGET \
  --out ckpt_demo --resume ckpt_demo \
  --pimc-opp-prob 0.35 --pimc-opp-worlds 4 --pimc-opp-iters 60 \
  --eval-every 50 --eval-decks 100 \
  --pimc-every 250 --pimc-decks 30 --pimc-worlds 8 --pimc-iters 100 --pimc-threads 1 \
  --snapshot-every 100 > "$LOG" 2>&1
