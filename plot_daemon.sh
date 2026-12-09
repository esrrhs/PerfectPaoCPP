#!/bin/bash
# launchd 守护：等 Trae 托管的 auto_plot 退出、且训练进程起来后，接管出图
set -u
PROJ_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$PROJ_DIR"
export PATH="/usr/bin:/bin:/usr/sbin:/sbin:$HOME/Library/Python/3.7/bin"
mkdir -p ckpt_demo/logs

# 等旧的 auto_plot 退出（即 Trae 关闭）
if [[ -f ckpt_demo/auto_plot.pid ]]; then
  OLD="$(cat ckpt_demo/auto_plot.pid 2>/dev/null)"
  while [[ -n "$OLD" ]] && kill -0 "$OLD" 2>/dev/null; do
    sleep 20
    OLD="$(cat ckpt_demo/auto_plot.pid 2>/dev/null)"
  done
fi
rm -f ckpt_demo/auto_plot.pid

# 等训练进程就绪（最多 1 小时）
for _ in $(seq 1 180); do
  TP="$(cat ckpt_demo/train.pid 2>/dev/null)"
  [[ -n "$TP" ]] && kill -0 "$TP" 2>/dev/null && break
  sleep 20
done

exec ./auto_plot.sh
