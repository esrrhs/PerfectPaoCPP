#!/bin/bash
# Stop the local Mac training + plotter (launchd jobs restart on next keepalive;
# remove them first with: launchctl remove com.perfectpao.train / .plot)
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"
[ -f ckpt_demo/train.pid ] && kill "$(cat ckpt_demo/train.pid)" 2>/dev/null
[ -f ckpt_demo/auto_plot.pid ] && kill "$(cat ckpt_demo/auto_plot.pid)" 2>/dev/null
echo "stopped"