#!/bin/bash
# Stop training + plotter on Linux (mirrors PerfectDouCPP scripts/stop_all_linux.sh)
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"
pkill -f "build/perfectpao_train" || true
pkill -f "tools/plot_eval.py" || true
echo "stopped"