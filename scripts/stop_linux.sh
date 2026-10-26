#!/bin/bash
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"
pkill -f "build/perfectpao_train" || true
pkill -f "tools/plot_eval.py" || true
echo "stopped"
