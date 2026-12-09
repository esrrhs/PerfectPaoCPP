#!/bin/bash
# CPU 吞吐量参数扫描：等训练进程结束后自动运行，结果写 bench/results.csv
# 指标：games/s 与 samples/s（取 warmup 之后的平均值）
set -u
PROJ_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$PROJ_DIR"
mkdir -p bench/logs bench/out

DONE=bench/.done
[[ -f "$DONE" ]] && exit 0

LOG=bench/logs/sweep.log
log() { echo "[$(date '+%F %T')] $*" >> "$LOG"; }

# 等训练（launchd 守护在跑满目标后会挂起成 sleep，不会匹配）
while pgrep -f './build/perfectpao_train' >/dev/null 2>&1; do sleep 30; done
sleep 5
log "training finished, starting sweep"

N=16
OUT=bench/results.csv
echo "threads,games,mb,epochs,omp,mean_wall_s,mean_learn_s,mean_train_n,games_per_s,samples_per_s" > "$OUT"

run() {
  local t=$1 g=$2 mb=$3 ep=$4 omp=${5:-0}
  local tag="t${t}_g${g}_mb${mb}_e${ep}_omp${omp}"
  local lf="bench/logs/$tag.log"
  local U
  U=$(awk '/^update/{print $2}' ckpt_demo/meta.txt 2>/dev/null)
  U=${U:-0}
  local ENV=""
  [[ "$omp" == 1 ]] && ENV="OMP_NUM_THREADS=1 MKL_NUM_THREADS=1"
  log "run $tag (start=$((U+1)))"
  env $ENV ./build/perfectpao_train --backend cpu --threads "$t" --games "$g" --mb "$mb" --epochs "$ep" \
    --updates $((U + N)) --out bench/out --resume ckpt_demo \
    --eval-every 0 --pimc-every 0 --snapshot-every 0 > "$lf" 2>&1
  grep -E '^upd' "$lf" | tail -n +3 | awk -v t="$t" -v g="$g" -v mb="$mb" -v ep="$ep" -v omp="$omp" '
    {w=$5+0; l=$7+0; n=$NF+0; sw+=w; sl+=l; sn+=n; c++}
    END {
      if (c == 0) { printf "%s,%s,%s,%s,%s,0,0,0,0,0\n", t, g, mb, ep, omp; exit }
      mw=sw/c; ml=sl/c; mn=sn/c;
      printf "%s,%s,%s,%s,%s,%.2f,%.2f,%.0f,%.1f,%.0f\n", t, g, mb, ep, omp, mw, ml, mn, g/mw, mn/mw
    }' >> "$OUT"
  log "done $tag: $(tail -1 "$OUT")"
}

# A: rollout 线程数
run 1 256 2048 2
run 2 256 2048 2
run 4 256 2048 2
# B: 每步局数
run 4 128 2048 2
run 4 512 2048 2
# C: minibatch
run 4 256 1024 2
run 4 256 4096 2
# D: epochs
run 4 256 2048 1
# E: OMP 对照（与上面 t4/g256/mb2048/e2 对比）
run 4 256 2048 2 1

touch "$DONE"
log "sweep complete"
/bin/launchctl remove com.perfectpao.bench
