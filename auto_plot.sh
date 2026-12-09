#!/bin/bash
# 按训练迭代数重画评测曲线 (不是按时间)
# - 触发条件(任一满足)：
#   1) 评测 CSV 新增了数据点（新的评测结果落地）
#   2) 训练 update 数相比上次渲染又前进了 >= PLOT_EVERY 个 update
# - 轻量轮询(POLL=20s)只用于感知进度，渲染仍由迭代数/数据变化驱动
# - 训练进程结束后做最后一次渲染再退出
# - 自带 pidfile 防重复启动；可重复执行安全
# 用法: ./auto_plot.sh   (过夜: caffeinate -i ./auto_plot.sh)

set -u

PROJ_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$PROJ_DIR"
export PATH="$HOME/Library/Python/3.7/bin:$PATH"

TRAIN_PIDFILE="ckpt_demo/train.pid"
AP_PIDFILE="ckpt_demo/auto_plot.pid"
LOG="ckpt_demo/logs/auto_plot.log"
POLL=20            # 轮询秒数(仅感知进度)
PLOT_EVERY=50      # 每前进多少个 update 至少重画一次(默认对齐评测间隔)
mkdir -p ckpt_demo/logs

# 防重复：已有存活的 auto_plot 则跳过
if [[ -f "$AP_PIDFILE" ]]; then
  OLD="$(cat "$AP_PIDFILE" 2>/dev/null)"
  if [[ -n "$OLD" ]] && kill -0 "$OLD" 2>/dev/null; then
    echo "[skip] auto_plot 已在运行: pid=$OLD"; exit 0
  fi
  rm -f "$AP_PIDFILE"
fi
echo $$ > "$AP_PIDFILE"
trap 'rm -f "$AP_PIDFILE"' EXIT

log(){ echo "[$(date '+%F %T')] $*" >> "$LOG"; }

latest_train_log(){ ls -t ckpt_demo/logs/train_*.log 2>/dev/null | head -1; }
cur_update(){   # 最新训练日志里最后一个 upd 的 update 号，取不到则 0
  local lf; lf="$(latest_train_log)"
  [[ -z "$lf" ]] && { echo 0; return; }
  local n; n="$(grep -E '^upd' "$lf" 2>/dev/null | tail -1 | awk '{print $2}')"
  [[ -z "$n" ]] && n=0
  echo "$n"
}
csv_rows(){ cat ckpt_demo/eval_vs_rule.csv ckpt_demo/eval_vs_pimc.csv 2>/dev/null | wc -l | tr -d ' '; }

render(){
  if python3 tools/plot_eval.py --csv ckpt_demo/eval_vs_rule.csv ckpt_demo/eval_vs_pimc.csv \
       --labels 'vs PlanAgent' 'vs PIMC(8x100)' --out ckpt_demo/eval_curves.png >> "$LOG" 2>&1; then
    log "已渲染 eval_curves.png (upd=$CUR, csv_rows=$ROWS)"
  else
    log "plot_eval 失败 (upd=$CUR)"
  fi
}

CUR=0; ROWS=0
LAST_PLOTTED=0; LAST_ROWS=-1
log "auto_plot 启动 (按迭代: 每 >=${PLOT_EVERY} update 或评测数据变化即重画, 轮询 ${POLL}s)"

# 启动即渲染一次基线
CUR="$(cur_update)"; ROWS="$(csv_rows)"
render; LAST_PLOTTED="$CUR"; LAST_ROWS="$ROWS"

while sleep "$POLL"; do
  # 训练是否还活着
  TRAIN_ALIVE=1
  if [[ -f "$TRAIN_PIDFILE" ]]; then
    TPID="$(cat "$TRAIN_PIDFILE" 2>/dev/null)"
    if [[ -z "$TPID" ]] || ! kill -0 "$TPID" 2>/dev/null; then TRAIN_ALIVE=0; fi
  fi

  CUR="$(cur_update)"; ROWS="$(csv_rows)"
  NEED=0
  [[ "$ROWS" != "$LAST_ROWS" ]] && NEED=1                                   # 新评测点
  [[ $((CUR - LAST_PLOTTED)) -ge $PLOT_EVERY ]] && NEED=1                   # update 前进够多
  if [[ "$NEED" == 1 ]]; then
    render; LAST_PLOTTED="$CUR"; LAST_ROWS="$ROWS"
  fi

  if [[ "$TRAIN_ALIVE" == 0 ]]; then
    # 收尾：再渲染一次保证最新
    CUR="$(cur_update)"; ROWS="$(csv_rows)"; render
    log "训练已停止 (upd=$CUR)，auto_plot 退出。"
    break
  fi
done
