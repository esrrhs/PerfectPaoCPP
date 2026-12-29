#!/usr/bin/env python3
"""Plot evaluation curves (WP / ADP) from the CSV appended by perfectpao_train.

Raw eval points stay visible; a bias-corrected EMA trend and a ±1σ band are
drawn the same way as PerfectDouCPP tools/plot_eval.py, so the curve is
readable when the per-eval decks change.

Usage:
  python tools/plot_eval.py --csv ckpt/eval_vs_rule.csv --out ckpt/eval_curve.png
  python tools/plot_eval.py --csv a/eval_vs_rule.csv b/eval_vs_rule.csv \
      --labels "run A" "run B" --out ab.png
  python tools/plot_eval.py --csv ckpt/eval_vs_rule.csv --out c.png --watch 30
"""
import argparse
import os
import sys
import time

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
except ImportError:
    print("matplotlib and numpy are required: pip install matplotlib numpy", file=sys.stderr)
    sys.exit(1)


def load_csv(path):
    rows = []
    if not os.path.isfile(path):
        return rows
    with open(path, "r", encoding="utf-8") as f:
        header = f.readline().strip().split(",")
        idx = {name: i for i, name in enumerate(header)}
        for line in f:
            parts = line.strip().split(",")
            if len(parts) != len(header):
                continue
            try:
                rows.append((int(parts[idx["update"]]),
                             float(parts[idx["wp"]]),
                             float(parts[idx["adp"]])))
            except (KeyError, ValueError):
                continue
    rows.sort(key=lambda r: r[0])
    return rows


def compute_smooth(y, base_alpha=0.3):
    """Bias-corrected EMA and rolling std, same scheme as PerfectDouCPP."""
    n = len(y)
    if n == 0:
        return y.copy(), np.zeros_like(y)
    if n < 3:
        return y.copy(), np.zeros_like(y)

    beta = min(0.75, max(0.4, 1.0 - (2.0 / (n + 1))))
    v = 0.0
    smoothed = np.empty(n, dtype=float)
    for i in range(n):
        v = beta * v + (1.0 - beta) * y[i]
        correction = 1.0 - (beta ** (i + 1))
        smoothed[i] = v / max(correction, 1e-6)

    win = max(2, min(8, n // 2))
    stds = np.empty(n, dtype=float)
    for i in range(n):
        i_start = max(0, i - win + 1)
        sub = y[i_start:i + 1]
        stds[i] = np.std(sub) if len(sub) > 1 else 0.0
    return smoothed, stds


def save_figure(fig, out):
    out_dir = os.path.dirname(out)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    tmp = out + ".tmp.png"
    for attempt in range(4):
        try:
            fig.savefig(tmp, dpi=140)
            os.replace(tmp, out)
            return True
        except OSError:
            if attempt == 3:
                print(f"warning: could not write {out}", file=sys.stderr)
                return False
            time.sleep(0.5)
        finally:
            if os.path.isfile(tmp):
                try:
                    os.remove(tmp)
                except OSError:
                    pass
    return False


def render(paths, labels, out):
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 8), sharex=True)
    drew = False
    for i, (path, label) in enumerate(zip(paths, labels)):
        rows = load_csv(path)
        if not rows:
            print(f"warning: no data rows in {path}", file=sys.stderr)
            continue
        drew = True
        color = colors[i % len(colors)]
        x = np.array([r[0] for r in rows], dtype=float)
        wp = np.array([r[1] for r in rows], dtype=float)
        adp = np.array([r[2] for r in rows], dtype=float)
        ax1.plot(x, wp, "o-", color=color, linewidth=1.0, markersize=3.0, alpha=0.35,
                 label=f"{label} (raw)")
        ax2.plot(x, adp, "o-", color=color, linewidth=1.0, markersize=3.0, alpha=0.35,
                 label=f"{label} (raw)")
        if len(x) >= 3:
            smooth_wp, std_wp = compute_smooth(wp)
            smooth_adp, std_adp = compute_smooth(adp)
            ax1.plot(x, smooth_wp, "-", color=color, linewidth=2.4, label=f"{label} (trend)")
            ax2.plot(x, smooth_adp, "-", color=color, linewidth=2.4, label=f"{label} (trend)")
            ax1.fill_between(x, smooth_wp - std_wp, smooth_wp + std_wp, color=color, alpha=0.12)
            ax2.fill_between(x, smooth_adp - std_adp, smooth_adp + std_adp, color=color, alpha=0.12)
    ax1.axhline(1.0 / 3.0, color="gray", linestyle="--", linewidth=1,
                label="random chance (1/3)")
    ax1.set_ylabel("win rate")
    ax1.set_ylim(0, 1)
    ax1.grid(alpha=0.3)
    ax1.legend(loc="best", framealpha=0.9, ncol=2)
    ax2.axhline(0.0, color="gray", linestyle=":", linewidth=1)
    ax2.set_ylabel("mean payoff (ADP)")
    ax2.set_xlabel("update")
    ax2.grid(alpha=0.3)
    ax2.legend(loc="best", framealpha=0.9, ncol=2)
    fig.tight_layout()
    try:
        if drew:
            save_figure(fig, out)
            print(f"wrote {out}")
    finally:
        plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", nargs="+", required=True)
    ap.add_argument("--labels", nargs="+", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--watch", type=int, default=0,
                    help="re-render every N seconds until interrupted")
    args = ap.parse_args()

    labels = args.labels if args.labels else [os.path.basename(p) for p in args.csv]
    if len(labels) != len(args.csv):
        ap.error("--labels count must match --csv count")

    while True:
        render(args.csv, labels, args.out)
        if args.watch <= 0:
            break
        try:
            time.sleep(args.watch)
        except KeyboardInterrupt:
            break


if __name__ == "__main__":
    main()
