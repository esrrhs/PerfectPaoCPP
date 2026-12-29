# PerfectPaoCPP

[![CI](https://github.com/esrrhs/-PerfectPaoCPP/actions/workflows/ci.yml/badge.svg)](https://github.com/esrrhs/-PerfectPaoCPP/actions/workflows/ci.yml)
[![Language](https://img.shields.io/badge/language-C%2B%2B20-blue.svg)](https://en.wikipedia.org/wiki/C%2B%2B20)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Platform](https://img.shields.io/badge/platform-Linux%20%7C%20macOS%20%7C%20Windows-lightgrey.svg)](https://github.com/esrrhs/-PerfectPaoCPP)

[**English**](README.md) | [**中文说明**](README_zh.md)

**PerfectPaoCPP** is a high-performance, end-to-end self-play reinforcement learning and evaluation system for **Paodekuai (跑得快, Run Fast)** — the Hunan 3-player 16-card shedding card game — written natively in **pure C++20** and powered by **LibTorch**.

---

### Lineage & Heritage

The framework is adapted from **[PerfectDouCPP](https://github.com/esrrhs/PerfectDouCPP)** (DouDizhu), which builds on two milestone works in DouDizhu reinforcement learning:

- **[DouZero](https://github.com/kwai/DouZero)** (*ICML 2021*) — the foundation of modern DouDizhu AI. Its Tencent rule engine / tensor representation ideas carry over to our card engine.
- **[PerfectDou](https://github.com/Vincent-Guan/PerfectDou)** (*NeurIPS 2022*) — the **Perfect Information Distillation** paradigm: an omniscient Critic (seeing all hands) guides imperfect-information Actors via advantage estimation, plus abstract action spaces and dense Oracle difference rewards. Our training core preserves this methodology.

Since no public Paodekuai AI exists (the way DouZero does for DouDizhu), PerfectPaoCPP ships its own strong anchor: a **C++ PIMC + Max^N MCTS AI** ([paodekuai_ai](https://github.com/esrrhs/paodekuai_ai)-style, re-implemented on this engine) that plays the DouZero role in the evaluation loop.

---

## The Game (docs/RULES.md)

Hunan Paodekuai, 3-player 16-card variant (the rules behind Tencent's 欢乐跑得快):

- **Suit-less 48-card deck**: one deck minus the jokers, three 2s and one A → 3..K four copies each, **A only three, 2 only one** (the largest solo).
- **3 symmetric players, 16 cards each, everyone for themselves**; first to shed all cards wins. No bidding, no kitty.
- **First lead**: one of the four 3s is designated at random; its holder leads and the first hand must contain a 3.
- **Must-beat (有牌必管)**: when following, pass is legal **only if nothing beats the table — bombs included** in the mandatory-beat set.
- **Patterns**: solo, pair, bare triple, triple+two loose kickers, straight (≥5), pair chain (≥2), triple chain (≥2), plane (triple chain + one solo/pair wing per trio), bomb.
- **Report-single (报单)**: a player holding one card is reported; leading a solo into a reported next player must top with the largest solo.
- **Zero-sum scoring**: the winner collects each loser's remaining-card count (doubled for a 16-card shutdown), normalized by 16.

## What changed vs the DouDizhu framework

| | PerfectDouCPP (DouDizhu) | PerfectPaoCPP (Paodekuai) |
| :--- | :--- | :--- |
| Seats | landlord / down / up (asymmetric teams) | 3 fully symmetric seats |
| Policy models | one Actor+Critic per seat (**3 models**) | **one shared model** with relative-seat features |
| Pass | always a legal action | **illegal when a beat exists** (must-beat) |
| Deck | 54 cards with jokers, 15 ranks | 48 suit-less cards, 13 ranks, A×3 / 2×1 |
| Move types | 15 (rocket, four+two, ...) | 11 (no jokers/rocket/four-with-two; pair chains ≥2, bare triples) |
| Terminal reward | ADP ±2·2^bombs camp scores | zero-sum winner-collects, /16 normalized |
| Oracle shaping | landlord vs peasants min-step diff | **per-seat** n(s) − min(n(others)) step diff |
| League | peasant team binds one snapshot | **one random seat** plays a snapshot **or the rule agent** |
| Baseline eval | external DouZero TCP server | **built-in PIMC + Max^N MCTS AI** (DouZero-style anchor) + PlanAgent |
| Throughput (same 8-core M1 Pro) | ~8.8 s / 512-game update | **~1.9-3.9 s / 512-game update** |

## Architecture & Training Pipeline

```
┌────────────────────────────────────────────────────────────────────────┐
│                   1. Card Engine & Feature Engineering                 │
│  48-card suit-less engine: 11 patterns, must-beat generator,           │
│  first-move-3 / report-single constraints, zero-sum settlement         │
│  11x13 card matrices + relative-seat node features (1188-d)            │
│  5-step x 3-move LSTM history (429-d) · per-seat Oracle min-steps      │
└───────────────────────────────────┬────────────────────────────────────┘
                                    ▼
┌────────────────────────────────────────────────────────────────────────┐
│              2. Multi-threaded Self-Play Rollout (CPU)                 │
│  ONE shared policy for all seats → all waiting games batched           │
│  together in a single forward pass regardless of seat                  │
│  League: pure self-play + historical snapshots + PlanAgent seats       │
│  Per-seat Oracle difference dense rewards                              │
└───────────────────────────────────┬────────────────────────────────────┘
                                    ▼
┌────────────────────────────────────────────────────────────────────────┐
│          3. Terminal Settlement & Advantage Estimation (GAE)           │
│  Zero-sum winner-collects payoffs (/16, shutdown doubled)              │
│  GAE (γ=1.0, λ=0.95) · batch advantage normalization                   │
└───────────────────────────────────┬────────────────────────────────────┘
                                    ▼
┌────────────────────────────────────────────────────────────────────────┐
│         4. Perfect Information Distillation + PPO (GPU/MPS/CPU)        │
│  Omniscient critic (both opponents' hands + min-steps) → GAE           │
│  Clipped L_CLIP · decoupled Adam · masked softmax · KL early stop      │
└───────────────────────────────────┬────────────────────────────────────┘
                                    ▼
┌────────────────────────────────────────────────────────────────────────┐
│           5. Weight Sync · Full Checkpointing · Resume                 │
└───────────────────────────────────┬────────────────────────────────────┘
                                    ▼
┌────────────────────────────────────────────────────────────────────────┐
│        6. Dual Evaluation Loops (DouZero-style, async, CSV)            │
│  vs PIMC + Max^N MCTS (parallel, tiered strength) · vs PlanAgent       │
│  3 seat-rotated games per deck · greedy argmax · snapshots + pruning   │
│  tools/plot_eval.py curve rendering                                    │
└────────────────────────────────────────────────────────────────────────┘
```

### 1. Card Engine & Feature Engineering
- **Rules and valid actions**: suit-less count-vector cards; 11 pattern types with generation/detection/beating; the must-beat rule is enforced by the move generator itself (pass only when nothing beats, bombs included); first-hand-contains-3 and report-single topping are engine constraints, so both the RL policy and every built-in opponent share one exact ruleset.
- **Oracle Min-Steps Solver**: count-based DP over group multiplicities combined with a memoized DFS over chains/planes; thread-local direct-mapped cache, sub-millisecond on 16-card hands.
- **Dual observation representations**:
  - **Imperfect (Actor)**: 8 static 11×13 matrices (own hand, opponents combined, played cards per seat, last move per seat) + last 15 moves (5 LSTM steps × 3 moves) + hand-count/bomb-count one-hots and control / reported flags (1188-d).
  - **Perfect (Critic)**: both opponents' hand matrices + their min-steps (288-d) — the omniscient "perfect information distillation" input.

### 2. Multi-threaded Self-Play Rollout
- **Symmetric single policy**: all three seats share one Actor/Critic with relative-seat features; every waiting game is batched into a single forward pass regardless of seat — three on-policy samples per game, ~2-4x faster than the per-seat-model DouDizhu pipeline at equal games/update.
- **League training**: 65% pure self-play + 20% historical snapshots (rolling pool + geometric archive) + 15% **PlanAgent seats** (`--rule-opponent-prob`), anchoring the policy against a fixed non-drifting opponent every update.
- **Oracle dense rewards**: per-seat advantage `n(s) − min(n(others))` over real hands; the acting seat earns `(lastAdv − curAdv) × --oracle-coef` (0.2 early, 0.05 late-stage curriculum).

### 3. Credit Assignment & GAE
- **Zero-sum terminal settlement**: winner collects each loser's remaining cards (shutdown doubled), /16 normalized; exact zero-sum across the three seats.
- **GAE** γ=1.0, λ=0.95 with batch advantage normalization.

### 4. Perfect Information Distillation & Synchronous PPO
- Omniscient Critic → GAE advantages for the imperfect-information Actor (training-only "x-ray"; the learned policy plays purely from its own view).
- Clipped surrogate loss, decoupled Adam (actor/critic), masked-softmax anti-NaN fallback, adaptive KL early stopping, decoupled gradient clipping.

### 5. Checkpointing & Resumption
- Full bundles (`actor.pt`, `critic.pt`, Adam moments, league pool, `meta.txt`); `--resume <DIR>` continues with deterministic deck streams (`seed + update × 7919`); mid-run hyperparameters such as `--oracle-coef` may be adjusted on resume (that is how trained_v3 was produced).

### 6. Dual Evaluation Loops (DouZero-style)
Two asynchronous evaluation loops mirror the PerfectDouCPP↔DouZero flow:
- **vs PIMC** (`eval_vs_pimc.csv`): every N updates the current policy is deep-copied and plays 3 seat-rotated games per deck against two PIMC AIs at a configurable strength tier; parallel games, greedy argmax policy, rolling snapshots with pruning.
- **vs PlanAgent** (`eval_vs_rule.csv`): the same protocol against the planning rule agent for a fast secondary metric.
- `tools/plot_eval.py` renders both curves (A/B comparison supported).

## Opponents & Evaluation Ladder

| Opponent | Algorithm | Cost/decision | Role |
| :--- | :--- | :--- | :--- |
| `RuleAgent` | cheap greedy heuristics | ~µs | PIMC fallback, sanity anchor |
| `PlanAgent` | Oracle min-steps planning with tactical guards (finish-now, bomb preservation, low-rank beats, holding the lone 2) | ~µs | league opponent + fast eval anchor |
| `PimcAi` | **PIMC + Max^N UCB MCTS**: determinize the two hidden hands from the unseen pool, search each world with planning rollouts, aggregate root win-rates | ~7 ms (8x100) / ~50 ms (16x400) / ~180 ms (48x800) | main evaluation anchor |

Internal ladder (one seat vs two of the other, current build): PIMC standard beats PlanAgent **0.55**, PlanAgent beats two greedy agents **0.49**, greedy beats random **0.68**, PlanAgent beats random **0.76**. The PIMC number moved from 0.42 to 0.55 when determinization became shown-out-constraint filtered — recalibrate with `perfectpao_ladder` after any search change, and treat ladder numbers as build-specific.

## Results

The published checkpoint is **400,000** updates (`checkpoints/u400000`, lr 3e-4,
entropy coef 0.03, oracle coef 0.2, seed 1), trained from scratch on an
i7-13700H with an RTX 2000 Ada. Every 200 updates the policy played PlanAgent
on 200 decks (600 games, three seats rotated). Every 500 updates it played
PIMC 16×400 on 60 decks (180 games). Each eval re-deals the decks, so one
point swings; the curve keeps the raw points and draws a smoothed trend.

The final eval at update 400,000 is **WP 0.525 / ADP +0.384** vs PlanAgent and
**WP 0.367 / ADP +0.129** vs PIMC 16×400. Three-player chance is 0.333.

![Paodekuai evaluation curve](checkpoints/u400000/eval_curves.png)

| Segment | vs PlanAgent WP / ADP | vs PIMC(16x400) WP / ADP |
| :--- | :--- | :--- |
| u160000–229000 | 0.503 / +0.338 | 0.360 / +0.139 |
| u229000–377000 | 0.508 / +0.347 | 0.366 / +0.146 |
| u377000–400000 | 0.511 / +0.350 | 0.366 / +0.155 |
| u400000 (final point) | 0.525 / +0.384 | 0.367 / +0.129 |

`checkpoints/u400000/` contains `actor.pt`, `critic.pt`, Adam moments `opt.pt`,
the league pool `hist_pool/`, both eval CSVs, `eval_curves.png`, and `meta.txt`.
Resuming reads update 400000 and continues at **400001**. `--updates` must be
greater than 400000, or the process exits immediately. Write to a new directory
so `checkpoints/u400000` stays unchanged.

```bash
./build/perfectpao_train --backend cuda --updates 500000 \
    --threads 14 --games 1024 --mb 4096 \
    --resume checkpoints/u400000 --out ckpt_resume
```

The earlier Mac run remains at [`checkpoints/u24000/`](checkpoints/u24000/).

```
$ ./build/perfectpao_eval --ckpt checkpoints/u400000 --decks 200 --opponent pimc --worlds 16 --iters 400 --threads 8
vs PIMC(16x400) | decks 200 games 600 | WP ... ADP ... (random-chance WP = 0.333)
```

## Build & Test

Built with standard CMake (C++20) and LibTorch. Works out-of-the-box on Linux, macOS and Windows.

### Prerequisites
- C++20 compiler (`g++ >= 11`, `clang >= 13`, or MSVC 2022)
- CMake >= 3.16
- [LibTorch](https://pytorch.org/get-started/locally/) — a CPU `pip install torch` works: point `CMAKE_PREFIX_PATH` at `torch.utils.cmake_prefix_path`
- Python 3.8+ (only for `tools/plot_eval.py`)

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j

# Run the Google Test suite (40 tests)
ctest --test-dir build --output-on-failure
```

The suite covers pattern detection (including sub-chain plane edge cases), the
must-beat generator, first-move-3 / report-single constraints, zero-sum
payoffs, the Oracle solver against hand-checked values, feature/action
encodings, GAE/PPO numerics, NaN fallbacks, checkpoint serialization, rollout
with oracle rewards and rule opponents, PIMC legality/determinism/strength,
and both end-to-end evaluation harnesses with snapshot pruning.

## Training Guide

lr / entropy / oracle coef are **fixed constants** (defaults 3e-4 / 0.03 / 0.2,
same as PerfectDouCPP); the PPO learner's KL early stopping (1.5× `--target-kl`)
is the only step-size governor. The old `--lr-final`, `--oracle-final` and
`--oracle-switch` flags no longer exist.

```bash
# Local CPU recipe (half-resource Mac budget; see scripts/run_cpu_mac.sh)
./build/perfectpao_train --updates 24000 --games 256 --threads 2 --epochs 1 \
    --lr 1.1e-4 --out ckpt_demo --resume ckpt_demo \
    --pimc-opp-prob 0.35 --pimc-opp-worlds 4 --pimc-opp-iters 60 \
    --eval-every 50 --eval-decks 100 \
    --pimc-every 250 --pimc-decks 30 --pimc-threads 1 --snapshot-every 100
# League seats: --historical-prob (snapshots), --rule-opponent-prob (PlanAgent),
# --pimc-opp-prob/--pimc-opp-worlds/--pimc-opp-iters (PIMC search opponent).
# Resume: same command + --resume (deck sequence is deterministic in the update index)

# Quick sanity run
./build/perfectpao_train --updates 300 --games 128 --threads 8 --out ckpt_debug

# Evaluate a checkpoint against the PIMC AI (DouZero-style anchor)
./build/perfectpao_eval --ckpt checkpoints/u400000 --decks 100 --opponent pimc --worlds 16 --iters 400 --threads 8
# ...or against the planning rule agent
./build/perfectpao_eval --ckpt checkpoints/u400000 --decks 300 --opponent rule
# Learning-guided search: policy seat = PIMC(light) with the actor as root prior,
# vs two PIMC(standard) seats; --policy-pimc drops the prior (equal-budget control)
./build/perfectpao_eval --ckpt checkpoints/u400000 --decks 40 \
    --worlds 16 --iters 400 --guidance 1.0 --policy-worlds 8 --policy-iters 100
# Recalibrate the internal anchor after any search change
./build/perfectpao_ladder --worlds 16 --iters 400 --decks 100 --threads 6

# Render win-rate curves / A-B comparison
python tools/plot_eval.py --csv ckpt/eval_vs_rule.csv ckpt/eval_vs_pimc.csv \
    --labels "vs PlanAgent" "vs PIMC" --out ckpt/eval_curves.png
```

### Training on a GPU machine (recommended next step)

The CPU box saturates at ~24k updates; the sibling project's parity-plus vs
DouZero came from 400k–500k updates with GPU learning. The code is already
cross-platform (`--backend cuda`), so moving is a build + script change only:

1. Install a **CUDA LibTorch** (or `pip install torch` with CUDA) and point
   `CMAKE_PREFIX_PATH` at `torch.utils.cmake_prefix_path`; rebuild:
   `cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j`
2. Launch with the sibling-style scripts (plotter + training + auto-resume):
   - Windows: edit the three paths in `scripts/run_cuda.bat`, then run it
     (or `scripts/resume_cuda.bat` to continue `ckpt_long`)
   - Linux: `bash scripts/run_cuda_linux.sh` / `scripts/resume_cuda_linux.sh`
   - Stop: `scripts/stop_all.bat` / `scripts/stop_all_linux.sh`
3. Recipe in those scripts mirrors PerfectDouCPP's benchmarked bat:
   `--backend cuda --threads 16 --games 768 --mb 2048`, eval every 200 updates
   on 300 decks, PIMC eval every 500 on 30 decks, snapshot pruning enabled.
4. To start from the published weights instead of scratch:
   `--resume checkpoints/u400000` (architecture must match: hidden 256 / lstm 128).

| Script | Purpose |
| :--- | :--- |
| `scripts/run_cuda.bat` / `run_cuda_linux.sh` | GPU training + curve plotter |
| `scripts/resume_cuda.bat` / `resume_cuda_linux.sh` | same, with `--resume ckpt_long` |
| `scripts/run_cpu_mac.sh` | portable half-resource CPU run (nohup) |
| `scripts/stop_all.bat` / `stop_all_linux.sh` / `stop_mac.sh` | stop training + plotter |
| `train_daemon.sh` / `plot_daemon.sh` (repo root) | launchd-managed Mac daemons used by the headline run |

### Log metrics & interpretation

```
upd 2001 | wall 2.5s learn 1.77s games 512 mb 2048 ep 2/2 | wins 149/177/186 margin 0.885 (pure margin 0.882 [322 g]) bomb/g 0.18 moves/g 26.6 | lr 3.00e-04 ent 0.231 vL 0.21 kl 0.0025 cf 0.02 | train_n 11970
[eval u6000] vs RuleAgent games 450 | WP 0.493 ADP +0.292
[pimc u6000] 16x400 games 150 | WP 0.320 ADP +0.103
```

- **wins a/b/c**: first-out wins per seat — should stay symmetric (sanity check).
- **margin**: mean normalized winner payoff; watch the eval lines instead.
- **[eval uX]** / **[pimc uX]**: win rate vs PlanAgent / vs PIMC at the tier shown; chance = 0.333 for the symmetric three-player game.
- **ent / vL / kl / cf**: policy entropy, critic loss, approximate KL (drives early stop), PPO clip fraction.

### Practical training tips

1. **Fixed lr, KL-governed steps**: keep `--lr` constant (3e-4 default, 1.1e-4 for warm restarts) and let the 1.5×`--target-kl` early stop bound each update — annealing lr to ~0 freezes the policy (measured: KL ~1e-4, no eval movement).
2. **The PIMC anchor is expensive**: keep `--pimc-every` sparse (250+) and use PlanAgent evals for dense tracking; denoise with ≥90 PIMC games / ≥300 rule games per point.
3. **Resume golden rule**: rerun the original command with `--resume <DIR>` appended; deck streams stay deterministic (`seed + update × 7919`).

## Command Line Arguments Reference

| Parameter | Default | Description |
| :--- | :--- | :--- |
| `--backend <B>` | `cpu` | Hardware backend (`cuda` / `mps` / `cpu`) |
| `--out <DIR>` | `ckpt_long` | Output directory (weights, optimizer, logs) |
| `--updates N` | 100000 | Total PPO update steps |
| `--games N` | 768 | Games collected per update |
| `--threads N` | CPU cores | Concurrent self-play rollout threads |
| `--seed <S>` | 1 | Global PRNG seed |
| `--hidden H` | 256 | MLP hidden width |
| `--lstm-hidden H` | 128 | LSTM hidden size |
| `--epochs N` | 2 | PPO epochs per batch |
| `--mb N` | 2048 | PPO minibatch size |
| `--lr N` | 3e-4 | Adam learning rate (fixed; KL early stop governs step size) |
| `--ent N` | 0.03 | Policy entropy coefficient (fixed) |
| `--clip N` | 0.2 | PPO ratio clip ε |
| `--target-kl N` | 0.03 | KL early-stop threshold |
| `--gamma / --lambda` | 1.0 / 0.95 | GAE parameters |
| `--oracle-reward` / `--oracle-coef` | 1 / 0.2 | Per-seat Oracle difference reward (fixed coef) |
| `--pool-size N` | 16 | League rolling pool size |
| `--archive-size N` | 16 | League geometric archive size |
| `--pool-every K` | 20 | League snapshot cadence |
| `--historical-prob` | 0.2 | Probability a game faces a snapshot |
| `--rule-opponent-prob` | 0.15 | Probability a game faces a PlanAgent seat |
| `--pimc-opp-prob` | 0 | Probability a game faces a PIMC search seat |
| `--pimc-opp-worlds W / --pimc-opp-iters I` | 8 / 100 | Strength of the PIMC league seat |
| `--snapshot-every K` | 50 | Checkpoint cadence |
| `--resume DIR` | — | Resume from a checkpoint directory |
| `--eval-every N` | 200 | PlanAgent evaluation cadence (0 = off) |
| `--eval-decks D` | 200 | Decks per PlanAgent evaluation (×3 games) |
| `--eval-max-snapshots N` | 0 | Rolling snapshot limit (0 = unlimited) |
| `--pimc-every N` | 500 | PIMC evaluation cadence (0 = off) |
| `--pimc-decks D` | 60 | Decks per PIMC evaluation (×3 games) |
| `--pimc-worlds W / --pimc-iters I` | 16 / 400 | PIMC strength tier (8×100 light, 48×800 heavy) |
| `--pimc-threads T` | 4 | Parallel PIMC evaluation games |
| `--pimc-max-snapshots N` | 0 | Rolling PIMC snapshot limit |

`perfectpao_eval` shares `--ckpt/--decks/--seed/--hidden/--lstm-hidden` and adds
`--opponent pimc|rule`, `--worlds`, `--iters`, `--threads`. Pass `--guidance W`
(W > 0) to switch the policy seat from greedy argmax to a learning-guided PIMC
search (actor softmax as PUCT root prior, weight W) — the learning + search
combination. `--policy-pimc` plays a plain search instead (equal-budget
control), and `--policy-worlds/--policy-iters` give the policy seat its own
strength tier (e.g. guided light vs standard opponents).

`perfectpao_ladder --worlds W --iters I --decks D` recalibrates the internal
anchor (PIMC tier vs two PlanAgent seats, seat-rotated) after any search
change.

## Directory Structure

```
docs/RULES.md       Authoritative Paodekuai rule set this engine implements
src/pdk/            Suit-less engine, 11 move types, must-beat generator,
                    report-single / first-3 constraints, Oracle solver,
                    features (incl. pass-inference "shown out" scalars)
src/pdk/pimc_ai.*   PIMC + Max^N MCTS AI (shown-out-constraint-filtered
                    determinization, UCB tree, planning rollouts, cross-world
                    aggregation, optional policy-guided root prior)
src/pdk/rule_agent.h  Greedy RuleAgent + strengthened PlanAgent
src/torch_nn/       LibTorch Actor / Critic (shared policy), PPO learner, bridges,
                    actor-as-root-prior adapter
src/algo/           Batched single-policy rollout, GAE, dual evaluation harnesses
src/                Training entry train.cpp, standalone eval eval_main.cpp,
                    anchor calibration ladder_main.cpp
tools/              plot_eval.py
tests/              Google Test suite (40 tests)
```
