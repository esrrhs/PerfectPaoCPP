# PerfectPaoCPP

[![CI](https://github.com/esrrhs/-PerfectPaoCPP/actions/workflows/ci.yml/badge.svg)](https://github.com/esrrhs/-PerfectPaoCPP/actions/workflows/ci.yml)
[![Language](https://img.shields.io/badge/language-C%2B%2B20-blue.svg)](https://en.wikipedia.org/wiki/C%2B%2B20)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Platform](https://img.shields.io/badge/platform-Linux%20%7C%20macOS%20%7C%20Windows-lightgrey.svg)](https://github.com/esrrhs/-PerfectPaoCPP)

[**English**](#perfectpaocpp) | [**中文说明**](#perfectpaocpp-中文版)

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

The headline run: 6000 PPO updates (~3M games, ~2.5 h on an 8-core laptop)
with the rule-agent league and the late-stage curriculum (oracle 0.2 → 0.05).
Trained weights are training artifacts and are intentionally NOT committed —
they live in the `--out` directory (`actor.pt` / `critic.pt`, resumable with
`--resume`). The table also lists the mid-run numbers at update 2000:

| Opponent (policy seat vs two opponents) | @2000 (v2 run) | @6000 (trained_v3) | games (v3) | chance |
| :--- | :--- | :--- | :--- | :--- |
| PlanAgent (Oracle-planning rules) | 0.427 ±0.016 | **0.468** ±0.016 | 900 | 0.333 |
| PIMC light (8 worlds × 100 iters) | 0.363 ±0.028 | **0.383** ±0.028 | 300 | 0.333 |
| PIMC standard (16 × 400) | 0.310 ±0.027 | **0.345** ±0.019 | 600 | 0.333 |
| PIMC heavy (48 × 800) | 0.328 ±0.035 | **0.340** ±0.027 | 300 | 0.333 |

The policy clearly beats the light search tier, edges past the standard/heavy
tiers (training-time evals averaged ≈0.35 in the second half of the run), and
dominates the planning rule agent. (v1, a pure self-play league, scored 0.561
vs the cheap greedy RuleAgent and 0.320 vs PIMC light.) Hardware notes: on Apple Silicon the
MPS backend works but gives no speedup at this model scale — CPU is
recommended.

```
$ ./build/perfectpao_eval --ckpt ckpt --decks 200 --opponent pimc --worlds 16 --iters 400 --threads 8
vs PIMC(16x400) | decks 200 games 600 | WP 0.3450 ADP +0.0731 (random-chance WP = 0.333)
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

```bash
# v4 generation: pass-inference features + cosine lr decay + in-run oracle
# curriculum + wider net (current headline run; ~4.3 s/update on 10 cores)
./build/perfectpao_train --updates 12000 --games 512 --threads 9 \
    --hidden 512 --lstm-hidden 256 --out ckpt_v4 --seed 4 \
    --lr 3e-4 --lr-final 3e-5 \
    --oracle-coef 0.2 --oracle-switch 2000 --oracle-final 0.05 \
    --eval-every 250 --eval-decks 150 \
    --pimc-every 500 --pimc-decks 50 --pimc-threads 4 \
    --snapshot-every 250 --eval-max-snapshots 20 --pimc-max-snapshots 20
# Resume: same command + --resume (schedules are deterministic in the update index)
./build/perfectpao_train ... --resume ckpt_v4

# v3-era baseline command
./build/perfectpao_train --updates 6000 --games 512 --threads 8 --out ckpt \
    --eval-every 200 --eval-decks 150 \
    --pimc-every 250 --pimc-decks 50 --pimc-worlds 16 --pimc-iters 400

# GPU backends where available (MPS gives no speedup at this model scale)
./build/perfectpao_train --backend cuda --updates 50000 --games 768 --threads 16 --out ckpt
./build/perfectpao_train --backend mps  --updates 50000 --games 512 --threads 8  --out ckpt

# Quick sanity run
./build/perfectpao_train --updates 300 --games 128 --threads 8 --out ckpt_debug

# Evaluate a checkpoint against the PIMC AI (DouZero-style anchor)
./build/perfectpao_eval --ckpt ckpt --decks 100 --opponent pimc --worlds 16 --iters 400 --threads 8
# ...or against the planning rule agent
./build/perfectpao_eval --ckpt ckpt --decks 300 --opponent rule
# Learning-guided search: policy seat = PIMC(light) with the actor as root prior,
# vs two PIMC(standard) seats; --policy-pimc drops the prior (equal-budget control)
./build/perfectpao_eval --ckpt ckpt_v4 --decks 40 --hidden 512 --lstm-hidden 256 \
    --worlds 16 --iters 400 --guidance 1.0 --policy-worlds 8 --policy-iters 100
# Recalibrate the internal anchor after any search change
./build/perfectpao_ladder --worlds 16 --iters 400 --decks 100 --threads 6

# Render win-rate curves / A-B comparison
python tools/plot_eval.py --csv ckpt/eval_vs_rule.csv ckpt/eval_vs_pimc.csv \
    --labels "vs PlanAgent" "vs PIMC" --out ckpt/eval_curves.png
```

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

1. **Oracle reward curriculum**: `--oracle-coef 0.2` early for fast card-sense learning; lower to `0.05` (or `--no-oracle-reward`) late so the terminal zero-sum score dominates — this is exactly the v2→v3 jump (PIMC standard 0.310 → 0.345).
2. **The PIMC anchor is expensive**: keep `--pimc-every` sparse (250+) and use PlanAgent evals for dense tracking.
3. **Resume golden rule**: rerun the original command with `--resume <DIR>` appended; deck streams stay deterministic (`seed + update × 7919`), and mid-run curriculum changes (`--oracle-coef`) are allowed.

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
| `--lr N` | 3e-4 | Adam learning rate |
| `--lr-final N` | lr×0.1 | Cosine-decay lr floor (lr anneals `--lr` → `--lr-final` over the run) |
| `--ent N` | 0.03 | Policy entropy coefficient |
| `--clip N` | 0.2 | PPO ratio clip ε |
| `--target-kl N` | 0.03 | KL early-stop threshold |
| `--gamma / --lambda` | 1.0 / 0.95 | GAE parameters |
| `--oracle-reward` / `--oracle-coef` | 1 / 0.2 | Per-seat Oracle difference reward |
| `--oracle-final N` / `--oracle-switch K` | off | Coef steps to N after update K (in-run curriculum) |
| `--pool-size N` | 16 | League rolling pool size |
| `--archive-size N` | 16 | League geometric archive size |
| `--pool-every K` | 20 | League snapshot cadence |
| `--historical-prob` | 0.2 | Probability a game faces a snapshot |
| `--rule-opponent-prob` | 0.15 | Probability a game faces a PlanAgent seat |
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

---

# PerfectPaoCPP 中文版

**PerfectPaoCPP** 是一套高性能、工业级的纯 C++20 + LibTorch **跑得快**（湖南三人 16 张玩法）端到端自对弈强化学习训练与评测系统。

### 渊源

框架改编自斗地主项目 **[PerfectDouCPP](https://github.com/esrrhs/PerfectDouCPP)**，其方法论来自 **[DouZero](https://github.com/kwai/DouZero)**（ICML 2021，腾讯规则引擎与张量表示）与 **[PerfectDou](https://github.com/Vincent-Guan/PerfectDou)**（NeurIPS 2022，完美信息蒸馏：全知 Critic 指导不完全信息 Actor、Oracle 差分密集奖励）。由于市面上没有跑得快版的公开 DouZero 权重，本项目内置了一个 **C++ 版 PIMC + Max^N MCTS 搜索 AI**（思路同 [paodekuai_ai](https://github.com/esrrhs/paodekuai_ai)，在本引擎上重新实现），在评测闭环中扮演 DouZero 的角色。

## 玩法（详见 docs/RULES.md）

- 无花色 48 张牌：去掉大小王、3 张 2、1 张 A；3~K 各四张、**A 仅三张、2 仅一张**（最大单张）。
- **三人对称、各自为战**，每人 16 张，先出完者胜；无叫牌、无底牌。
- 首出：随机指定场上 4 张 3 中的一张，持有者先出，首手必须含 3。
- **有牌必管**：跟牌时只有确实无牌可压才能过牌（**炸弹也算必须压的牌**）。
- 牌型：单张、对子、三张、三带二（两张散牌即可）、顺子（≥5）、连对（≥2）、三顺（≥2）、飞机带翅膀、炸弹。
- **报单**：下一家剩 1 张时，领出单张必须顶手中最大单张。
- 零和计分：赢家收两家剩余张数（16 张全关翻倍），除以 16 归一。

## 相对斗地主框架的关键改动

1. **对称单模型**：三个座位完全对称，一套 Actor/Critic + 相对座位特征通吃三席；rollout 时所有等待决策的牌局**不分座位合并成一个大 batch** 前向，每局三份在轨样本，同机实测比斗地主流水线快 2~4 倍。
2. **有牌必管约束**：合法动作由引擎强制生成——能压必压（含炸弹），pass 只在无牌可压时出现；首出含 3、报单顶最大单也是引擎约束，RL 策略与所有内置对手共用同一套精确规则。
3. **过牌公共推理特征**：必管规则下 pass 是被迫的、公开的——在 (牌型, 长度, 次序 r) 桌面上过牌，等于当众承认"该型该长压不起 r 以上 + 无炸弹（桌面非炸弹时）"。引擎按 29 个（牌型×长度）推理桶为每个座位增量维护阈值与无炸标记，特征层把两家对手的 60 维推理标量喂给网络——主流牌类 AI 的关键信息增量（v4 起，特征维度 1188 → 1248）。
4. **推理约束过滤定牌**：同一套推理也注入 PIMC——与过牌暴露约束矛盾的定牌世界（给对手发他声明过没有的牌）被拒绝采样（注意语义精度：三带二过牌不排除裸三条、飞机过牌还需够牌腿，检查严格镜像 `beats()` 的可压集合）。PIMC 标准档对 PlanAgent 由此从 0.42 升至 0.55，是搜索 AI 自身的显著增强。
5. **联赛混入规则对手**：65% 纯自对弈 + 20% 历史快照（滚动池+几何归档）+ 15% PlanAgent 席位，每个更新都有固定的非漂移锚点对手。
6. **按座位 Oracle 奖励**：adv(s) = n(s) − min(n(其他两家))，出牌者获得 (lastAdv − curAdv)×coef；支持 `--oracle-switch/--oracle-final` 训练中途降系数（0.2 → 0.05 纯胜负导向课程）。
7. **零和终局结算**：/16 归一的收分制替代 ADP 炸弹翻倍。
8. **双重评测闭环（对齐 DouZero 流程）**：训练中周期性深拷贝模型，每副牌轮换三席、贪心 argmax、并行对弈 PIMC（`eval_vs_pimc.csv`，算力分档）与 PlanAgent（`eval_vs_rule.csv`），滚动快照 + 自动淘汰，`tools/plot_eval.py` 出曲线。
9. **学习引导搜索**：训练好的策略网络可作为 PIMC 根节点先验（PUCT + 按先验序展开，`perfectpao_eval --guidance W`），在低搜索预算下由网络决定"搜哪些着法"——学习与搜索的主流组合，搜索内部其余节点保持纯 UCB1。

## 训练结果

主力训练为 6000 轮（约 300 万局，8 核约 2.5 小时）；**训练权重属训练产物，
不入库**，都在各自 `--out` 目录（`actor.pt`/`critic.pt`，可 `--resume` 续训）。
下表同时给出第 2000 轮的中间成绩（机会水位 0.333）：

| 对手（模型 1 席 vs 2 个对手） | @2000 | @6000 |
| :--- | :--- | :--- |
| PlanAgent 规划规则 Agent | 0.427 | **0.468**（900 局） |
| PIMC light 8×100 | 0.363 | **0.383** |
| PIMC standard 16×400 | 0.310 | **0.345**（600 局） |
| PIMC heavy 48×800 | 0.328 | **0.340** |

v1（纯自对弈联赛）对贪心 Agent 3000 局 0.561。内置 AI 天梯（当前构建）：PIMC 标准档胜 PlanAgent 0.55——定牌加了过牌约束过滤后从 0.42 提升（换搜索实现后用 `perfectpao_ladder` 重校准）；PlanAgent 胜双贪心 0.49，贪心胜随机 0.68。Apple Silicon 上 MPS 后端可用但该模型规模下无加速，建议 CPU。

## 快速开始

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure        # 40 项单测全绿

# v4 主力训练（过牌推理特征 + lr 余弦退火 + oracle 课程 + 512 宽网络）
./build/perfectpao_train --updates 12000 --games 512 --threads 9 \
    --hidden 512 --lstm-hidden 256 --out ckpt_v4 --seed 4 \
    --lr 3e-4 --lr-final 3e-5 \
    --oracle-coef 0.2 --oracle-switch 2000 --oracle-final 0.05 \
    --eval-every 250 --eval-decks 150 \
    --pimc-every 500 --pimc-decks 50 --pimc-threads 4 \
    --snapshot-every 250 --eval-max-snapshots 20 --pimc-max-snapshots 20
./build/perfectpao_eval --ckpt ckpt_v4 --decks 200 --opponent pimc \
    --worlds 16 --iters 400 --threads 8 --hidden 512 --lstm-hidden 256
./build/perfectpao_ladder --worlds 16 --iters 400 --decks 100 --threads 6
python tools/plot_eval.py --csv ckpt_v4/eval_vs_rule.csv ckpt_v4/eval_vs_pimc.csv \
    --labels "vs PlanAgent" "vs PIMC" --out ckpt_v4/eval_curves.png
```

训练日志与全部命令行参数见英文版；断点续训保持原参数追加 `--resume <DIR>` 即可（发牌序列按 `seed + update × 7919` 确定性延续，`--oracle-coef` 等课程参数允许中途调整——v3 即由 v2 续训 4000 轮而来）。

## 参考文献

1. **DouZero**: Daochen Zha, et al. *Mastering DouDizhu with Self-Play Deep Reinforcement Learning*, ICML 2021.
2. **PerfectDou**: Yang Guan, et al. *PerfectDou: Dominating DouDizhu with Perfect Information Distillation*, NeurIPS 2022.
3. **PerfectDouCPP**: 完美信息蒸馏斗地主训练系统的 C++ 工程实现（本项目框架来源）。
