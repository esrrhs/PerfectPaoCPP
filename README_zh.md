# PerfectPaoCPP

[![CI](https://github.com/esrrhs/-PerfectPaoCPP/actions/workflows/ci.yml/badge.svg)](https://github.com/esrrhs/-PerfectPaoCPP/actions/workflows/ci.yml)
[![Language](https://img.shields.io/badge/language-C%2B%2B20-blue.svg)](https://en.wikipedia.org/wiki/C%2B%2B20)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Platform](https://img.shields.io/badge/platform-Linux%20%7C%20macOS%20%7C%20Windows-lightgrey.svg)](https://github.com/esrrhs/-PerfectPaoCPP)

[**English**](README.md) | [**中文说明**](README_zh.md)

**PerfectPaoCPP** 是一套高性能、工业级的纯 C++20 + LibTorch **跑得快**（湖南三人 16 张玩法）端到端自对弈强化学习训练与评测系统。

## 训练结果

发布的权重是 **40 万**轮（`checkpoints/u400000`，学习率 3e-4，熵系数 0.03，
Oracle 系数 0.2，种子 1），在 i7-13700H + RTX 2000 Ada 上从零训完。每 200 轮
对 PlanAgent 打 200 副牌（600 局，三个座位轮换）；每 500 轮对 PIMC 16×400
打 60 副牌（180 局）。每次评估重新发牌，单点会晃，曲线保留原始点并画出平滑趋势。

第 40 万轮的结果：对 PlanAgent **胜率 0.525 / ADP +0.384**，对 PIMC 16×400
**胜率 0.367 / ADP +0.129**。三人局的机会水位是 0.333。

![跑得快评估曲线](checkpoints/u400000/eval_curves.png)

| 段 | vs PlanAgent WP / ADP | vs PIMC(16x400) WP / ADP |
| :--- | :--- | :--- |
| u160000–229000 | 0.503 / +0.338 | 0.360 / +0.139 |
| u229000–377000 | 0.508 / +0.347 | 0.366 / +0.146 |
| u377000–400000 | 0.511 / +0.350 | 0.366 / +0.155 |
| u400000（终点） | 0.525 / +0.384 | 0.367 / +0.129 |

权重在 `checkpoints/u400000/`：`actor.pt`、`critic.pt`、Adam 动量 `opt.pt`、
联赛对手池 `hist_pool/`、两份评估 CSV、`eval_curves.png` 和 `meta.txt`。
从这份检查点续训会读到第 400000 轮，下一轮是 **400001**。`--updates` 必须大于
400000，否则会立刻退出。输出写到新目录，不要覆盖 `checkpoints/u400000`。

```bash
./build/perfectpao_train --backend cuda --updates 500000 \
    --threads 14 --games 1024 --mb 4096 \
    --resume checkpoints/u400000 --out ckpt_resume
```

更早的 Mac 权重仍在 [`checkpoints/u24000/`](checkpoints/u24000/)。

内置 AI 天梯（当前构建）：PIMC 标准档胜 PlanAgent 0.55（定牌加过牌约束过滤后
从 0.42 提升，换搜索实现后用 `perfectpao_ladder` 重校准）；PlanAgent 胜双贪心
0.49，贪心胜随机 0.68。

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
6. **按座位 Oracle 奖励**：adv(s) = n(s) − min(n(其他两家))，出牌者获得 (lastAdv − curAdv)×coef；coef 恒定（默认 0.2），与 PerfectDouCPP 一致。
7. **零和终局结算**：/16 归一的收分制替代 ADP 炸弹翻倍。
8. **双重评测闭环（对齐 DouZero 流程）**：训练中周期性深拷贝模型，每副牌轮换三席、贪心 argmax、并行对弈 PIMC（`eval_vs_pimc.csv`，算力分档）与 PlanAgent（`eval_vs_rule.csv`），滚动快照 + 自动淘汰，`tools/plot_eval.py` 出曲线。
9. **学习引导搜索**：训练好的策略网络可作为 PIMC 根节点先验（PUCT + 按先验序展开，`perfectpao_eval --guidance W`），在低搜索预算下由网络决定"搜哪些着法"——学习与搜索的主流组合，搜索内部其余节点保持纯 UCB1。

## 快速开始

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure        # 40 项单测全绿

# 本机 CPU 半资源配方（scripts/run_cpu_mac.sh 同参数）
./build/perfectpao_train --updates 24000 --games 256 --threads 2 --epochs 1 \
    --lr 1.1e-4 --out ckpt_demo --resume ckpt_demo \
    --pimc-opp-prob 0.35 --pimc-opp-worlds 4 --pimc-opp-iters 60 \
    --eval-every 50 --eval-decks 100 \
    --pimc-every 250 --pimc-decks 30 --pimc-threads 1 --snapshot-every 100
./build/perfectpao_eval --ckpt checkpoints/u400000 --decks 200 --opponent pimc \
    --worlds 16 --iters 400 --threads 8
./build/perfectpao_ladder --worlds 16 --iters 400 --decks 100 --threads 6
python tools/plot_eval.py --csv ckpt_demo/eval_vs_rule.csv ckpt_demo/eval_vs_pimc.csv \
    --labels "vs PlanAgent" "vs PIMC" --out ckpt_demo/eval_curves.png
```

lr / ent / oracle 系数均为恒定常数（默认 3e-4 / 0.03 / 0.2），步长由 KL 早停
（1.5×`--target-kl`）控制；旧 `--lr-final` / `--oracle-final` / `--oracle-switch`
已删除。断点续训保持原参数追加 `--resume <DIR>`（发牌序列按
`seed + update × 7919` 确定性延续）。

### 去 GPU 机器训练（推荐的下一步）

代码已跨平台（`--backend cuda`），搬迁只需换 LibTorch + 脚本：

1. 装 CUDA 版 LibTorch（或带 CUDA 的 pip torch），`CMAKE_PREFIX_PATH` 指向
   `torch.utils.cmake_prefix_path` 后重新 cmake 编译
2. Windows 改 `scripts/run_cuda.bat` 顶部三个路径后运行（续训用
   `resume_cuda.bat`）；Linux 用 `scripts/run_cuda_linux.sh` /
   `resume_cuda_linux.sh`；停止用 `stop_all.bat` / `stop_all_linux.sh`
3. 脚本配方仿兄弟项目 bat：`--backend cuda --threads 16 --games 768 --mb 2048`，
   每 200 轮 300 decks 评估、每 500 轮 30 decks PIMC 评估、快照自动 pruning
4. 想从已发布权重接着训：`--resume checkpoints/u400000`（网络结构须一致：
   hidden 256 / lstm 128）

## 参考文献

1. **DouZero**: Daochen Zha, et al. *Mastering DouDizhu with Self-Play Deep Reinforcement Learning*, ICML 2021.
2. **PerfectDou**: Yang Guan, et al. *PerfectDou: Dominating DouDizhu with Perfect Information Distillation*, NeurIPS 2022.
3. **PerfectDouCPP**: 完美信息蒸馏斗地主训练系统的 C++ 工程实现（本项目框架来源）。
