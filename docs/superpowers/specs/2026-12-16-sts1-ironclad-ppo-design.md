# STS1 战士 AI · 简化 PPO 学习项目 设计

日期：2026-12-16
状态：待用户批准（已过一轮 builder check）

## 0. 一句话

用 Apotheosis 的 MIT 许可 Rust 规则引擎 `sts_env` 作为环境，自己从零写一个简化的「实体 Transformer + masked PPO」训练环，先学会打战士的战斗，再扩展到整局，目的是把 spirenet（STS2）的 RL 流程完整走一遍、并理解每一块。

## 1. 背景与意图

用户的话：

- 想「复习一遍流程用于学习」，先学习 spirenet 的思路；
- 自己写一遍（可以简化的）PPO 训练环，而不是直接用现成训练代码；
- 目标是一个「杀戮尖塔 1 的战士的 AI」；
- 已选定方案 A：环境用 `sts_env`，先战斗后整局，配一个小型实体 Transformer。

为什么选 STS1 + `sts_env`：

- STS1 的战士规则资料、卡池都成熟，学习时容易判断 agent 做得对不对；
- [Apotheosis](https://github.com/StS-Apotheosis/Apotheosis)（MIT）仓库里有纯 Rust 重写的游戏规则引擎，Python 接口 `sts_env` 提供 `VecEnv`：批量并行、每步观测表 + 256 槽动作掩码、同步 autoreset、truncation 终局观测池、种子队列，正好是 RL 训练需要的接口；**不需要装 STS1 游戏本体、不需要 Mod**；
- spirenet 的价值在于训练栈组织与技巧（实体 token、pointer head、PPO、评估协议），Apotheosis 的价值在于环境和参照实现；我们只借思路，不抄代码。

「成功」对用户意味着：能用自己的话讲清每一块，能改动它，并看到可复现的学习曲线；最终能完成整局（不追求强度）。

## 2. 目标 / 非目标 / 反目标

### 目标

1. 一条**自己写的、同步单进程**的 PPO 训练环，跑在 `sts_env` 的 Ironclad 环境上，代码量保持在能通读的范围。
2. 一个小型实体 Transformer：观测表每行 → token，动作头对合法动作槽打分（pointer head 的简化版），值头输出标量。
3. 三个阶段各有一个可检查的验收（用户确认：M2/M3 不设胜率门槛，能稳定走完并测出胜率即达标；达不到验收线时记录负结果并诊断，仍继续完成后续阶段）：
   - M1：战斗 Episode（第一幕强怪池 `act1_starter_strong`、Ascension 10、战士初始牌组）上，尽量展示相对随机合法动作基线的学习信号；
   - M2：单幕（`episode="act"`）上能稳定完成并测出胜率；
   - M3：整局从 Neow 到心脏（若 `sts_env` 的 run episode 配置确认可用），能完成整局并给出胜率。
4. 固定评估种子面板 + 对照基线 + 可读的日志；**评估种子不进训练**。
5. 每个模块有说明，能对应回 spirenet 的做法。

### 非目标

- 复现 spirenet 的 A10 胜率，或 Apotheosis 的 93.6% / 97.1%；本机（单卡）不现实。
- 多角色、多语言、可视化界面、真实游戏窗口连接。
- 异步 actor/learner、CUDA graph、`torch.compile` 大工程化，以及 spirenet 的 ExIt、kickstart、plans、hard-case replay、机制编码器、特征工程等高级技巧。
- 分布式训练、多 GPU、多机。

### 反目标（就算能跑也算失败）

- 偷看隐藏信息（RNG、未来房间、未公开牌序）；特征只来自 `sts_env` 公开的观测表与 schema，不读引擎内部/随机数状态。
- 直接用现成 PPO 库（stable-baselines3 等）代替自己写训练环；可以读它们的实现对照，但代码是我们自己的。
- 把评估种子混进训练；或只在评估面板上调参后再把同一面板当「held out」报告。
- 把「不工作」用调小指标掩盖；比如把 episode 截断设得很短来刷分。

## 3. 约束与已知环境

- 机器：Windows 11 x64，PowerShell；NVIDIA GeForce RTX 4060 Laptop GPU 8 GB；24 逻辑核；内存总量未读到（CIM 拒绝访问），按 ≥16 GB 保守假设。
- Python 3.15.2（`D:\Programs\Python\Python315\python.exe`）；用户 site 已有 torch 2.15.0+cu132，`torch.cuda.is_available() == True`。项目用独立 venv 固定依赖，但仍用 Python 3.15。
- 引擎：`self-sts-engine==1.6.0`，`sts_env` 包 + 预编译核心；有 `cp311-abi3-win_amd64` wheel（GitHub release asset），abi3 兼容 3.11+，纯 Rust 重实现，不需要游戏文件。
- 依赖：`numpy`、`torch`、`self-sts-engine`；开发测试用 Python 标准库 `unittest`（本机 pip 临时目录写入受限，不引入额外测试依赖）。不引入 gym / SB3 / hydra。
- 工作区根目录有一个 `inspect.py`，会遮蔽标准库 `inspect`（已实测导致 `import torch` 失败：`module 'inspect' has no attribute 'signature'`）。**所有命令都在项目目录内、用项目 venv 运行**，绝不在工作区根目录跑 python。
- 网络：本机 shell 的 git / curl 访问 GitHub 出现 schannel 凭证错误；`web_fetch` 可以访问。已实测：用 Python `urllib` 下载 release wheel 成功，`pip install` 在本机被沙盒的临时目录写入权限挡住（PermissionError）；可行路径是 urllib 下载 + `zipfile` 解压 wheel 到 `.venv/Lib/site-packages`（已实测 `sts_env` 导入成功，schema 版本 `(2, 1)`，VecEnv 可 reset/step）。
- 规模按单卡设计：`N` 个环境（建议 16–64，可调）、小模型（<1M 参数）；纯 CPU 应能跑通但更慢。
- 预算（用户确认）：1–2 周；单卡、每次训练几小时以内。

## 4. 候选方案与选择

**A（已选）**：`sts_env` + 先战斗后整局 + 小型实体 Transformer。
优点：环境成熟且快；战斗 episode 短（几十步），能很快看到 PPO 学习信号，再处理整局的长视界与奖励塑形；表示设计与 spirenet 同构但更简单。

**B（未选）**：先用 `sts_env` 的 `game="toy"` fixture 跑通极简 MLP + PPO，再换真环境直接整局。
优点：算法路径最短；缺点：学到的主要是 PPO 而非游戏 AI 的表示设计，后期想提升要换模型。

**C（未选，不推荐）**：真实游戏 + CommunicationMod（ModTheSpire/BaseMod）。
缺点：需装游戏与 mod、采样慢、工程与学习目标无关。

**决定**：走 A。但 B 的元素保留为**测试策略**：`sts_env` 的 toy 环境（如果接口同样可用）或合成数据只用于 PPO 单元测试/冒烟，不用于主训练。

## 5. 总体结构

```
sts_env VecEnv (N 个游戏并行, 后台线程)
   │  ring: obs 表 / mask[256] / events / ep_stats / done / final_ref
   ▼
env.py        重置/步进/环形缓冲/终局观测收集
   ▼
featurize.py  schema 驱动：观测表每行 -> token；动作布局 -> 动作特征
   ▼
model.py      实体 Transformer -> 策略 logits(256, masked) + 标量 value
   ▼
ppo.py        采样 rollout -> GAE -> 多 epoch minibatch 更新
   ▼
train.py / evaluate.py / logging：配置、保存、固定种子评估、指标
```

对应 spirenet 的学习映射：

| spirenet | 本项目 |
|---|---|
| entity tokenizer（表行→token、id 嵌入、数值缩放） | `featurize.py`（按 schema，不硬编码偏移） |
| SpireNet（pre-norm Transformer + pointer head + value/aux heads） | `model.py`（小号：2 层 d=128，标量 value，其余头先不做） |
| learner PPO（clip、GAE、entropy、KL brake） | `ppo.py`（clip/GAE/entropy；KL 只做监测，不做自适应 lr） |
| actor 多进程 + 共享内存 + CUDA graphs | 不做：单进程同步 + `VecEnv` 自带线程 |
| ExIt / kickstart / plans / hard-case / 机制编码器 | 不做（非目标） |
| dev/blind 面板与 Wilson 区间 | 固定种子面板 + 随机基线；报告区间 |

## 6. 阶段与验收

每个阶段是独立可交付的 checkpoint。用户确认：如果某阶段在计划投入内达不到验收线，记录负结果并诊断，继续完成后续阶段的代码与流程（不卡死在门禁上）；M2/M3 的「达标」只要求能稳定走完并测出胜率，不设胜率门槛。

### M0：环境接入 + 特征化 + 随机基线

- 装 `self-sts-engine`，跑通官方 `engine/smoke.py` 的等价物（VecEnv 创建、alloc_ring、reset、step、gather_final）。
- 确认本机 Python 3.15 + torch 2.15 + wheel 可用；把引擎版本、schema 版本/hash、关键 config 写进运行元数据。
- 检查 `env.schema()`：列出观测表、静态表、列定义、vocab/enum 大小；检查 `action_layout()`。
- 实现 `featurize.py` 初版（见 §8）并用一段固定战斗序列做形状/合法性测试。
- 固定种子面板 + 随机合法动作基线：战斗（`act1_starter_strong`, Ascension 10）的胜率、平均步数、平均 HP 损失。实测弱怪池 A0 随机已约 94% 胜率，信号饱和，所以 M1 用强怪池 A10（随机约 56% 胜率）。
- 验收：测试通过；随机基线数字被记录；能够 `N` 个环境连续跑 10k 步无崩溃；无 NaN、无全非法 mask 行。

### M1：战斗 PPO

- 环境：`episode="combat"`，`sts` sampler 用第一幕强怪池（`act1_starter_strong`）；Ascension 10。
- 训练/评估：训练种子流与评估种子流分离；评估用相同种子面板 + 贪心动作，报 Wilson 区间。
- 验收（建议阈值，可讨论）：
  - 训练几千到几万条 episode 的量级内，评估胜率从随机基线明显上升（例如随机约 30–60%，训练后显著更高；具体目标看基线）；
  - 训练曲线可复现（同 seed 两次运行趋势一致）；
  - KL/entropy/clip 指标健康（没有发散/坍缩）。
  - 若学不起来：先怀疑特征丢失关键信息或 reward 稀疏，再简化模型，而不是先堆超参。

### M2：单幕

- 切到 `episode="act"`（具体 sampler/neow 配置在 M0 时用引擎文档/schema 确认），加入 M2 的奖励塑形与截断 bootstrap。
- 模型可以沿用 M1（同一维度），不需要重写。
- 验收：能完整跑完一幕并测胜率；与 M1 的无塑形奖励版本做对照；训练曲线不崩。

### M3：整局

- 若 `sts_env` 支持完整 run episode（Neow→Act 4 心脏，文档提到 run episodes、final_act、heart_killed）：切换并接入。
- 验收：agent 能完成整局；报告胜率、到达层数分布；与 M2 相比不出现数值崩溃。**不设定接近 Apotheosis 的目标。**

### 可选延伸（不在本次验收）

Ascension 10、分布价值头、KL 自适应 lr、课程学习、并行 actor、从已有 checkpoint 热启动、简单的 search。这些留给学完后的下一步。

## 7. 环境接入（`env.py`）

依据 `sts_env` 的接口文档（`vec_env.py` 模块文档、`schema.py`、`rollout.py`）：

- 构造：`VecEnv(num_envs=N, num_threads=..., seed=..., config={...})`；`config` 中明确写：
  - 各阶段 `episode`：`"combat"` / `"act"` /（M3 待确认的整局配置）；
  - `sts`：sampler（M1 用 `act1_starter_strong`）、`ascension`：10；M2/M3 的具体 sampler/ascension 在 M0 实测后固定；
  - 其余会影响玩法的默认开关在 M0 时逐条检查并**显式写出**（引擎文档显示多个默认行为随版本变化，如 `auto_claim_potions`、`afterstate_nodes`、`run_ends_at_kill` 等）；把完整 config 存进运行元数据。
- 缓冲：
  - `ring = env.alloc_ring(T)`（`T = rollout_steps + 1`），`final = env.alloc_final_pool(Kf)`；
  - 严格遵守 double-buffer 规则：在对槽位 `s` 的副本完成处理前不让引擎覆写它；绑定数组在 `reset/step` 期间不由 Python 写；
  - `env.reset(out_slot=0)`；循环中读 `ring[...][t]`，`env.step(actions, out_slot=t+1)`。
- 动作：`actions` 为 int32 `[N]`，索引 0..255；`mask` 为 `[T, N, 256]`（非零=合法）；`layout = env.action_layout()` 给出 `verb/src_table/src_row/tgt_row`（按 `layout.py`：END_TURN=0，PLAY 1..70，USE_POTION 71..105，DISCARD_POTION 106..110，SELECT_CARD 111..206，CHOOSE_OPTION 207..238，CONFIRM=239，SKIP=240）。
- 奖励来源：每步的 `events` 表（如 `hp_lost`、`floor_delta`、`victory` 等，以 schema 列名为准）；episode 结束时 `ep_stats`（win/death 等）。列缺失要显式报错，不能静默 0。
- done 处理：`done = terminated | truncated`；terminated 时 bootstrap 值=0；truncated 时用 `env.gather_final()`（或等价 API）取终局观测算 `V(s_T)` 作为 bootstrap；取不到（`missing` / `valid=False`）当 terminated 处理并计数。
- 自动 reset：env 在同一步里已完成 autoreset，`obs[t+1]` 已是新 episode 的第一个状态；`ep_stats` 在 done 的那一步提供刚结束 episode 的信息；新 episode 的终止/统计由账本负责对齐。
- 固定评估：单独一个 VecEnv（或 `set_seed_queue`）喂面板种子；训练环境用另一段种子流；永不混用。

**待 M0 核实的具体点**（写入实现前的 checklist）：episode 取值与配置键（combat/act/run、neow、final_act）；toy 环境是否同接口；`gather_final` 的调用时机与释放语义；`ep_stats` 列名；`events` 列名；观测表列表与每表形状上限。

## 8. 观测特征化（`featurize.py`）

原则：**按 `env.schema()` 的列名/类型工作，不写死列偏移**；表缺失、列缺失、形状不符都抛错，不静默补 0。

- 选表：配置里列一个表名白名单（M1 从 schema 中挑战斗需要的：cards、monsters、relics、potions、options、scalars 等；具体名字以运行时 schema 为准）。M2/M3 再把 map/paths 等加进来。
- 行 → token：
  - 对每张可变行数表，最多取配置的行数上限 `cap[table]`（例如 cards 48、monsters 6、relics 32、potions 5、options 32），不足补零行并置 `row_valid=False`；
  - id 列 → 每表/每 vocab 一个可学习嵌入（嵌入表大小来自 schema 的 vocab 大小）；
  - enum 列 → 小嵌入；
  - 数值/布尔列 → 先 `sign(x)*log1p(|x|)` 或直接归一化，再过一个小线性层；
  - 把该行所有列特征 concat 后过线性层得到 d_model 维 token；加「表类型嵌入」；
  - 额外加一个 `[CLS]` 全局 token。
- 动作特征（pointer head 的简化）：
  - 每个动作槽 256 个：用 `action_layout()` 的静态元数据（verb、src_table、src_row、tgt_row）做嵌入；
  - 源实体：若 `src_table` 属于已编码的表，取对应行的 token（cards 的 hand 行 / potions 行 / options 行 / cards 的牌行等）；
  - 目标实体：PLAY/USE_POTION 有目标时取 monsters 行 tgt_row 的 token（无目标用零向量）；
  - `logit = MLP([CLS_out, action_emb, src_out, tgt_out])`；非法槽用 mask 置 `-inf`。
- 输出：一个字典/结构，包含 token 特征与有效 mask、动作静态特征、每步合法 mask。张量可预先构造为 numpy，再在训练时转 torch。
- 注意点：`src_row` 与 `row` 的语义以 schema/layout 为准（cards 表同时用于手牌与选牌等不同决策，行号含义随决策变化——实现前用几条真实观测核对）。行上限截断会丢信息，初版接受并记录；若发现关键信息被截，先调高上限或按决策类型调整选择规则。

## 9. 模型（`model.py`）

- Transformer encoder：`d_model=128`，`n_layers=2`，`n_heads=4`，FFN 宽 256，pre-norm，无位置编码（集合输入），无 dropout（或 0.1 可选）。
- 输入：§8 的 token 序列 + CLS；输出 token 向量。
- 策略头：按 §8 动作特征给 256 个槽打分；非法槽 −inf；训练时对合法槽做 masked categorical（softmax、采样、log-prob），评估用 argmax（贪心）。
- 值头：CLS 输出 → MLP → 标量 `V`。
- 参数总量 < 1M，8 GB 显存绰绰有余；CPU 也能跑。

## 10. PPO（`ppo.py`）

- 采样：同步 `N` 个环境跑 `T` 步（例如 N=32, T=128，可调）；每步记录：
  - 观测的 token 输入（或其压缩表示）、动作掩码、所选动作、`log_prob_old`、`value_old`、reward、done；
  - 若特征化很昂贵，可存原始观测表再在更新时重算（初版直接存张量，简单但注意内存；N×T 小，没问题）。
- 回报与优势：
  - GAE(λ=0.95)；
  - 折扣：M1 战斗 `γ=0.99`；M2+ 用 `γ=0.999`（或按 spirenet 的做法 `γ=1` + 奖励塑形；设计选 `γ=0.999` 并作为可调项，理由是简单且不会让整局信号完全消失）；
  - terminated 的 bootstrap=0；truncated 用 `V(final_obs)` bootstrap（§7）；
  - 每个 episode 边界不跨；GAE 在 done 处截断并接上 bootstrap。
- 更新：
  - `epochs=4`，`minibatch_size` 如 2048 步；
  - 优势标准化；policy loss 用 clipped surrogate（ε=0.2），value loss 用 MSE（系数 0.5），entropy 系数 0.01；
  - 梯度裁剪 0.5；Adam(lr=3e-4, eps=1e-5)；
  - 可选：approx KL 超过阈值（如 0.05）提前结束 epoch。
- 诊断：approx KL、clip fraction、entropy、explained variance、reward/episode、吞吐（env steps/s）、每阶段耗时。
- 稳定性保护：检测 NaN/Inf 立即报错；mask 行全非法报错；对 logits 做最大减（数值稳定）。

## 11. 奖励（`reward.py`）

初版（M1 战斗）：

- 每步：`r_hp = -0.1 * hp_lost / max_hp`（`hp_lost` 来自 `events`，以 schema 为准）；
- 结束：胜 `+1.0`，败 `-1.0`（死亡/失败包含其他终止原因，具体以 `ep_stats` 为准）。
- 说明：这是为学习信号清晰而设的简化；M2 再换成 spirenet 式的塑形。

M2/M3 整局（对齐 spirenet 的配方，简化）：

- 楼层 `+0.01`、精英 `+0.02`、Boss `+0.1`、胜利 `+1.0`、死亡 `-0.1`、HP 项（系数 0.1）。
- 事件列名以运行时 schema 为准；映射写在 `reward.py` 的显式表里并在测试中锁定。

## 12. 评估与指标

- 面板：训练用种子流 A；评估面板分两份互不相交的固定种子集：**dev**（例如战斗 400 局、单幕 100 局，按速度调整）与 **blind**（规模小一些）。dev 用于选择 checkpoint、调参和各阶段验收；blind 只在最后报告，不用于任何选择或调参。两份都不能进训练。
- 基线：同一面板上「随机合法动作」的胜率；所有性能都相对它报告。
- 报告：胜率 + Wilson 95% 区间、死亡/截断/失败分布、平均楼层、平均 HP、平均 episode 长度；训练曲线（评估点）。
- 复现性：固定 torch/numpy/env seed；保存每次运行的 config 与代码版本（至少 git commit）；GPU 贪心可能有近似并列的翻转，比较时用同面板并看多组评估点。
- 日志：`runs/<run>/config.json`、`metrics.jsonl`（训练指标，按 update 追加）、`eval/*.json`（评估结果）、`checkpoints/<step>.pt`；控制台打印简报。不需要复杂可视化。

## 13. 项目结构、配置与运行

```
sts1-ironclad-ppo/
  docs/superpowers/specs/2026-12-16-sts1-ironclad-ppo-design.md
  pyproject.toml            # 依赖: numpy, torch, self-sts-engine; 测试: stdlib unittest
  src/ppo_lab/
    env.py                  # VecEnv 封装（ring/final/done 语义）
    featurize.py            # 观测表 -> token / 动作特征（schema 驱动）
    model.py                # 实体 Transformer + pointer 头 + value 头
    reward.py               # events -> reward
    ppo.py                  # RolloutBuffer + GAE + update
    train.py                # 训练入口/配置/保存
    evaluate.py             # 固定面板评估
    logging.py              # JSONL / 控制台
  tests/                    # 见 §14
  runs/                     # 运行产物（gitignore）
```

- 配置：一个 Python dataclass（`TrainConfig`）+ 命令行参数覆盖；不用额外配置框架。所有关键设置（环境 config、模型维度、PPO 超参、种子、面板）都进运行元数据。
- 依赖：`numpy>=2.0`、`torch`（本机已有 CUDA 12 build 2.15.0）、`self-sts-engine==1.6.0`。venv 用 Python 3.15；若 wheel 安装因网络受阻，手动下载 release 的 wheel 到本地再 `pip install`。
- 运行入口（示意）：`python -m ppo_lab.train --episode combat --num-envs 32 --iters 200`；评估 `python -m ppo_lab.evaluate --checkpoint runs/<run>/checkpoints/<step>.pt --panel eval`。具体参数名由实现决定。

## 14. 测试策略

- 单元测试：
  - GAE 与手工逐项计算一致（含 done 边界、truncated bootstrap 两种情况）；
  - 动作掩码：非法槽概率为 0、legal-only softmax、贪心输出合法；
  - reward：给定伪造的 events/ep_stats 列，输出符合 §11 的表；
  - featurizer：用 toy env 或伪造 schema 的表做形状/有效 mask 断言；表/列缺失时抛错；
  - 动作布局映射与 `sts_env.layout` 一致（如果 API 可用）。
- 集成/冒烟：
  - 引擎安装冒烟（VecEnv 创建、reset、step、gather_final）；
  - 小规模训练 1–2 个 update 不 NaN、能保存/加载 checkpoint、能评估。
  - 若 toy 环境可用，用它做快测试；真实战斗环境只跑少量步数。
- 每个里程碑开始前先写/跑测试，再训练；训练不是验收的替代品。

## 15. 明确不做（防膨胀）

多角色、搜索/ExIt/树搜索、kickstart 蒸馏、行为克隆、plans/ban、机制编码器、对抗/课程、多进程 actor、CUDA graph、KL 自适应学习率、分布价值头、GUI 面板、真实游戏 bridge。学到想加时另开设计。

## 16. 已知风险与前置验证（按顺序）

1. **安装 `self-sts-engine`**：已实测 urllib 下载 + zipfile 解压到 venv site-packages 可用（`sts_env` 导入成功，schema `(2, 1)`，VecEnv reset/step 正常）；pip 方式在本机被临时目录权限挡住，不采用。
2. **引擎配置语义**：episode 取值（combat/act/run）、sampler 配置、neow/final_act、默认开关随版本变化——M0 用 schema/文档/源码核实并固定写法；记录版本。
3. **观测表与列**：表名、形状上限、vocab/enum 大小、`src_row` 语义——M0 打印 schema + 若干真实步核对。
4. **截断与终局观测**：`gather_final()` 语义、`final_ref`、`valid`/`missing` 与奖励边界；用单元测试覆盖。
5. **学习可行性**：战斗上能否显著高于随机。若否：优先检查特征（信息是否被行上限/选表丢掉、动作源-目标映射）、奖励稀疏、γ/λ，再考虑模型大小；必要时降 N/T 做快速迭代。
6. **整局学习的难度与耗时**：本机单卡，整局 episode 长、稀疏；对 M3 的期望只是「能稳定走完并测出胜率」，不设胜率门槛。若 M2/M3 学习不动，记录负结果并定位是表示/奖励/视界问题，这本身是学习目标的一部分。
7. **M3 前提与回退**：若 M0 确认 `sts_env` 无法提供完整的 Neow→Act 4 心脏 run episode，则本项目停在 M2 并报告，不改引擎、不换引擎（我的决定）。
8. **GPU 可复现性**：评估在 GPU 上近似并列会翻转；用固定面板 + 多评估点比较。
9. **性能/内存**：N 与环境线程数可按吞吐调；先测量再调大。

## 17. 我替你做的默认决定（可改）

- 项目目录 `sts1-ironclad-ppo/`、Python 3.15 venv、torch 2.15 + `self-sts-engine==1.6.0`、不引入 RL 框架。
- schema 驱动的特征化（不硬编码列），表白名单 + 行上限。
- 模型：d=128、2 层、4 头、标量 value；256 槽 masked pointer 打分。
- PPO：γ=0.99（战斗）/0.999（整局）、λ=0.95、clip 0.2、4 epochs、lr 3e-4、entropy 0.01、value 0.5、梯度裁剪 0.5。
- 奖励：M1 胜 +1 / 败 −1 / HP 项；M2+ 采用 spirenet 风格的楼层/精英/Boss/胜/死/HP 塑形。
- 评估面板：dev（战斗约 400 局、单幕约 100 局）选模/调参/验收，blind 只用于最终报告；随机基线对照（我的决定）。
- 阶段顺序 M0→M1→M2→M3。
- 阶段失败处理：记录负结果并诊断，继续后续阶段（用户确认）；M3 以引擎支持完整 run episode 为前提，不支持则停在 M2（我的决定）。

**留给实现者决定**：具体选哪些表、每表行上限的最终值、token 拼接/嵌入实现细节、张量布局与模块 API、测试文件组织、日志字段、CLI 参数名、N/T 与具体 batch 大小（以吞吐为据）。

## 18. 用户已确认 / 尚待确认

- 已确认：学习目的；自写简化 PPO 训练环；方案 A；方向为 STS1 战士 AI；预算 1–2 周、单卡每次训练几小时以内；M2/M3 不设胜率门槛（能稳定走完并测出胜率即达标）；某阶段未达标时记录负结果并诊断、继续后续阶段。
- 尚待确认：无阻塞性疑问（环境事实已实测；其余我按 §17 默认并标注可改）。
