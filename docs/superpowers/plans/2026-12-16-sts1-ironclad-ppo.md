# STS1 战士简化 PPO 学习项目 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 在 `sts_env`（Apotheosis 的 MIT 版杀戮尖塔 1 规则引擎）上，从零写出一个小型实体 Transformer + masked PPO 训练环，完成战士从战斗（M1）→ 单幕（M2）→ 整局（M3）的 AI，目的是学通一遍 RL 流程。

**Architecture:** 单进程同步 `VecEnv` 采样 + 手写 PPO。观测表按 schema 驱动编码成实体 token 集合，2 层 Transformer 输出 CLS/实体向量，256 个动作槽各用「CLS + 源实体 + 目标实体 + 动作动词」打分（pointer 头的简化版），标量价值头；PPO 用 GAE + clipped surrogate。先战斗、后单幕、再整局；使用 dev/blind 固定种子面板与随机合法动作基线。

**Tech Stack:** Python 3.15（venv `--system-site-packages`）、PyTorch 2.15.0+cu132（已有，CUDA 可用）、NumPy、`self-sts-engine==1.6.0`（`sts_env`，schema 2.1）、标准库 `unittest`。

**Spec:** `docs/superpowers/specs/2026-12-16-sts1-ironclad-ppo-design.md`

## Global Constraints

- 工作目录固定为 `sts1-ironclad-ppo/`（当前 workspace 是 `C:\Users\Lenovo\Documents\deepseek-harness\default-workspace`，项目在其下的 `sts1-ironclad-ppo`）。所有命令在项目目录内用 PowerShell 执行。
- **绝不在 workspace 根目录运行 Python**：根目录的 `inspect.py` 会遮蔽标准库 `inspect`，导致 `import torch` 等失败。每次都用 `.venv\Scripts\python.exe` 且 cwd 为项目目录。
- Python 环境：`python -m venv .venv --system-site-packages`（系统 Python 3.15.2；已有 torch `2.15.0+cu132`、`torch.cuda.is_available() == True`、RTX 4060 Laptop 8GB、24 核）。不安装/升级 torch。
- 引擎安装方式（已实测本机 pip 临时目录写入被沙盒拒绝）：用 Python `urllib` 下载 GitHub release 的 `self_sts_engine-1.6.0-cp311-abi3-win_amd64.whl`，用 `zipfile` 解压到 `.venv/Lib/site-packages`。不要用 `pip install` 安装它。
- 测试框架用标准库 `unittest`（不引入 pytest）；运行方式：`.venv\Scripts\python.exe -m unittest discover -s tests -v`。需要引擎的测试在 `sts_env` 无法导入时 skip。
- 不用任何 RL 框架（gym/SB3/hydra）；不读隐藏信息（不直接读 RNG、未来房间、未公开牌序）；特征只取 `FeatureSpec` 白名单中的公开 obs 表。
- 取表/列必须通过 schema 名称（`schema[table].col(name)` 或 `schema.tables[table].columns`），不得写死列偏移。表、列、形状缺失时抛错，不静默补零。
- 引擎配置用已实测的写法：`{"decision_cap": 6000, "turn_cap": 200, "sts": {...}}`；`episode` 等键放在 `sts` 内。
  - M1（combat）：`{"sts": {"sampler": "act1_starter_strong", "episode": "combat", "ascension": 10}}`
  - M2（act）：`{"sts": {"sampler": "act1_starter_strong", "episode": "act", "final_act": false, "ascension": 0}}`
  - M3（run）：`{"sts": {"sampler": "act1_starter_strong", "episode": "run", "neow_fraction": 1.0}}`（`final_act` 默认 on = 打到心脏）
- 观测表（schema 2.1 实测，共 20 张）：`scalars, cards, cards_b, hand_dmg, monsters, powers, potions, options, relics, map, mask, paths, bags, cards_draw, next_hand, act_deck, orbs, intents, counts, hashes`；ring 表：`events, ep_stats, terminated, truncated, outcome, error_code, final_ref`。
- 表形状实测：`scalars (80,)`、`cards (96,15)`、`cards_b (96,12)`、`hand_dmg (10,6)`、`monsters (6,24)`、`powers (64,8)`、`potions (5,8)`、`options (32,12)`、`relics (48,6)`、`map (106,3)`、`paths (8,48)`、`bags (48,3)`、`mask (256,)`。
- 模型固定超参：d_model=128、2 层、4 头、FFN=256、id embedding=32、numeric hidden=64、verb embedding=32、head hidden=128、标量 value、无 dropout。
- PPO 默认：γ=0.99（combat）/ 0.999（act、run），λ=0.95，clip=0.2，epochs=4，lr=3e-4，entropy_coef=0.01，value_coef=0.5，max_grad_norm=0.5，max_kl=0.05，minibatch=2048，rollout_steps=128。
- 奖励默认：combat = 终局 `win*1.0 - death*1.0 + 终局HP奖励 0.1*hp/max_hp`；act/run = 每步 `floor_delta*0.01 + elite_won*0.02 + boss_won*0.1 + victory*1.0 - death*0.1`，done 时再加 `0.1*hp/max_hp`。
- 种子：训练 seed 0；dev 评估 seed 900001；blind 评估 seed 900002。900001/900002 永不用于训练。dev 用于调参/选 checkpoint/阶段验收；blind 只用于最终报告。
- 预算：1–2 周；单卡，每次训练几小时以内。M2/M3 不设胜率门槛；某阶段未达验收线时记录负结果并诊断，仍继续后续阶段。
- 运行产物写到 `runs/`（不提交）；评测 JSON 写到 `eval/`（可提交）；`.venv/`、`vendor/`、`.tmp/` 不提交。
- 里程碑：M0 环境与随机基线；M1 战斗 PPO；M2 单幕；M3 整局。不要加入非目标（搜索、ExIt、kickstart、plans、机制编码器、多进程 actor、真实游戏连接等）。

## Review Focus

1. **Truncated episode 的 bootstrap**：达到 decision/turn cap 的 truncated 步必须用 final pool 里的 pre-reset 观测算 `V(s_T)`；final obs 缺失或 `valid=False` 时必须按 terminal（bootstrap 0）处理并计数，不能崩溃或误用新 episode 的观测。测试在 Task 2、Task 6。
2. **无合法动作的 mask 行**：任何一步若 `mask` 某行全 0（引擎异常/观测错位），采样与更新前必须抛 `ValueError`，不能产生 NaN 或随机选非法动作。测试在 Task 6。
3. **schema/表/列漂移**：缺少 `monsters` 等观测表、或缺少奖励需要的 `hp_lost`/`win`/`hp` 等列时必须抛错（`KeyError`/`ValueError`），绝不静默补零。测试在 Task 3、Task 4。
4. **autoreset 边界**：done 步的 `events`/`ep_stats` 属于刚结束的 episode，而同一步返回的 `obs` 已经是新 episode 的；GAE 必须在 done 处切断且不计入下一集。测试在 Task 2（cap 步）与 Task 6（GAE 的 done/truncated 用例）。
5. **动作→实体指针映射**：256 个动作槽的 `src_token`/`tgt_token` 必须按 `action_layout` 正确映射到 `cards`/`potions`/`options`/`monsters` 行；无源/无目标时是 -1；用真实 mask 采样必须永远选到合法动作。测试在 Task 4、Task 6。

---

## File Structure

- `pyproject.toml`、`README.md`、`.gitignore`
- `scripts/inspect_engine.py`：打印引擎 schema/action_layout 并验证三种 episode 配置。
- `docs/engine-notes.md`：M0 实测的引擎/Schema 事实（表、列、配置、种子基线）。
- `docs/experiments.md`：每个里程碑的基线、训练命令、评估结果、诊断与负结果。
- `src/ppo_lab/__init__.py`
- `src/ppo_lab/env.py`：`SpireEnv`、`EnvConfig`、`ObsBatch`、`StepBatch`（ring/final 语义封装）。
- `src/ppo_lab/reward.py`：`RewardConfig`、`compute_reward`。
- `src/ppo_lab/featurize.py`：`FeatureSpec`、`ActionSpec`、`Featurizer`、`TokenBatch` 工具、`normalize_numeric`。
- `src/ppo_lab/model.py`：`ModelConfig`、`PolicyValue`。
- `src/ppo_lab/ppo.py`：`PPOConfig`、masked 分布工具、`compute_gae`、`Rollout`、`PPOTrainer`。
- `src/ppo_lab/config.py`：`TrainConfig`、构建 env/feature/reward/model 的工厂。
- `src/ppo_lab/evaluate.py`：`wilson_interval`、`evaluate_model`、`evaluate_random`、CLI。
- `src/ppo_lab/train.py`：训练循环、日志、checkpoint。
- `tests/test_engine_smoke.py`、`test_env.py`、`test_reward.py`、`test_featurize.py`、`test_model.py`、`test_ppo_math.py`、`test_ppo_update.py`、`test_evaluate.py`、`test_train.py`。

---

### Task 1: 工程骨架、venv、引擎安装与 schema 侦察

**Files:**
- Create: `pyproject.toml`, `.gitignore`, `README.md`, `src/ppo_lab/__init__.py`, `scripts/inspect_engine.py`, `tests/test_engine_smoke.py`, `docs/engine-notes.md`
- Create (commands): `.venv/`, `vendor/`（均不提交）

**Interfaces:**
- Produces: `.venv\Scripts\python.exe` 能 `import sts_env, torch, numpy, ppo_lab`；`docs/engine-notes.md` 记录实测事实。

- [ ] **Step 1: 初始化项目与 git**

```powershell
git init
New-Item -ItemType Directory -Force src\ppo_lab, scripts, tests, docs\superpowers\specs, docs\superpowers\plans | Out-Null
```

`.gitignore` 写入：

```
.venv/
vendor/
.tmp/
runs/
.worktrees/
.superpowers/
__pycache__/
*.pyc
```

`pyproject.toml` 写入核心元数据（不用于 pip 安装）：

```toml
[project]
name = "ppo-lab"
version = "0.1.0"
requires-python = ">=3.11"
dependencies = ["numpy>=2.0", "torch>=2.7", "self-sts-engine==1.6.0"]
```

- [ ] **Step 2: 建 venv、装引擎、加 src 路径**

```powershell
python -m venv .venv --system-site-packages
New-Item -ItemType Directory -Force vendor | Out-Null
.venv\Scripts\python.exe -c "import urllib.request; open('vendor/self_sts_engine-1.6.0-cp311-abi3-win_amd64.whl','wb').write(urllib.request.urlopen('https://github.com/StS-Apotheosis/Apotheosis/releases/download/v1.6.0/self_sts_engine-1.6.0-cp311-abi3-win_amd64.whl', timeout=120).read())"
.venv\Scripts\python.exe -c "import zipfile; zipfile.ZipFile('vendor/self_sts_engine-1.6.0-cp311-abi3-win_amd64.whl').extractall('.venv/Lib/site-packages')"
Set-Content -Path .venv\Lib\site-packages\ppo_lab_src.pth -Value (Resolve-Path .\src).Path -Encoding ASCII
.venv\Scripts\python.exe -c "import torch, numpy, sts_env; print(torch.__version__, torch.cuda.is_available(), numpy.__version__, sts_env.__file__)"
```

Expected：`2.15.0+cu132 True 2.x ...\sts_env\__init__.py`。

- [ ] **Step 3: 写并运行 `scripts/inspect_engine.py`，产出 `docs/engine-notes.md`**

脚本必须：创建默认 `VecEnv(1, num_threads=1, seed=1)`；打印 `schema.version`、`schema.obs_tables`、`schema.ring_tables`、每张表的 `shape/dtype` 与列名（至少 `scalars/cards/cards_b/hand_dmg/monsters/powers/potions/options/relics/map/paths/bags/mask/ep_stats/events`）；打印 `action_layout()` 的 keys；并按 Global Constraints 的三种 `sts` 配置各构造一次 `VecEnv(1, num_threads=1, seed=1, config=...)`、`alloc_ring(2)`、`alloc_final_pool()`、`reset(0)`，打印成功或异常。

`docs/engine-notes.md` 至少记录：schema 版本（实测 `(2, 1)`）、`schema.schema_hash` / `static_digest`、obs/ring/static 表清单、上述表形状、`ep_stats` 列清单（其中有 `win, hp, max_hp, decisions, outcome, floor, act`）、`events` 列清单（其中有 `hp_lost, victory, death, floor_delta, elite_won, boss_won, combat_won, escaped, stalled`）、三种 episode 配置是否可用、`action_layout()` 的返回 keys（`verb, src_table, src_row, tgt_row, version, action_count`）。

- [ ] **Step 4: 写引擎冒烟测试**

`tests/test_engine_smoke.py`：

```python
import unittest
try:
    import sts_env
except ImportError:
    sts_env = None

@unittest.skipIf(sts_env is None, "sts_env not installed")
class TestEngineSmoke(unittest.TestCase):
    def test_schema_and_step(self):
        env = sts_env.VecEnv(2, num_threads=1, seed=1)
        schema = env.schema()
        self.assertEqual(schema.version[0], 2)
        ring = env.alloc_ring(2)
        env.alloc_final_pool()
        env.reset(0)
        mask = ring["mask"][0]
        self.assertEqual(mask.shape, (2, 256))
        self.assertTrue((mask != 0).any(axis=1).all())
        env.step(mask.argmax(axis=1).astype("int32"), 1)
        self.assertEqual(env.engine_errors, 0)

    def test_episode_configs_are_accepted(self):
        configs = [
            {"sts": {"sampler": "act1_starter_strong", "episode": "combat", "ascension": 10}},
            {"sts": {"sampler": "act1_starter_strong", "episode": "act", "final_act": False, "ascension": 0}},
            {"sts": {"episode": "run", "sampler": "act1_starter_strong", "neow_fraction": 1.0}},
        ]
        for cfg in configs:
            env = sts_env.VecEnv(1, num_threads=1, seed=1, config=cfg)
            env.alloc_ring(2)
            env.alloc_final_pool()
            env.reset(0)
```

- [ ] **Step 5: 运行测试并提交**

```powershell
.venv\Scripts\python.exe -m unittest discover -s tests -v
git add .gitignore pyproject.toml README.md src scripts tests docs/engine-notes.md
git commit -m "chore: scaffold project and verify sts_env engine"
```

Expected：`test_schema_and_step`、`test_episode_configs_are_accepted` 通过。

---

### Task 2: 环境封装 `env.py`

**Files:**
- Create: `src/ppo_lab/env.py`
- Test: `tests/test_env.py`

**Interfaces:**
- Consumes: `sts_env.VecEnv`, `sts_env` schema.
- Produces:
  - `EnvConfig(num_envs=32, num_threads=None, seed=0, episode="combat", ascension=0, sampler="act1_starter_strong", decision_cap=6000, turn_cap=200)`（frozen dataclass）
  - `ObsBatch(obs: dict[str, np.ndarray], mask: np.ndarray)`（mask bool `[N,256]`）
  - `StepBatch(obs, mask, events, ep_stats, terminated, truncated, bootstrap_ok, final_obs)`
    - `events`/`ep_stats`: `dict[col_name, np.ndarray [N]]`
    - `final_obs`: `dict[table, np.ndarray [N,...]] | None`，只在有有效 truncated final 时非 None
  - `SpireEnv(cfg)` 属性 `schema, action_layout, static_tables, num_envs`；方法 `reset() -> ObsBatch`、`step(actions: np.ndarray) -> StepBatch`、`close()`。

- [ ] **Step 1: 写失败的测试** `tests/test_env.py`

```python
import unittest
import numpy as np
from ppo_lab.env import EnvConfig, SpireEnv, ObsBatch

try:
    import sts_env
except ImportError:
    sts_env = None

def _random_actions(mask, rng):
    return np.asarray([rng.choice(np.flatnonzero(row)) for row in mask], dtype=np.int32)

@unittest.skipIf(sts_env is None, "sts_env not installed")
class TestSpireEnv(unittest.TestCase):
    def test_shapes_and_columns(self):
        env = SpireEnv(EnvConfig(num_envs=2, num_threads=1, seed=1))
        batch = env.reset()
        self.assertEqual(batch.mask.shape, (2, 256))
        self.assertEqual(batch.mask.dtype, bool)
        self.assertTrue(batch.mask.any(axis=1).all())
        for t in ("cards", "cards_b", "hand_dmg", "monsters", "powers", "potions", "relics", "scalars"):
            self.assertIn(t, batch.obs)
        self.assertNotIn("mask", batch.obs)
        rng = np.random.default_rng(0)
        step = env.step(_random_actions(batch.mask, rng))
        for col in ("hp_lost", "victory", "death", "floor_delta", "elite_won", "boss_won", "combat_won"):
            self.assertIn(col, step.events)
        for col in ("win", "hp", "max_hp"):
            self.assertIn(col, step.ep_stats)
        self.assertEqual(step.terminated.shape, (2,))
        self.assertEqual(step.truncated.shape, (2,))
        self.assertEqual(step.bootstrap_ok.shape, (2,))

    def test_truncation_has_bootstrap_observation(self):
        env = SpireEnv(EnvConfig(num_envs=2, num_threads=1, seed=7, decision_cap=5))
        batch = env.reset()
        rng = np.random.default_rng(0)
        seen = False
        for _ in range(40):
            step = env.step(_random_actions(batch.mask, rng))
            if step.truncated.any():
                seen = True
                self.assertTrue(step.bootstrap_ok[step.truncated].any())
                self.assertIsNotNone(step.final_obs)
                self.assertIn("cards", step.final_obs)
                break
            batch = ObsBatch(step.obs, step.mask)
        self.assertTrue(seen)
```

- [ ] **Step 2: 运行确认失败** —— `.venv\Scripts\python.exe -m unittest tests.test_env -v`，Expected：ImportError / FAIL（模块不存在）。

- [ ] **Step 3: 实现 `env.py`**

关键点：
- 构造 `VecEnv(cfg.num_envs, num_threads=cfg.num_threads, seed=cfg.seed, config=...)`；`config = {"decision_cap": cfg.decision_cap, "turn_cap": cfg.turn_cap, "sts": {"sampler": cfg.sampler, "episode": cfg.episode, "ascension": cfg.ascension}}`；`episode=="act"` 时加 `"final_act": False`；`episode=="run"` 时加 `"neow_fraction": 1.0`。
- `alloc_ring(2)`，`alloc_final_pool()`；`reset(out_slot=0)`；`step(actions, out_slot=1-slot)`；读写前复制数组（`np.array(..., copy=True)`），不把 ring 视图交给调用方。
- `obs` 复制 `schema.obs_tables` 中除 `mask` 外的全部表；`mask` 单独转为 bool。
- `events`/`ep_stats`：按 `schema["events"].columns` / `schema["ep_stats"].columns` 的 `name`（跳过空名）从 ring 取 `[:, col.offset]` 并复制，组成字典。
- `terminated`/`truncated`：从 ring 同名数组取并转 bool（复制）。
- truncated final：若 `truncated.any()`，调用 `self._env.gather_final(slots=slice(slot, slot + 1))`；按 `fb.env`/`fb.valid` 把 `fb.obs` 各表（排除 `mask`）填入 `[N,...]` 零数组；`bootstrap_ok = truncated & valid_env_mask`；仅当 `bootstrap_ok.any()` 时返回 `final_obs`，否则 `None`。`final_obs` 的键集合与 `obs` 相同。
- `close()` 释放内部引用（可调用 `self._env.pool_shrink(0)` 等；最小实现置空即可）。

- [ ] **Step 4: 运行测试** —— `.venv\Scripts\python.exe -m unittest tests.test_env -v`，Expected：PASS。

- [ ] **Step 5: 提交**

```powershell
git add src/ppo_lab/env.py tests/test_env.py
git commit -m "feat: add SpireEnv wrapper over sts_env ring and final pool"
```

---

### Task 3: 奖励 `reward.py`

**Files:**
- Create: `src/ppo_lab/reward.py`
- Test: `tests/test_reward.py`

**Interfaces:**
- `RewardConfig(mode="combat", win_reward=1.0, death_penalty=1.0, hp_coef=0.1, floor_reward=0.01, elite_reward=0.02, boss_reward=0.1)`（frozen dataclass；`mode: str`）
- `compute_reward(events: Mapping[str, np.ndarray], ep_stats: Mapping[str, np.ndarray], done: np.ndarray, cfg: RewardConfig) -> np.ndarray`（float32 `[N]`）

- [ ] **Step 1: 写测试** `tests/test_reward.py`

```python
import unittest
import numpy as np
from ppo_lab.reward import RewardConfig, compute_reward

def _events(n=1, **over):
    keys = ("hp_lost", "victory", "death", "floor_delta", "elite_won", "boss_won", "combat_won")
    d = {k: np.zeros(n, dtype=np.float32) for k in keys}
    d.update({k: np.asarray(v, dtype=np.float32) for k, v in over.items()})
    return d

def _stats(n=1, **over):
    d = {"win": np.zeros(n, dtype=np.float32), "hp": np.zeros(n, dtype=np.float32),
         "max_hp": np.full(n, 80.0, dtype=np.float32)}
    d.update({k: np.asarray(v, dtype=np.float32) for k, v in over.items()})
    return d

class TestReward(unittest.TestCase):
    def test_combat_win_and_death(self):
        cfg = RewardConfig(mode="combat")
        win = compute_reward(_events(), _stats(win=[1], hp=[60]), np.array([True]), cfg)
        self.assertAlmostEqual(float(win[0]), 1.075, places=6)
        lose = compute_reward(_events(death=[1]), _stats(win=[0], hp=[0]), np.array([True]), cfg)
        self.assertAlmostEqual(float(lose[0]), -1.0, places=6)

    def test_combat_nondone_zero(self):
        r = compute_reward(_events(), _stats(win=[1], hp=[60]), np.array([False]), RewardConfig())
        self.assertEqual(float(r[0]), 0.0)

    def test_run_shaping_and_hp_bonus(self):
        cfg = RewardConfig(mode="run", death_penalty=0.1)
        r = compute_reward(_events(floor_delta=[1]), _stats(), np.array([False]), cfg)
        self.assertAlmostEqual(float(r[0]), 0.01, places=6)
        r = compute_reward(_events(boss_won=[1], victory=[1]), _stats(hp=[40]), np.array([True]), cfg)
        self.assertAlmostEqual(float(r[0]), 1.15, places=6)

    def test_missing_column_raises(self):
        with self.assertRaises(KeyError):
            compute_reward({}, {}, np.array([True]), RewardConfig())
```

- [ ] **Step 2: 运行确认失败**
- [ ] **Step 3: 实现 `reward.py`**
  - `combat`: 只在 done 步给 `win_reward*ep_stats["win"] - death_penalty*events["death"] + hp_coef*ep_stats["hp"]/max(ep_stats["max_hp"],1)`；非 done 为 0。
  - `run`: 每步 `floor_reward*events["floor_delta"] + elite_reward*events["elite_won"] + boss_reward*events["boss_won"] + win_reward*events["victory"] - death_penalty*events["death"]`；done 时再加 `hp_coef*ep_stats["hp"]/max(ep_stats["max_hp"],1)`。
  - 其他 mode 抛 `ValueError`；任何需要的列缺失抛 `KeyError`（包含列名）。
- [ ] **Step 4: 运行测试** —— Expected PASS。
- [ ] **Step 5: 提交** —— `git add src/ppo_lab/reward.py tests/test_reward.py; git commit -m "feat: add combat/run reward shaping"`

---

### Task 4: 观测特征化 `featurize.py`

**Files:**
- Create: `src/ppo_lab/featurize.py`
- Test: `tests/test_featurize.py`

**Interfaces:**
- `COMBAT_TABLES = ("scalars", "cards", "cards_b", "hand_dmg", "monsters", "powers", "potions", "options", "relics")`
- `ACT_TABLES = COMBAT_TABLES + ("map", "paths", "bags")`
- `FeatureSpec(tables: tuple[str, ...] = COMBAT_TABLES)`
- `ActionSpec(src_token: np.ndarray, tgt_token: np.ndarray, verb: np.ndarray)`（都是 int64 `[256]`，无源/无目标为 -1）
- `TableFeatureSpec(name: str, rows: int, id_columns: tuple[Column, ...], num_columns: tuple[Column, ...])`
- `TokenBatch = dict[str, dict[str, torch.Tensor]]`；每张表 `"ids": int64 [B,R,K]`、`"nums": float32 [B,R,F]`、`"valid": bool [B,R]`
- `Featurizer(schema, action_layout, spec=FeatureSpec())`：属性 `tables: tuple[TableFeatureSpec,...]`、`action_spec: ActionSpec`、`offsets: dict[str,int]`（CLS 占 token 0，表内行偏移）、`n_tokens`；方法 `encode(obs) -> TokenBatch`
- `cat_token_batches(parts) -> TokenBatch`、`index_token_batch(batch, index) -> TokenBatch`、`to_device(batch, device) -> TokenBatch`、`normalize_numeric(x) -> np.ndarray`

- [ ] **Step 1: 写测试** `tests/test_featurize.py`

```python
import unittest
import numpy as np
import torch
from ppo_lab.env import EnvConfig, SpireEnv
from ppo_lab.featurize import (
    COMBAT_TABLES, FeatureSpec, Featurizer, cat_token_batches, index_token_batch, normalize_numeric,
)

try:
    import sts_env
except ImportError:
    sts_env = None

@unittest.skipIf(sts_env is None, "sts_env not installed")
class TestFeaturizer(unittest.TestCase):
    def setUp(self):
        self.env = SpireEnv(EnvConfig(num_envs=2, num_threads=1, seed=1))
        self.batch = self.env.reset()
        self.f = Featurizer(self.env.schema, self.env.action_layout, FeatureSpec(COMBAT_TABLES))

    def test_encode_shapes(self):
        out = self.f.encode(self.batch.obs)
        self.assertEqual(set(out), set(COMBAT_TABLES))
        cards = out["cards"]
        self.assertEqual(tuple(cards["ids"].shape[:2]), (2, 96))
        self.assertEqual(cards["ids"].dtype, torch.long)
        self.assertEqual(cards["nums"].dtype, torch.float32)
        self.assertEqual(cards["valid"].dtype, torch.bool)
        self.assertEqual(self.f.n_tokens, 1 + sum(s.rows for s in self.f.tables))

    def test_action_spec_mapping(self):
        a, off = self.f.action_spec, self.f.offsets
        self.assertEqual(int(a.src_token[0]), -1)
        play = 1 + 7 * 3 + (2 + 1)        # PLAY hand 3 -> target 2
        self.assertEqual(int(a.src_token[play]), off["cards"] + 3)
        self.assertEqual(int(a.tgt_token[play]), off["monsters"] + 2)
        potion = 71 + 7 * 1 + (0 + 1)     # USE_POTION slot 1 -> target 0
        self.assertEqual(int(a.src_token[potion]), off["potions"] + 1)
        self.assertEqual(int(a.tgt_token[potion]), off["monsters"] + 0)
        self.assertEqual(int(a.src_token[111 + 5]), off["cards"] + 5)    # SELECT_CARD row 5
        self.assertEqual(int(a.src_token[207 + 4]), off["options"] + 4)  # CHOOSE_OPTION row 4

    def test_missing_table_raises(self):
        obs = dict(self.batch.obs)
        del obs["monsters"]
        with self.assertRaises(KeyError):
            self.f.encode(obs)

    def test_companion_validity_and_scaling(self):
        out = self.f.encode(self.batch.obs)
        np.testing.assert_array_equal(out["cards"]["valid"].numpy(), out["cards_b"]["valid"].numpy())
        scaled = normalize_numeric(np.array([-3.0, 0.0, 3.0], dtype=np.float32))
        np.testing.assert_allclose(scaled, [-np.log1p(3.0), 0.0, np.log1p(3.0)], rtol=1e-6)

    def test_cat_and_index(self):
        out = self.f.encode(self.batch.obs)
        c = cat_token_batches([out, out])
        self.assertEqual(c["cards"]["ids"].shape[0], 4)
        i = index_token_batch(out, torch.tensor([1, 0]))
        self.assertEqual(i["cards"]["ids"].shape[0], 2)
```

- [ ] **Step 2: 运行确认失败**
- [ ] **Step 3: 实现 `featurize.py`**
  - 表规格：`rows = 1 if len(table.shape) == 1 else table.shape[0]`；按列 `kind` 分类：`id`/`enum` → `id_columns`；`int`/`bool`/`bits` → `num_columns`；`reserved` 跳过。`id`/`enum` 的嵌入大小用 `col.size`（缺则报错）。按 `spec.tables` 顺序计算 `offsets`（从 1 开始；token 0 为 CLS）。
  - 有效性规则（按表名；未知表名抛 `ValueError`）：`cards: card_id != 0`；`cards_b` 与 `hand_dmg`（行 0..9）沿用 `cards` 的有效行；`monsters: monster_id != 0`；`powers: power_id != 0`；`potions: potion_id != 0`；`relics: relic_id != 0`；`options: kind != 0`；`map: (symbol != 0) | (edges != 0) | (dyn != 0)`；`paths: exists != 0`；`bags: p != 0`；`scalars` 恒 True。
  - `encode`：先校验所有 spec 表都在 `obs` 中且形状首维为 B；缺失抛 `KeyError`（含缺失表名）；按表取 `ids`（`[..., col.offset]`）、`nums`（`normalize_numeric` 后 float32）、`valid`（按规则）。返回 `TokenBatch`（CPU torch tensor）。
  - `action_spec`：`src_table` 码映射 `("", "cards", "potions", "options")`；`verb` 直接复制；`src_token = offsets[src_table] + src_row`（若表已编码且行在范围内，否则 -1）；`tgt_token = offsets["monsters"] + tgt_row`（若 tgt_row ≥ 0 且 `monsters` 已编码且行在范围内，否则 -1）。
  - `normalize_numeric(x) = np.sign(x) * np.log1p(np.abs(x))`，float32。
  - `cat_token_batches` 对每表每键 `torch.cat(..., dim=0)`；`index_token_batch` 用 `tensor.index_select(0, index)`；`to_device` 递归 `.to(device)`。
- [ ] **Step 4: 运行测试** —— Expected PASS。
- [ ] **Step 5: 提交** —— `git add src/ppo_lab/featurize.py tests/test_featurize.py; git commit -m "feat: schema-driven observation featurizer"`

---

### Task 5: 模型 `model.py`

**Files:**
- Create: `src/ppo_lab/model.py`
- Test: `tests/test_model.py`

**Interfaces:**
- `ModelConfig(d_model=128, n_layers=2, n_heads=4, ff=256, dropout=0.0, id_embed=32, num_hidden=64, verb_embed=32, head_hidden=128)`（frozen dataclass）
- `PolicyValue(featurizer: Featurizer, cfg: ModelConfig = ModelConfig())`；`forward(batch: TokenBatch, action_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]`，返回已 mask 的 logits `[B,256]`（非法为 `-inf`）与 values `[B]`。

- [ ] **Step 1: 写测试** `tests/test_model.py`

```python
import unittest
import torch
from ppo_lab.env import EnvConfig, SpireEnv
from ppo_lab.featurize import COMBAT_TABLES, FeatureSpec, Featurizer
from ppo_lab.model import ModelConfig, PolicyValue

try:
    import sts_env
except ImportError:
    sts_env = None

@unittest.skipIf(sts_env is None, "sts_env not installed")
class TestModel(unittest.TestCase):
    def test_forward_backward(self):
        env = SpireEnv(EnvConfig(num_envs=2, num_threads=1, seed=1))
        batch = env.reset()
        f = Featurizer(env.schema, env.action_layout, FeatureSpec(COMBAT_TABLES))
        model = PolicyValue(f, ModelConfig())
        feats = f.encode(batch.obs)
        mask = torch.from_numpy(batch.mask)
        logits, values = model(feats, mask)
        self.assertEqual(tuple(logits.shape), (2, 256))
        self.assertEqual(tuple(values.shape), (2,))
        self.assertTrue(torch.isneginf(logits[~mask]).all())
        self.assertTrue(torch.isfinite(logits[mask]).all())
        values.square().mean().backward()
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        self.assertTrue(grads)
        self.assertTrue(all(torch.isfinite(g).all() for g in grads))
```

- [ ] **Step 2: 运行确认失败**
- [ ] **Step 3: 实现 `model.py`**
  - 每张表一个 encoder：每 id 列一个 `nn.Embedding(size, id_embed)`；数值列若存在过 `Linear(F, num_hidden)+ReLU`；拼接后 `Linear(in, d_model)`；加一张表一个可学习 `table_embedding(n_tables, d_model)`；无效行清零。
  - `nn.Parameter` CLS `[1,1,d_model]` 放序列首位；`nn.TransformerEncoder(nn.TransformerEncoderLayer(d_model, n_heads, ff, dropout, activation="relu", norm_first=True, batch_first=True), n_layers, enable_nested_tensor=False)`；`src_key_padding_mask=~valid`（CLS 始终有效）。
  - 动作头：把 `featurizer.action_spec` 的 `src_token/tgt_token/verb` 注册为 buffer；`h_src/h_tgt` 按索引 gather（-1 → 零向量，gather 时 clamp 到 0 并乘存在 mask）；动作输入 `[h_cls, h_src, h_tgt, verb_emb]` → `Linear(3*d_model+verb_embed, head_hidden)` → ReLU → `Linear(head_hidden,1)`；`verb_emb = nn.Embedding(9, verb_embed)`。
  - 值头：`Linear(d_model, head_hidden) → ReLU → Linear(head_hidden,1)`，取 CLS 输出。
  - forward 末尾：`logits = logits.masked_fill(~action_mask.bool(), float("-inf"))`；values squeeze 成 `[B]`。
- [ ] **Step 4: 运行测试** —— Expected PASS。
- [ ] **Step 5: 提交** —— `git add src/ppo_lab/model.py tests/test_model.py; git commit -m "feat: entity transformer with pointer action head"`

---

### Task 6: masked 分布与 GAE（`ppo.py` 数学部分）

**Files:**
- Create: `src/ppo_lab/ppo.py`
- Test: `tests/test_ppo_math.py`

**Interfaces:**
- `PPOConfig(gamma=0.99, lam=0.95, clip=0.2, epochs=4, minibatch_size=2048, lr=3e-4, entropy_coef=0.01, value_coef=0.5, max_grad_norm=0.5, max_kl=0.05)`（frozen dataclass）
- `masked_distribution(logits, mask) -> torch.distributions.Categorical`
- `sample_actions(logits, mask) -> tuple[Tensor, Tensor]`（actions, log_probs）
- `greedy_actions(logits, mask) -> Tensor`
- `masked_entropy(logits, mask) -> Tensor [B]`
- `compute_gae(rewards, values, dones, bootstrap, last_value, gamma, lam) -> tuple[np.ndarray, np.ndarray]`

- [ ] **Step 1: 写测试** `tests/test_ppo_math.py`

```python
import unittest
import numpy as np
import torch
from ppo_lab.ppo import (
    masked_distribution, sample_actions, greedy_actions, masked_entropy, compute_gae,
)

class TestMasked(unittest.TestCase):
    def test_illegal_zero_probability(self):
        logits = torch.zeros(2, 4)
        mask = torch.tensor([[True, False, True, False], [False, True, False, True]])
        dist = masked_distribution(logits, mask)
        probs = dist.probs
        self.assertTrue(torch.allclose(probs.sum(-1), torch.ones(2)))
        self.assertTrue((probs[~mask] == 0).all())
        self.assertTrue(torch.allclose(probs, torch.full_like(probs, 0.5)))
        self.assertTrue(torch.allclose(masked_entropy(logits, mask), torch.full((2,), np.log(2.0))))

    def test_no_legal_raises(self):
        with self.assertRaises(ValueError):
            masked_distribution(torch.zeros(1, 4), torch.zeros(1, 4, dtype=torch.bool))

    def test_sample_and_greedy_legal(self):
        torch.manual_seed(0)
        logits = torch.tensor([[5.0, 1.0, -3.0, 0.0]] * 10)
        mask = torch.tensor([[True, True, True, False]] * 10)
        actions, logp = sample_actions(logits, mask)
        self.assertTrue(mask.gather(1, actions[:, None]).all())
        self.assertEqual(greedy_actions(logits, mask).unique().tolist(), [0])
        self.assertTrue(torch.isfinite(logp).all())

class TestGAE(unittest.TestCase):
    def test_terminal_and_truncated(self):
        r = np.array([[1.0], [2.0]], dtype=np.float32)
        v = np.array([[0.5], [0.3]], dtype=np.float32)
        dones = np.array([[False], [True]])
        last = np.array([0.2], dtype=np.float32)
        adv, ret = compute_gae(r, v, dones, np.zeros((2, 1), np.float32), last, 0.9, 0.5)
        self.assertAlmostEqual(float(adv[1, 0]), 1.7, places=5)
        self.assertAlmostEqual(float(adv[0, 0]), 1.535, places=5)
        np.testing.assert_allclose(ret, adv + v)
        adv2, _ = compute_gae(r, v, dones, np.array([[0.0], [0.7]], np.float32), last, 0.9, 0.5)
        self.assertAlmostEqual(float(adv2[1, 0]), 2.0 + 0.9 * 0.7 - 0.3, places=5)

    def test_last_value_bootstrap(self):
        r = np.zeros((1, 1), np.float32)
        v = np.zeros((1, 1), np.float32)
        adv, _ = compute_gae(r, v, np.array([[False]]), np.zeros((1, 1), np.float32),
                             np.array([1.0], np.float32), 0.5, 1.0)
        self.assertAlmostEqual(float(adv[0, 0]), 0.5, places=6)
```

- [ ] **Step 2: 运行确认失败**
- [ ] **Step 3: 实现**
  - `masked_distribution`: 校验 logits/mask 形状与面（float/bool），若任一行 `mask.sum(-1)==0` 抛 `ValueError("no legal action ...")`；`logits = logits.masked_fill(~mask, -inf)`；`probs = softmax(logits, -1)`；返回 `torch.distributions.Categorical(probs=probs)`。
  - `sample_actions`: 取 `dist.sample()` 与 `dist.log_prob(a)`；`greedy_actions`: 在合法 logits 上 argmax（用 `masked_fill(~mask, -inf).argmax(-1)`）。
  - `masked_entropy`: 用 masked logits 算 `log_probs = log_softmax`，`probs = exp(log_probs)`；`entropy = -(probs * log_probs).masked_fill(~mask, 0).sum(-1)`。
  - `compute_gae`: 校验 `[T,N]`/`[N]`；`next_values[t] = bootstrap[t]` if done else (`values[t+1]` or `last_value` at T-1)；`delta = rewards[t] + gamma*next_values - values[t]`；`gae = delta + gamma*lam*(~dones[t])*gae_next`；`returns = advantages + values`；返回 float32。
- [ ] **Step 4: 运行测试** —— Expected PASS。
- [ ] **Step 5: 提交** —— `git add src/ppo_lab/ppo.py tests/test_ppo_math.py; git commit -m "feat: masked categorical and GAE math"`

---

### Task 7: PPO 更新（`ppo.py` 的 `Rollout` / `PPOTrainer`）

**Files:**
- Modify: `src/ppo_lab/ppo.py`
- Test: `tests/test_ppo_update.py`

**Interfaces:**
- `Rollout(features: TokenBatch, masks: Tensor [B,256] bool, actions: Tensor [B] long, log_probs: Tensor [B], values: Tensor [B], advantages: Tensor [B], returns: Tensor [B])`（dataclass）
- `PPOTrainer(model: PolicyValue, optimizer: torch.optim.Optimizer, cfg: PPOConfig)`；方法 `update(rollout: Rollout, device: torch.device) -> dict[str, float]`，返回键至少 `policy_loss, value_loss, entropy, approx_kl, clip_frac, explained_variance, epochs_run`。

- [ ] **Step 1: 写测试** `tests/test_ppo_update.py`

```python
import unittest
import numpy as np
import torch
from ppo_lab.env import EnvConfig, SpireEnv
from ppo_lab.featurize import COMBAT_TABLES, FeatureSpec, Featurizer
from ppo_lab.model import ModelConfig, PolicyValue
from ppo_lab.ppo import PPOConfig, PPOTrainer, Rollout, masked_distribution

try:
    import sts_env
except ImportError:
    sts_env = None

@unittest.skipIf(sts_env is None, "sts_env not installed")
class TestPPOUpdate(unittest.TestCase):
    def test_update_changes_weights(self):
        env = SpireEnv(EnvConfig(num_envs=2, num_threads=1, seed=1))
        batch = env.reset()
        f = Featurizer(env.schema, env.action_layout, FeatureSpec(COMBAT_TABLES))
        model = PolicyValue(f, ModelConfig())
        opt = torch.optim.Adam(model.parameters(), lr=3e-4)
        feats = f.encode(batch.obs)
        mask = torch.from_numpy(batch.mask)
        with torch.no_grad():
            logits, values = model(feats, mask)
            dist = masked_distribution(logits, mask)
            actions = dist.sample()
            logp = dist.log_prob(actions)
        reps = 4
        feats4 = {t: {k: torch.cat([feats[t][k]] * reps, 0) for k in feats[t]} for t in feats}
        B = 2 * reps
        rep = lambda t: torch.cat([t] * reps, 0)
        rollout = Rollout(
            features=feats4, masks=rep(mask), actions=rep(actions),
            log_probs=rep(logp), values=rep(values),
            advantages=torch.linspace(-1.0, 1.0, B), returns=rep(values) + 0.5,
        )
        before = [p.detach().clone() for p in model.parameters()]
        trainer = PPOTrainer(model, opt, PPOConfig(epochs=1, minibatch_size=4))
        metrics = trainer.update(rollout, torch.device("cpu"))
        for k in ("policy_loss", "value_loss", "entropy", "approx_kl", "clip_frac",
                  "explained_variance", "epochs_run"):
            self.assertIn(k, metrics)
            self.assertTrue(np.isfinite(metrics[k]))
        self.assertTrue(any(not torch.equal(a, p.detach()) for a, p in zip(before, model.parameters())))
```

- [ ] **Step 2: 运行确认失败**
- [ ] **Step 3: 实现 `PPOTrainer.update`**
  - 每次 update：`N = actions.shape[0]`；`perm = torch.randperm(N)`；按 `minibatch_size` 切块；`idx` 索引 features（`index_token_batch`）、masks/actions/log_probs/values/advantages/returns；把每个张量搬到 `device`。
  - 前向：`logits, values = model(features, masks)`；`log_probs_all = logits.log_softmax(-1)`（非法为 -inf，需用 mask 防 NaN：先 `torch.where(mask, log_probs_all, 0)` 再 gather）；`logp = log_probs_all.gather(1, actions[:,None]).squeeze(1)`（非法动作不会出现；仍可安全用 `-inf`）。
  - 优势按 minibatch 标准化：`(adv - adv.mean()) / (adv.std() + 1e-8)`。
  - `ratio = (logp - old_logp).exp()`；policy loss `-torch.min(ratio*adv, clamp(ratio, 1-cfg.clip, 1+cfg.clip)*adv).mean()`；value loss `0.5*((values - returns)**2).mean()`；entropy `masked_entropy(logits, masks).mean()`；总 loss = policy + `value_coef`*value - `entropy_coef`*entropy。
  - `approx_kl = ((ratio - 1) - torch.log(ratio)).mean()`；`clip_frac = ((ratio - 1).abs() > cfg.clip).float().mean()`；`explained_variance = 1 - var(returns - values_old)/var(returns_old)`（用 rollout 的旧 values/returns，float32，clamp 到有限；var≈0 时返回 0）。
  - 梯度：`optimizer.zero_grad()`；`loss.backward()`；`torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)`；`optimizer.step()`。
  - 若 `cfg.max_kl is not None` 且某 epoch 的平均 approx_kl > cfg.max_kl，则停止后续 epoch；记录 `epochs_run`。
  - metrics 返回 Python float。
- [ ] **Step 4: 运行测试** —— Expected PASS。
- [ ] **Step 5: 提交** —— `git add src/ppo_lab/ppo.py tests/test_ppo_update.py; git commit -m "feat: PPO rollout update"`

---

### Task 8: 配置工厂 + 评估 + 随机基线（M0 验收）

**Files:**
- Create: `src/ppo_lab/config.py`, `src/ppo_lab/evaluate.py`
- Create (soak): `scripts/soak.py`
- Test: `tests/test_evaluate.py`

**Interfaces:**
- `TrainConfig`（dataclass，字段）：
  - `run_name="run", run_dir="runs", seed=0, device="auto", num_envs=32, num_threads=None, rollout_steps=128, updates=100, minibatch_size=2048, epochs=4, lr=3e-4, gamma=0.99, lam=0.95, clip=0.2, entropy_coef=0.01, value_coef=0.5, max_grad_norm=0.5, max_kl=0.05, episode="combat", sampler="act1_starter_strong", ascension=10, decision_cap=6000, turn_cap=200, eval_every=0, eval_episodes=100, eval_envs=8, eval_seed=900001, save_every=0, init_from=""`
- `make_env_config(cfg, seed=None, num_envs=None) -> EnvConfig`
- `make_feature_spec(cfg) -> FeatureSpec`（combat→COMBAT_TABLES，否则 ACT_TABLES）
- `make_reward_config(cfg) -> RewardConfig`（combat→mode combat, death_penalty=1.0；否则 mode run, death_penalty=0.1）
- `make_model(cfg, featurizer) -> PolicyValue`
- `wilson_interval(wins: int, n: int, z: float = 1.96) -> tuple[float, float]`
- `evaluate_model(model, featurizer, env_cfg: EnvConfig, episodes: int, device: torch.device) -> dict`
- `evaluate_random(env_cfg: EnvConfig, episodes: int) -> dict`
- 结果 dict 至少含 `n, wins, win_rate, wilson_low, wilson_high, mean_steps`。
- CLI：`python -m ppo_lab.evaluate --random --episode combat --sampler act1_starter_strong --ascension 10 --episodes 200 --seed 900001 --num-envs 16 --out eval/x.json`；或 `--checkpoint runs/x/checkpoint.pt --episodes 100 --seed 900002 --num-envs 8 --out eval/y.json`。

- [ ] **Step 1: 写测试** `tests/test_evaluate.py`

```python
import json
import tempfile
import unittest
from pathlib import Path
from ppo_lab.evaluate import main, wilson_interval
from ppo_lab.env import EnvConfig
from ppo_lab.evaluate import evaluate_random

try:
    import sts_env
except ImportError:
    sts_env = None

class TestWilson(unittest.TestCase):
    def test_known(self):
        lo, hi = wilson_interval(0, 10)
        self.assertEqual(lo, 0.0)
        self.assertAlmostEqual(hi, 0.2775, places=3)
        lo, hi = wilson_interval(10, 10)
        self.assertAlmostEqual(lo, 0.7225, places=3)
        self.assertEqual(hi, 1.0)
        with self.assertRaises(ValueError):
            wilson_interval(0, 0)

@unittest.skipIf(sts_env is None, "sts_env not installed")
class TestEvaluate(unittest.TestCase):
    def test_random_eval(self):
        cfg = EnvConfig(num_envs=4, num_threads=1, seed=900001, episode="combat",
                        sampler="act1_starter_strong", ascension=10)
        result = evaluate_random(cfg, episodes=8)
        self.assertGreaterEqual(result["n"], 8)
        self.assertTrue(0.0 <= result["win_rate"] <= 1.0)
        for k in ("wins", "wilson_low", "wilson_high", "mean_steps"):
            self.assertIn(k, result)

    def test_random_cli_writes_out(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "eval.json"
            main(["--random", "--episode", "combat", "--sampler", "act1_starter_strong",
                  "--ascension", "10", "--episodes", "4", "--seed", "900001",
                  "--num-envs", "2", "--out", str(out)])
            data = json.loads(out.read_text(encoding="utf-8"))
            self.assertIn("win_rate", data)
```

- [ ] **Step 2: 运行确认失败**
- [ ] **Step 3: 实现 `config.py` 与 `evaluate.py`**
  - `wilson_interval` 用标准 Wilson 公式（clamp 到 [0,1]；n≤0 抛 ValueError）。
  - `evaluate_model`：先 `model.to(device)`、`SpireEnv(env_cfg)`、reset；循环贪心（`model.eval()` + `torch.no_grad()`，特征编码 + `greedy_actions`），跟踪每个 env 的步数；在 done 时 `wins += int(ep_stats["win"][i])`、累计 steps、重置该 env 步数；直到累计完成 episode ≥ `episodes`；若单个 env 累计步数超过安全上限（例如 2,000,000 决策）抛 `RuntimeError`；结束后返回 dict（含实际 n、wins、win_rate=wins/n、Wilson 区间、mean_steps、`episodes` 等）。
  - `evaluate_random`：同样的循环，动作用 `np.random.default_rng(env_cfg.seed)` 在 `obs.mask` 每行合法索引中均匀选；不依赖模型。
  - CLI：`--random` 模式用命令行参数构造 `EnvConfig`；`--checkpoint` 模式 `torch.load(path, map_location="cpu", weights_only=False)`，用 `ckpt["config"]` 重建 `TrainConfig`，用 `make_feature_spec`、`Featurizer(schema, env.action_layout, spec)`、`make_model`、`model.load_state_dict(ckpt["model"])`，评估时覆盖 seed/episodes/num_envs（由参数给出）；写出 JSON（结果 + 关键配置 + checkpoint 路径）；`main(argv=None) -> int` 返回 0。
  - `evaluate_model` 前后恢复 `model.training`；评估在 `torch.no_grad()` 下。
- [ ] **Step 4: 运行测试** —— Expected PASS。
- [ ] **Step 5: 跑 M0 随机基线并记录**

```powershell
.venv\Scripts\python.exe -m ppo_lab.evaluate --random --episode combat --sampler act1_starter_strong --ascension 10 --episodes 200 --seed 900001 --num-envs 16 --out eval/dev_random_combat.json
.venv\Scripts\python.exe -m ppo_lab.evaluate --random --episode combat --sampler act1_starter_strong --ascension 10 --episodes 200 --seed 900002 --num-envs 16 --out eval/blind_random_combat.json
```

把两条基线（win_rate + Wilson + mean_steps，命令与种子）写入 `docs/experiments.md` 的 M0 小节。

- [ ] **Step 5b: 环境 soak（M0 验收）**：写 `scripts/soak.py`：用 `SpireEnv(EnvConfig(num_envs=8, num_threads=2, seed=123))` 和随机合法动作连续跑 10000 步，打印完成 episode 数与 `engine_errors`，当 `engine_errors != 0` 时退出码非 0。运行 `.venv\Scripts\python.exe scripts\soak.py`，把结果（0 engine errors）记入 `docs/experiments.md` M0 小节。

- [ ] **Step 6: 提交**

```powershell
git add src/ppo_lab/config.py src/ppo_lab/evaluate.py scripts/soak.py tests/test_evaluate.py docs/experiments.md eval
git commit -m "feat: config factories, evaluation and M0 random baseline"
```

---

### Task 9: 训练循环、日志与 checkpoint（`train.py`）

**Files:**
- Create: `src/ppo_lab/train.py`
- Test: `tests/test_train.py`

**Interfaces:**
- `save_checkpoint(path: Path, model, optimizer, cfg: TrainConfig, update: int) -> None`，保存 dict `{"model": state_dict, "optimizer": state_dict, "config": asdict(cfg), "update": update}`。
- `load_checkpoint(path: Path) -> dict`
- `train(cfg: TrainConfig) -> dict`：返回最后一条训练 metrics（含 update 等）。
- CLI：`python -m ppo_lab.train --run-name ... --episode ... --updates ...` 等；**每个 TrainConfig 字段都作为 `--kebab-case` 参数暴露**，不传用默认值。

- [ ] **Step 1: 写测试** `tests/test_train.py`

```python
import json
import tempfile
import unittest
from pathlib import Path
import torch
from ppo_lab.config import TrainConfig
from ppo_lab.train import load_checkpoint, train

try:
    import sts_env
except ImportError:
    sts_env = None

@unittest.skipIf(sts_env is None, "sts_env not installed")
class TestTrainSmoke(unittest.TestCase):
    def test_one_update_and_checkpoint(self):
        with tempfile.TemporaryDirectory() as d:
            cfg = TrainConfig(
                run_name="smoke", run_dir=d, seed=0, device="cpu", num_envs=2,
                rollout_steps=8, updates=1, minibatch_size=8, epochs=1, lr=3e-4,
                episode="combat", sampler="act1_starter_strong", ascension=10,
                eval_every=0, save_every=0,
            )
            metrics = train(cfg)
            run_dir = Path(d) / "smoke"
            self.assertTrue((run_dir / "config.json").is_file())
            self.assertTrue((run_dir / "metrics.jsonl").is_file())
            ckpt_path = run_dir / "checkpoint.pt"
            self.assertTrue(ckpt_path.is_file())
            ckpt = load_checkpoint(ckpt_path)
            for k in ("model", "optimizer", "config", "update"):
                self.assertIn(k, ckpt)
            lines = (run_dir / "metrics.jsonl").read_text(encoding="utf-8").strip().splitlines()
            record = json.loads(lines[-1])
            for k in ("update", "policy_loss", "value_loss", "approx_kl", "clip_frac", "entropy"):
                self.assertIn(k, record)
            self.assertEqual(metrics["update"], 1)
```

- [ ] **Step 2: 运行确认失败**
- [ ] **Step 3: 实现 `train.py`**
  - `train(cfg)`：
    - `torch.manual_seed(cfg.seed)`；device = cuda if `cfg.device=="auto"` and available else cfg.device/cpu；建 `SpireEnv(make_env_config(cfg, num_envs=cfg.num_envs, seed=cfg.seed))`、`Featurizer(env.schema, env.action_layout, make_feature_spec(cfg))`、`model = make_model(cfg, featurizer).to(device)`、`torch.optim.Adam(model.parameters(), lr=cfg.lr)`；若 `cfg.init_from` 非空：`ckpt = load_checkpoint(Path(cfg.init_from))`，`model.load_state_dict(ckpt["model"])`（权重形状不匹配就让 `load_state_dict` 抛错）。
    - 建 run_dir，写 `config.json`（`asdict(cfg)`）。
    - 采样循环：`obs = env.reset()`；每个 update 收集 `rollout_steps` 步：
      - 编码 `feats = featurizer.encode(obs.obs)`；搬 `feats` 和 `obs.mask` 到 device；`model.eval()`；`with torch.no_grad(): logits, values = model(feats_dev, mask_dev); dist = masked_distribution(...); actions = dist.sample(); logp = dist.log_prob(actions)`；把 `actions/logp/values` 转 CPU 保存。
      - `step = env.step(actions.cpu().numpy().astype(np.int32))`；`done = step.terminated | step.truncated`；`rewards = compute_reward(step.events, step.ep_stats, done, reward_cfg)`；bootstrap 值数组 `bootstrap = zeros(N)`：若 `step.bootstrap_ok.any()`，用 `featurizer.encode(step.final_obs)`，搬到 device，`with torch.no_grad(): _, fv = model(feats, torch.ones_like(mask_dev, dtype=torch.bool))`，`bootstrap[step.bootstrap_ok.cpu().numpy()] = fv.cpu()[...]`；把 features（CPU）/mask/actions/logp/values/rewards/done/bootstrap 追加进列表；统计 done 的 episode 数、win 数与步数（用 `ep_stats["win"]`、`ep_stats["decisions"]` 或自记步数，任一实现都写入 metrics；推荐每 env 计数）。
      - `obs = ObsBatch(step.obs, step.mask)`。
    - 循环结束后：用当前 `obs` 编码求 `last_values`（对 last step 未 done 的 env 用于 GAE；直接对全部 env 求值和 `compute_gae` 用；`last_values` 在 done 处被忽略）。
    - 将 T 步的特征/动作等按 `torch.cat(..., dim=0)` 合并（顺序：每个 step 内 N 个 env）；`advantages, returns = compute_gae(rewards_TN, values_TN, done_TN, bootstrap_TN, last_values, cfg.gamma, cfg.lam)`；转为 tensor 后 reshape(-1)；建 `Rollout`；`PPOTrainer(model, optimizer, PPOConfig(...))` 调 `update`，记录 metrics。
    - 日志：每条 update 追加到 `run_dir/metrics.jsonl`，包含 `update, samples, train_episodes, train_win_rate, ...update_metrics`；`train_win_rate` 用最近完成 episode 的窗口（例如 deque maxlen 1000）。
    - eval：若 `cfg.eval_every > 0 and (update+1) % cfg.eval_every == 0`：构造 `make_env_config(cfg, seed=cfg.eval_seed, num_envs=cfg.eval_envs)`，调 `evaluate_model(model, featurizer, eval_env_cfg, cfg.eval_episodes, device)`，追加到 `run_dir/eval.jsonl`（含 update + result）。
    - checkpoint：`save_every>0 and update % save_every == 0` 存 `checkpoint_u%04d.pt` 和 `checkpoint.pt`；最后总存一次 `checkpoint.pt`。
    - 返回最后 metrics（包含 update 计数从 1 开始；测试期望 `metrics["update"] == 1`）。
  - 注意：采样和 eval 用 `model.eval()`，训练 update 用 `model.train()`（PPOTrainer.update 内部设 `model.train()`；eval 恢复状态由 evaluate_model 处理）。
  - `save/load` 用 `torch.save` / `torch.load(..., weights_only=False)`。
  - CLI `main(argv=None)`：用 `dataclasses.fields(TrainConfig)` 动态生成参数（字段名 `_`→`-`）；类型转换根据字段默认值类型（bool/int/float/str；`num_threads` 默认 None 用 int；空字符串选项）。解析后 `train(BuildConfig(...))`。
- [ ] **Step 4: 运行测试** —— Expected PASS（CPU 只跑 1 update）。
- [ ] **Step 5: 提交** —— `git add src/ppo_lab/train.py tests/test_train.py; git commit -m "feat: PPO training loop with logging and checkpoints"`

---

### Task 10: M1 战斗训练与报告

**Files:**
- Modify: `docs/experiments.md`
- Outputs（不提交）：`runs/m1-combat/`、`eval/*.json`

- [ ] **Step 1: 确认 M0 基线已记录**（`eval/dev_random_combat.json` 与 blind 基线）。
- [ ] **Step 2: 运行 M1 训练**（预算内，先 200 updates；看吞吐可调整 `num_envs`/`rollout_steps`，记录实际命令）

```powershell
.venv\Scripts\python.exe -m ppo_lab.train --run-name m1-combat --episode combat --sampler act1_starter_strong --ascension 10 --updates 200 --num-envs 32 --rollout-steps 128 --minibatch-size 2048 --epochs 4 --lr 3e-4 --gamma 0.99 --lam 0.95 --eval-every 25 --eval-episodes 100 --eval-envs 8 --eval-seed 900001 --save-every 25 --device auto
```

Expected：`runs/m1-combat/metrics.jsonl` 每 update 有记录；`eval.jsonl` 有周期性评估；若中途崩溃/出 NaN，保存错误并诊断（不要改 blind 面板）。

- [ ] **Step 3: 评估 dev 面板**

```powershell
.venv\Scripts\python.exe -m ppo_lab.evaluate --checkpoint runs\m1-combat\checkpoint.pt --episodes 200 --seed 900001 --num-envs 16 --out eval\m1_combat_dev.json
```

- [ ] **Step 4: 写 `docs/experiments.md` 的 M1 小节**：训练命令、耗时、吞吐、训练曲线要点、dev 面板结果（win_rate、Wilson、mean_steps）与随机基线对比、诊断。若未明显优于基线：检查评估代码/特征/奖励，必要时用 M1 checkpoint 多跑一个更新数或简化配置，但必须如实记录负结果并按用户约定继续 M2。
- [ ] **Step 5: 提交** —— `git add docs/experiments.md eval/m1_combat_dev.json; git commit -m "docs: M1 combat training results"`（如 eval 文件较大可按需只提交 JSON，不提交 checkpoint）。

---

### Task 11: M2 单幕

**Files:**
- Modify: `docs/experiments.md`
- Test: 在 `tests/test_featurize.py` 追加一个 `ACT_TABLES` 的测试（或新建 `tests/test_featurize_act.py`）
- Outputs（不提交）：`runs/m2-act/`、`eval/*.json`

**Interfaces:**
- `make_feature_spec` 对 `episode != "combat"` 使用 `ACT_TABLES`（Task 8 已实现）；`SpireEnv` 对 `episode=="act"` 自动加 `"final_act": False`（Task 2）。

- [ ] **Step 1: 补测试**：构造 `EnvConfig(num_envs=2, num_threads=1, seed=1, episode="act", ascension=0)`，reset 后用 `FeatureSpec(ACT_TABLES)` 编码，断言包含 `map/paths/bags` 且模型 forward / backward 正常（可复用 `PolicyValue(f)`）。先运行确认（如尚未实现 act 支持则失败/报错）。
- [ ] **Step 2: 运行 M2 训练**（建议先 100 updates，按速度与预算调整并记录）

```powershell
.venv\Scripts\python.exe -m ppo_lab.train --run-name m2-act --episode act --sampler act1_starter_strong --ascension 0 --updates 100 --num-envs 16 --rollout-steps 128 --minibatch-size 2048 --epochs 4 --lr 3e-4 --gamma 0.999 --lam 0.95 --eval-every 25 --eval-episodes 50 --eval-envs 8 --eval-seed 900001 --save-every 25 --device auto
```

（注意：M2 从随机初始化重新训练；特征表集合比 M1 多了 `map/paths/bags`，因此不加载 M1 权重。）

- [ ] **Step 3: 评估 dev 面板**

```powershell
.venv\Scripts\python.exe -m ppo_lab.evaluate --checkpoint runs\m2-act\checkpoint.pt --episodes 50 --seed 900001 --num-envs 8 --out eval\m2_act_dev.json
```

- [ ] **Step 4: 记录 M2 结果到 `docs/experiments.md`**：episode 完成情况（ACT_END/DEATH/截断）、胜率、Wilson、mean_steps、是否有数值不稳定（NaN、KL 爆、entropy 塌缩）；无论好坏都记录并按约定继续 M3。
- [ ] **Step 5: 提交** —— `git add docs/experiments.md eval/m2_act_dev.json tests; git commit -m "docs: M2 act training results"`

---

### Task 12: M3 整局与最终报告

**Files:**
- Modify: `docs/experiments.md`, `README.md`
- Outputs（不提交）：`runs/m3-run/`、`eval/*.json`

- [ ] **Step 1: 运行 M3 训练**（`episode="run"` 会自动加 `neow_fraction: 1.0`，即从 Neow 开始、默认打到 Act 4 心脏；从 M2 checkpoint 初始化权重，特征表集合相同）

```powershell
.venv\Scripts\python.exe -m ppo_lab.train --run-name m3-run --episode run --sampler act1_starter_strong --ascension 0 --updates 100 --num-envs 8 --rollout-steps 128 --minibatch-size 2048 --epochs 4 --lr 3e-4 --gamma 0.999 --lam 0.95 --eval-every 25 --eval-episodes 10 --eval-envs 4 --eval-seed 900001 --save-every 25 --init-from runs\m2-act\checkpoint.pt --device auto
```

若 `init_from` 因形状不匹配失败（表结构应相同：ACT_TABLES），去掉 `--init-from` 重新从零训练并记录；若引擎配置拒绝 `run` 或 `neow_fraction`，记录实际错误，按设计约定停在 M2 并汇报（不改引擎）。

- [ ] **Step 2: 最终 blind 评估（dev 已用于选模，blind 只在这一步用）**

```powershell
.venv\Scripts\python.exe -m ppo_lab.evaluate --checkpoint runs\m1-combat\checkpoint.pt --episodes 200 --seed 900002 --num-envs 16 --out eval\blind_m1_combat.json
.venv\Scripts\python.exe -m ppo_lab.evaluate --checkpoint runs\m2-act\checkpoint.pt --episodes 50 --seed 900002 --num-envs 8 --out eval\blind_m2_act.json
.venv\Scripts\python.exe -m ppo_lab.evaluate --checkpoint runs\m3-run\checkpoint.pt --episodes 10 --seed 900002 --num-envs 4 --out eval\blind_m3_run.json
```

- [ ] **Step 3: 写最终报告**：在 `docs/experiments.md` 汇总 M0–M3 的基线/训练结果、dev 与 blind 数字（含 Wilson 区间）、实际训练命令与时间、遇到的问题/负结果、与 design 的偏差；在 `README.md` 写清运行方式、依赖、里程碑、如何继续实验。
- [ ] **Step 4: 提交**

```powershell
git add docs/experiments.md README.md eval
git commit -m "docs: final M3 results and report"
```

---

## Self-Review

（写完后对照 spec 自行检查：）

- 规格覆盖：M0 环境/基线 → Task 1–2–8；M1 战斗 → Task 3–7–9–10；M2 单幕 → Task 11；M3 整局 → Task 12；schema 驱动特征 → Task 4；实体 transformer + pointer → Task 5；PPO/GAE → Task 6–7；评估 dev/blind + Wilson + 随机基线 → Task 8；失败时记录负结果继续 → 约定写进 Global Constraints 与 Task 10–12；预算 1–2 周、每次几小时 → 运行命令/Docs。
- 步骤扫描：后续实现都给出精确文件、函数名、签名、默认值与测试断言；引擎表名/列名/配置均已实测并写入 Global Constraints 与 `docs/engine-notes.md` 要求。
- 类型一致性：`FeatureSpec`/`Featurizer`/`TokenBatch`/`PolicyValue`/`PPOConfig`/`PPOTrainer`/`TrainConfig`/`EnvConfig` 在所有任务中同名同形；`makes_*` 工厂只在 Task 8 定义、Task 9/12 使用。
- Review Focus：truncated bootstrap（Task 2、6）、无合法动作（Task 6）、schema/列缺失（Task 3、4）、autoreset（Task 2、6）、动作指针（Task 4、6）都有对应测试。
- 比例：计划长度主要是测试与接口，不包含实现体（算法如 GAE 只给公式与测试值）。
