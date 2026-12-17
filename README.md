# STS1 Ironclad PPO Lab

Learning project: a small entity-transformer PPO agent for Slay the Spire 1 (Ironclad), built from scratch on the `sts_env` Rust engine from Apotheosis.

- Design: `docs/superpowers/specs/2026-12-16-sts1-ironclad-ppo-design.md`
- Plan: `docs/superpowers/plans/2026-12-16-sts1-ironclad-ppo.md`
- Engine facts measured on this machine: `docs/engine-notes.md`
- Measured results and diagnostics for M0–M3: `docs/experiments.md`

## Results at a glance

Win rates are greedy evaluation outcomes (95% Wilson interval in brackets). Dev
seed is 900001, blind seed is 900002; M0 is a uniformly random legal-action
policy and is the baseline for its panel.

| milestone | setting | dev | blind |
| --- | --- | --- | --- |
| M0 random | combat, A10 | 111/200 = 0.555 [0.486, 0.622] | 107/200 = 0.535 [0.466, 0.603] |
| M1 combat PPO | combat, A10, checkpoint update 25 (29 updates logged) | 200/201 = 0.995 [0.972, 0.999] | 200/201 = 0.995 [0.972, 0.999] |
| M2 act PPO | act, A0, 50 updates | 1/50 = 0.020 [0.004, 0.105] | 1/50 = 0.020 [0.004, 0.105] |
| M3 run PPO (A0 rerun) | run, A0, 50 updates | 0/10 = 0.000 [0.000, 0.278] | 0/10 = 0.000 [0.000, 0.278] |

Status: implementation complete through M3. M1 is a strong combat result; M2
and M3 are negative learning results (recorded as such): the agent progresses
further than random but does not reliably beat the Act 1 boss; M2 wins 1/50 dev
and blind acts (ACT_END), and the M3 update-50 checkpoint completes no runs.
M3 is the rerun at true A0 after fixing the Neow-ascension
omission; the first mixed-ascension M3 run is superseded and is not an A0 result.
No win-rate gate was imposed for M2/M3 by design.

## Evaluation protocol and seed discipline

- "Panels" are deterministic **seed streams** (dev 900001, blind 900002), not
  fixed episode-seed lists. Which episode seeds complete in the first K episodes
  depends on episode length and `num_envs`, so compare policies only at the same
  seed stream, episode count and `num_envs`. Every eval JSON records
  `completed_seeds` (from `ep_stats.seed_lo`/`seed_hi`) and the outcome/floor/HP
  statistics (`outcomes`, `floor_counts`, `act_counts`, `mean_floor`, `mean_hp`,
  `mean_max_hp`, `mean_hp_lost`); a fixed seed-list panel is future work.
- Training-time M1 evaluation (8 envs) and the standalone M1 dev evaluation
  (16 envs) are not the same episode set. Parallel envs can also overshoot the
  requested count (the M1 dev eval asks for 200 and completes 201).
- Dev 900001 is for selection/tuning and diagnostics; blind 900002 is for final
  trained-checkpoint reporting. The trained-checkpoint blind evals are
  final-only. The M0 random combat blind baseline used 900002 during M0, before
  final reporting; it never entered training or selection (controller ruling).

## Reward recipe: implementation vs spec §11

The reward actually trained and reported here is the plan's simplified recipe,
not spec §11's per-step HP term. Combat is terminal-only: on the done step,
`+1` for a win, `-1` for a death, plus `0.1 * hp / max_hp` (remaining-HP
fraction); non-done steps pay 0. Act/run pays per-step floor (+0.01), elite
(+0.02), boss (+0.1), victory (+1), death (-0.1), plus the same terminal HP
fraction on the done step. Spec §11 instead specifies a per-step combat term
`-0.1 * hp_lost / max_hp` plus terminal win/death, and an M2/M3 HP term of
coefficient 0.1. The plan's Global Constraints restated the simplified recipe
and the implementation follows the plan; the controller ruling kept it and did
not retrain solely for reward. All trained M1–M3 results use this simplified
recipe, so comparisons against spec §11's per-step recipe are untested. See
`docs/experiments.md` for the rationale and the omitted M2 reward-control note.

## Environment and dependencies

- Python 3.15.2 (system `torch 2.15.0+cu132` is shared via `--system-site-packages`), RTX 4060 Laptop (8 GiB).
- Engine: `self-sts-engine==1.6.0` (`import sts_env`, schema 2.1).
- `numpy>=2.0` (2.5.4 used), `torch` (2.15.0+cu132 used); tests use stdlib `unittest`.
- `pip install` is blocked on this machine because its temp dir is sandboxed, so the engine wheel is downloaded into `vendor/` with `urllib` and extracted into `.venv/Lib/site-packages` with `zipfile`. `.venv/`, `vendor/`, `runs/` and `.tmp/` are not committed.
- Engine configuration notes (episode values, wrapper-injected flags, measured schema/columns) are in `docs/engine-notes.md`. The wrapper's episode mapping is: `combat` = one fight; `act` = one act with `final_act=false` and `neow_fraction=0`; `run` = whole run from Neow with `neow_fraction=1.0`, `neow_ascension=ascension` and `final_act=true` (so a winning run continues to the Heart).
- `SpireEnv` now writes every gameplay-affecting engine switch explicitly and pins the engine schema identity (`version 2.1`, hash `7e56c7256371a200`, static digest `7b9c48c0aa9c2aa3`); a mismatched schema raises. For `run` it sends `neow_ascension=ascension` as well as `neow_fraction=1.0`, so an A0 run is truly A0. Each run's `config.json` records git commit/dirty, engine/schema/torch/numpy versions, the full effective engine config, feature tables, and effective ModelConfig/RewardConfig/PPOConfig.

### One-time setup (PowerShell, from the project root)

```powershell
# --without-pip: ensurepip writes to the sandboxed temp dir and fails on this machine;
# the venv still sees torch/numpy through --system-site-packages.
python -m venv .venv --system-site-packages --without-pip
New-Item -ItemType Directory -Force vendor | Out-Null
.venv\Scripts\python.exe -c "import urllib.request; open('vendor/self_sts_engine-1.6.0-cp311-abi3-win_amd64.whl','wb').write(urllib.request.urlopen('https://github.com/StS-Apotheosis/Apotheosis/releases/download/v1.6.0/self_sts_engine-1.6.0-cp311-abi3-win_amd64.whl', timeout=120).read())"
.venv\Scripts\python.exe -c "import zipfile; zipfile.ZipFile('vendor/self_sts_engine-1.6.0-cp311-abi3-win_amd64.whl').extractall('.venv/Lib/site-packages')"
Set-Content -Path .venv\Lib\site-packages\ppo_lab_src.pth -Value (Resolve-Path .\src).Path -Encoding ASCII
```

Never run Python from the workspace root: a root `inspect.py` shadows the stdlib `inspect`
module. Always use `.venv\Scripts\python.exe` with the project directory as the cwd.

## Running

All commands are run from the project root.

```powershell
# Tests (73 tests, stdlib unittest)
.venv\Scripts\python.exe -m unittest discover -s tests -v

# Dump engine schema/actions and probe configs
.venv\Scripts\python.exe scripts\inspect_engine.py

# Engine soak (10k batched steps, 8 envs)
.venv\Scripts\python.exe scripts\soak.py

# Train (actual M3 command; M1/M2 commands are in docs/experiments.md)
.venv\Scripts\python.exe -m ppo_lab.train --run-name m3-run --episode run --sampler act1_starter_strong --ascension 0 --updates 50 --num-envs 8 --rollout-steps 128 --minibatch-size 1024 --epochs 4 --lr 3e-4 --gamma 0.999 --lam 0.95 --eval-every 25 --eval-episodes 10 --eval-envs 4 --eval-seed 900001 --save-every 25 --init-from runs\m2-act\checkpoint.pt --device auto

# Evaluate a checkpoint greedily (dev seed; use --seed 900002 only for the final blind report)
.venv\Scripts\python.exe -m ppo_lab.evaluate --checkpoint runs\m3-run\checkpoint.pt --episodes 10 --seed 900001 --num-envs 4 --out eval\m3_run_dev.json

# Random legal-action baseline for an episode type
.venv\Scripts\python.exe -m ppo_lab.evaluate --random --episode combat --sampler act1_starter_strong --ascension 10 --episodes 200 --seed 900001 --num-envs 16 --out eval\dev_random_combat.json
```

Training writes `runs/<run-name>/{config.json,metrics.jsonl,eval.jsonl,checkpoint.pt,checkpoint_uNNNN.pt}`.
`config.json` contains the `TrainConfig` fields plus a `metadata` block with the
git commit/dirty flag, engine/schema/torch/numpy versions, the full effective
engine config, the feature-table list, and the effective
ModelConfig/RewardConfig/PPOConfig. Eval JSONs contain win rate/Wilson,
outcomes, floor/act counts, mean floor/HP/max-HP/HP-lost, and `completed_seeds`.
The CLI exposes every `TrainConfig` field as a `--kebab-case` flag (`python -m ppo_lab.train --help`).
Checkpoints are strict state dicts; `--init-from` requires the same feature-table set
(`combat` uses `COMBAT_TABLES`; `act`/`run` use `ACT_TABLES`, which adds `map`,
`paths`, `bags`, 521 tokens/env vs 359). M3's M2-initialized checkpoint matches
because both use `ACT_TABLES`. `--init-from` is a warm start of model weights
only: it does not restore optimizer state, update count, logs, or RNG state.

### Resource notes

- The 8 GiB RTX 4060 is the limiting resource. With `ACT_TABLES` (521 tokens/env) a
  2,048-sample PPO minibatch OOMs; M2 and the final M3 rerun used
  `--minibatch-size 1024` (the M3 brief's 2048 was reduced per the same 8 GiB
  ruling).
- Measured speed: M1 ~65 s/update (32 envs), M2 ~23.7 s/update (16 envs, 2,048
  samples), M3 ~12.1 s/update (8 envs, 1,024 samples). The controller budget caps
  each milestone at roughly 50 updates / about an hour of training.

## Project layout

```text
src/ppo_lab/
  env.py        VecEnv wrapper (ring buffers, final pool, truncation bootstrap, pinned schema identity, explicit config mapping)
  featurize.py  schema-driven observation tables / action layout -> tokens (COMBAT_TABLES, ACT_TABLES)
  model.py      entity transformer + pointer action head + scalar value head (d=128, 2 layers, 4 heads)
  reward.py     combat terminal-only reward; run/act dense shaping (floor/elite/boss/win/death/HP)
  ppo.py        masked categorical policy math, GAE (truncation-aware), PPO minibatch update
  train.py      training loop, JSONL metrics, periodic greedy eval, checkpoints, CLI
  evaluate.py   greedy/random evaluation, Wilson intervals, outcome/floor/HP/seed diagnostics, CLI
  config.py     TrainConfig and make_env_config / make_feature_spec / make_reward_config / make_model
scripts/        inspect_engine.py, soak.py
tests/          73 stdlib-unittest tests (env, featurizer, reward, ppo/GAE, training, evaluation)
docs/           design, plan, engine-notes.md, experiments.md
eval/           committed evaluation JSONs (dev/blind panels for M0-M3 and matched dev diagnostics)
runs/           training artifacts (gitignored); checkpoints are not committed
```

## Milestones

- **M0 — environment + random baseline.** Engine soak (10,000 steps, 8 envs, 0
  errors) and random-policy combat baseline (dev 0.555, blind 0.535 at A10;
  mean HP lost 55.19 / 54.83).
- **M1 — combat PPO.** 29 updates logged, evaluated checkpoint update 25; dev
  and blind 200/201 = 0.995, mean steps ~11.5 vs 16.7 random. Learning signal
  strong and early; stopped at the budget cap. One earlier attempt OOM'd
  because another process held the GPU.
- **M2 — act PPO.** 50 updates, fresh ACT_TABLES architecture. 1/50 dev and
  1/50 blind (0.020), mean steps ~104 vs ~53 random (random act baseline
  committed as `eval/dev_random_act.json`). Learned floor progress but not the
  Act 1 boss reliably (1/50 ACT_END); minibatch 1024 used after a 2048 OOM. The reward-shaping
  diagnosis is an untested hypothesis (the terminal-only-reward control was
  omitted by the budget ruling).
- **M3 — run PPO (A0 rerun).** 50 updates initialized from M2, `episode=run`
  from Neow at true A0 (the earlier mixed-ascension run is superseded). 0/10
  dev and 0/10 blind, 0/459 training episodes; the matched 50-episode dev
  diagnostic is 0/50 vs random-run 0/50, but mean terminal floor is 11.9 vs 5.1
  and mean steps 108.6 vs 65.2. All update-50 dev/blind completions died in
  Act 1 (17/50 at the Act 1 boss floor 16); one update-25 50-episode diagnostic
  reached Act 2 and died at floor 20. PPO diagnostics stayed numerically
  healthy (KL, clip, entropy, value fit, finite metrics). The same Act 1 boss
  bottleneck; half of M2's env decisions per update because the run command
  uses 8 envs.

Full per-milestone commands, timings, training curves, episode-completion
diagnostics and the dev/blind Wilson numbers are in `docs/experiments.md`.

## How to continue

1. **Attack the Act 1 boss bottleneck first.** Both M2 and M3 fail there. Options
   (in rough order of effort): more updates/data (the 50-update cap was a budget
   choice, not a proven plateau); increase `num-envs` while keeping the minibatch
   within GPU memory; reward shaping that pays for boss damage/progress instead of
   only `boss_won`; entropy/exploration tuning or warm-starting from a checkpoint
   that already reaches the boss; gamma/GAE tuning for the longer run horizon.
2. **Keep the evaluation discipline.** Dev seed 900001 for selection/tuning,
   blind seed 900002 only for the final report (the disclosed M0 random baseline
   is the one early exception). Any new tuning must not touch the blind seed.
   Reuse the same seed stream, episode count and `num_envs` when comparing to
   M0–M3, and check `completed_seeds` when a paired set matters; a fixed
   seed-list panel is future work.
3. **Watch GPU memory.** On this 8 GiB card, ACT_TABLES with a 2,048-sample
   minibatch OOMs; adjust minibatch size or env count and record the deviation.
4. **Resume from a checkpoint** with `--init-from runs/<run>/checkpoint.pt` if the
   episode type/table set is unchanged (`combat` vs `act`/`run`). This is a warm
   start of model weights only, not optimizer/update/log/RNG state.
5. **Next features** (not required by this project): Ascension 10 runs, A2C/GAE
   tuning, value-head distributional targets, KL-adaptive lr, search/ExIt,
   self-play-style curriculum; see the design's "explicitly not done" list.
