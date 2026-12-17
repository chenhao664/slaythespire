# Experiments log

Measured results for every milestone. All commands are run from the worktree
root with `.venv\Scripts\python.exe` (Python 3.15.2, torch 2.15.0+cu132,
numpy 2.5.4, `self-sts-engine` 1.6.0, schema 2.1). Training seed is 0; the dev
evaluation seed is 900001 and the blind evaluation seed is 900002 (neither is
ever used for training).

## M0 — Environment, soak, and random baseline

### Random baseline: `act1_starter_strong`, combat, ascension 10

The random policy picks one uniformly random legal action slot per env per
decision, seeded from `--seed` with `np.random.default_rng`; 200 episodes and
16 envs per run. Both runs completed `n = 200` episodes. Wilson intervals are
95% (`z = 1.96`); `mean_steps` is decisions (env steps) per completed episode.

| split | seed | n | wins | win_rate | Wilson 95% | mean_steps |
| --- | --- | --- | --- | --- | --- | --- |
| dev | 900001 | 200 | 111 | 0.555 | [0.4857, 0.6222] | 16.705 |
| blind | 900002 | 200 | 107 | 0.535 | [0.4659, 0.6028] | 15.995 |

Commands:

```powershell
.venv\Scripts\python.exe -m ppo_lab.evaluate --random --episode combat --sampler act1_starter_strong --ascension 10 --episodes 200 --seed 900001 --num-envs 16 --out eval/dev_random_combat.json
.venv\Scripts\python.exe -m ppo_lab.evaluate --random --episode combat --sampler act1_starter_strong --ascension 10 --episodes 200 --seed 900002 --num-envs 16 --out eval/blind_random_combat.json
```

Raw JSON (result + env config) is committed at
`eval/dev_random_combat.json` and `eval/blind_random_combat.json`.

### Engine soak

```powershell
.venv\Scripts\python.exe scripts\soak.py
```

Output:

```text
soak: steps=10000 envs=8 completed_episodes=4504 engine_errors=0
```

8 envs, 2 threads, seed 123, default combat episode config; 10,000 batched
steps (80,000 decisions) with uniformly random legal actions completed 4,504
episodes and recorded 0 engine errors, exiting 0. M0 acceptance: engine stable.

## M1 — Combat PPO training (`m1-combat`)

Env configuration is the M0 combat setting (`episode=combat`,
`sampler=act1_starter_strong`, `ascension=10`, `decision_cap=6000`,
`turn_cap=200`); training seed 0, and every evaluation (training-time and
standalone) uses the dev seed 900001. The blind seed 900002 was not touched in
this milestone. Reference baseline from M0: random policy 111/200 = 0.555 on the
dev panel, Wilson 95% [0.4857, 0.6222], mean_steps 16.705.

### Commands and timing

The planned command (200 updates) was:

```powershell
.venv\Scripts\python.exe -m ppo_lab.train --run-name m1-combat --episode combat --sampler act1_starter_strong --ascension 10 --updates 200 --num-envs 32 --rollout-steps 128 --minibatch-size 2048 --epochs 4 --lr 3e-4 --gamma 0.99 --lam 0.95 --eval-every 25 --eval-episodes 100 --eval-envs 8 --eval-seed 900001 --save-every 25 --device auto
```

It was executed twice from the worktree root (device `auto` resolved to CUDA):

| attempt | wall-clock | updates logged | outcome |
| --- | --- | --- | --- |
| 1 | 473.3 s (7m53s) | 3 | crashed in update 4 PPO minibatch: `torch.AcceleratorError: CUDA error: out of memory` |
| 2 | 1920.9 s (32m01s) | 29 | stopped manually after the update-25 checkpoint (see below) |

Attempt 1 ran 22:48:10–22:56:03 and crashed inside `PPOTrainer.update` while a
different process held ~5 GiB of the 8 GiB RTX 4060 (GPU 100% busy, updates
taking ~97–170 s). That process exited and GPU memory returned to 0 MiB; attempt
2 started at 22:56:28 with the identical command and no configuration change.
Its logs are kept locally (ignored by git) under
`runs/m1-combat-attempt1-failed/`.

Attempt 2 logged 29 updates (118,784 env decisions, 9,363 training episodes) in
1,885 s from process start to the last metrics record, i.e. **~65 s/update** and
**~63 env decisions/s** at 4,096 samples per update. That includes the
training-time evaluation at update 25. Per the controller budget ruling, the
200-update plan was not run to completion: training-time greedy eval at update
25 already returned 100/100 (Wilson lower bound 0.963), so the process was
stopped shortly after the update-25 checkpoint was saved, to stay inside the
user's per-run budget. Updates 26–29 had logged by the time it exited (exit
code −1); the final saved checkpoint (`runs/m1-combat/checkpoint.pt`, update 25)
is therefore identical to `checkpoint_u0025.pt`. No hyperparameter was changed.

### Training curve summary

Metrics are from `runs/m1-combat/metrics.jsonl` (one record per update, 29
records). `train_win_rate` and `train_mean_steps` are over the last 1,000
completed episodes under the sampled (on-policy) behaviour policy. Ranges are
means over the update block except where noted.

| updates | train_win_rate | entropy | approx_kl | clip_frac | value_loss | explained_var | train_mean_steps |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1–5 | 0.695 | 1.721 | 0.00593 | 0.074 | 0.147 | 0.295 | 15.74 |
| 6–10 | 0.823 | 1.509 | 0.00129 | 0.010 | 0.080 | 0.618 | 13.59 |
| 11–15 | 0.900 | 1.253 | 0.00394 | 0.046 | 0.054 | 0.521 | 12.17 |
| 16–20 | 0.955 | 1.025 | 0.00427 | 0.051 | 0.034 | 0.395 | 11.94 |
| 21–25 | 0.982 | 0.938 | 0.00380 | 0.039 | 0.014 | 0.302 | 12.02 |
| 26–29 | 0.982 | 0.955 | 0.00398 | 0.046 | 0.018 | 0.379 | 12.06 |

- First update: train_win_rate 0.656, entropy 1.772, value_loss 0.207,
  explained_variance −0.002. Best train_win_rate 0.991 (update 25); final
  recorded (update 29) 0.978, entropy 0.966, approx_kl 0.0042, value_loss
  0.0158, explained_variance 0.519.
- No non-finite metrics or parameters; `epochs_run` was 4.0 every update (no
  early KL stop). approx_kl stayed in [0.00054, 0.00783], well under the
  `max_kl=0.05` threshold; clip_frac stayed in [0.003, 0.103]. Entropy trended
  down from 1.772 to a minimum of 0.916 at update 24 and settled around
  0.94–0.97 (small upticks after update 24). Value loss fell from 0.207 to
  0.016; explained variance peaked at 0.704 (update 6), then oscillated between
  0.20 and 0.63 as the sampled policy improved, ending at 0.519 (update 29).

### Periodic training-time evaluation

`runs/m1-combat/eval.jsonl` contains one record (eval every 25 updates, greedy,
100 episodes, 8 envs, seed 900001 at update 25):

| update | n | wins | win_rate | Wilson 95% | mean_steps |
| --- | --- | --- | --- | --- | --- |
| 25 | 100 | 100 | 1.000 | [0.9630, 1.0000] | 11.45 |

### Standalone dev evaluation

```powershell
.venv\Scripts\python.exe -m ppo_lab.evaluate --checkpoint runs\m1-combat\checkpoint.pt --episodes 200 --seed 900001 --num-envs 16 --out eval\m1_combat_dev.json
```

Took 5.3 s wall-clock on CUDA. Result (committed as
`eval/m1_combat_dev.json`):

| policy | n | wins | win_rate | Wilson 95% | mean_steps |
| --- | --- | --- | --- | --- | --- |
| random baseline (M0) | 200 | 111 | 0.555 | [0.4857, 0.6222] | 16.705 |
| M1 checkpoint (update 25) | 201 | 200 | 0.995 | [0.9724, 0.9991] | 11.483 |

`n` is 201 rather than 200 because 16 envs run in parallel and their episode
completions can overshoot the requested count (same accounting as M0). M1 is
+0.440 win_rate over random (two-proportion z = 12.4, p ≈ 3e-35; 95% CI for the
difference [0.370, 0.510]); the Wilson intervals do not overlap. Wins are also
faster: 11.483 vs 16.705 decisions per episode.

### Diagnostics and notes

- **CUDA OOM in attempt 1 was environmental, not a training bug.** With the
  shared GPU ~5 GiB occupied, the 8 GiB card had insufficient free memory for
  the 2,048-sample PPO minibatch (359 tokens/env). Identical code and config
  ran to the update-25 checkpoint once the GPU was free. No training change was
  made and the run was not restarted from scratch.
- **The learning signal is strong and early.** Sampled-policy train win rate
  rose 0.656 → 0.99 in 25 updates with healthy PPO diagnostics (KL, clip, value
  fit), and the greedy dev eval matched it (100/100 at update 25, 200/201 at the
  standalone eval). The single standalone-eval loss was not investigated
  further; nothing in the training diagnostics indicates a policy failure.
  Entropy ~0.95 indicates the policy is confident but not fully deterministic.
  Because dev win rate is at the ceiling, the remaining room is in steps/HP
  margin, not win rate.
- **Not a seed-specific fluke.** As an extra non-panel check (not committed, not
  the blind split) seed 900003 gave n=202, 201 wins, win_rate 0.995,
  Wilson [0.9725, 0.9991], mean_steps 11.490 — the same behaviour as dev.
- **Limitations.** Combat-only episodes with the `act1_starter_strong` sampler,
  terminal-only reward (win/death plus HP bonus), greedy evaluation, and a
  saturated dev win rate after 25 updates. This establishes that the
  featurizer/model/PPO/reward stack learns the combat task; full-run learning
  (M2) and any generalization claim need the planned run/episode work. The
  stop-at-25 decision leaves the training curve truncated, so the run cannot
  speak to over-training or long-horizon stability.

## M2 — Act PPO training (`m2-act`)

Env configuration: `episode=act`, `sampler=act1_starter_strong`,
`ascension=0`, `decision_cap=6000`, `turn_cap=200`; `SpireEnv` injects
`final_act=false` for act episodes. An episode is one act starting in Act 1
(all sampled completions below have `act=1`); it ends with `ACT_END` after the
Act 1 boss at floor 17 or with `DEATH`. Training seed 0; dev evaluation seed
900001; the blind seed 900002 was not touched. The model was trained from
random initialization (no `init_from`):
act episodes use `ACT_TABLES`, which adds `map`, `paths` and `bags` to the M1
combat tables (521 tokens per env vs 359), so the M1 checkpoint's parameters do
not fit this architecture.

### Commands and timing

The brief planned 100 updates with `--minibatch-size 2048`. The controller's
budget ruling capped this run at 50 updates. Attempt 1 (the brief's planned
command with `--updates 50` and `--minibatch-size 2048`) failed 18.5 s after
start with `torch.OutOfMemoryError` in the first PPO minibatch
(`train.py` → `PPOTrainer.update` → `PolicyValue.forward`): with 521 tokens per
env and 2,048 samples, PyTorch had 13.54 GiB allocated on the 8 GiB RTX 4060
and could not allocate the next 832 MiB. The failed attempt's logs are kept
locally (ignored by git) under `runs/m2-act-attempt1-failed/` and
`runs/m2-act-attempt1-oom.log`.

Attempt 2 ran to completion with only the minibatch size reduced to 1024
(samples per update remain 16 × 128 = 2,048, epochs 4; no other hyperparameter
changed):

```powershell
.venv\Scripts\python.exe -m ppo_lab.train --run-name m2-act --episode act --sampler act1_starter_strong --ascension 0 --updates 50 --num-envs 16 --rollout-steps 128 --minibatch-size 1024 --epochs 4 --lr 3e-4 --gamma 0.999 --lam 0.95 --eval-every 25 --eval-episodes 50 --eval-envs 8 --eval-seed 900001 --save-every 25 --device auto
```

It ran 18:12:02–18:31:47 on 2026-12-17: **1,185.6 s (19m45.6s)** for 50 updates
including the two training-time evaluations, i.e. **~23.7 s/update** at 2,048
samples per update. That is 102,400 env decisions, 1,159 training episodes, and
~86 env decisions/s. `--device auto` resolved to CUDA.

### Training curve summary

Metrics are from `runs/m2-act/metrics.jsonl` (one record per update, 50
records). `train_win_rate` and `train_mean_steps` are over the last 1,000
completed episodes under the sampled (on-policy) behaviour policy. Ranges are
means over the update block.

| updates | train_win_rate | entropy | approx_kl | clip_frac | value_loss | explained_var | train_mean_steps |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1–5 | 0.000 | 1.441 | 0.00422 | 0.056 | 0.00311 | 0.062 | 54.56 |
| 6–10 | 0.000 | 1.260 | 0.00244 | 0.028 | 0.000298 | 0.129 | 70.27 |
| 11–15 | 0.000 | 1.165 | 0.00213 | 0.024 | 0.000310 | 0.353 | 76.71 |
| 16–20 | 0.000 | 1.049 | 0.00175 | 0.021 | 0.000287 | 0.520 | 79.07 |
| 21–25 | 0.000 | 0.995 | 0.00211 | 0.026 | 0.000332 | 0.507 | 80.27 |
| 26–30 | 0.000 | 0.968 | 0.00182 | 0.021 | 0.000297 | 0.584 | 81.78 |
| 31–35 | 0.000 | 0.904 | 0.00270 | 0.032 | 0.000412 | 0.613 | 83.30 |
| 36–40 | 0.000 | 0.947 | 0.00233 | 0.023 | 0.000147 | 0.647 | 84.67 |
| 41–45 | 0.0004 | 0.899 | 0.00155 | 0.018 | 0.000648 | 0.540 | 86.72 |
| 46–50 | 0.001 | 0.877 | 0.00191 | 0.021 | 0.000332 | 0.773 | 90.64 |

- First update: train_win_rate 0.000, entropy 1.518, value_loss 0.0116,
  explained_variance 0.034. Final recorded (update 50): train_win_rate 0.001,
  entropy 0.874, approx_kl 0.0012, value_loss 0.00025,
  explained_variance 0.790, train_mean_steps 91.6.
- Only one training episode was ever won: the first win appeared at update 44
  and the run ended with `train_wins = 1` out of 1,159 training episodes.
  `train_mean_steps` nevertheless rose from 48.8 (update 1) to 91.6 (update
  50), so the policy learned to survive longer and progress, but not to finish
  the act.
- No non-finite metrics or parameters; `epochs_run` was 4.0 every update (no
  early KL stop). approx_kl stayed in [0.00098, 0.00624], well under the
  `max_kl=0.05` threshold; clip_frac stayed in [0.0073, 0.0853]. Entropy
  trended down from 1.518 to a minimum of 0.846 (update 49) and ended at 0.874;
  there was no entropy collapse, and the final policy is fairly confident but
  not fully deterministic. Value loss fell from 0.0116 to 0.00025; explained
  variance rose from 0.03 to 0.79 (minimum −0.091 at update 6).

### Periodic training-time evaluation

`runs/m2-act/eval.jsonl` contains two records (eval every 25 updates, greedy,
50 episodes, 8 envs, seed 900001 at updates 25 and 50):

| update | n | wins | win_rate | Wilson 95% | mean_steps |
| --- | --- | --- | --- | --- | --- |
| 25 | 50 | 0 | 0.000 | [0.0000, 0.0714] | 98.00 |
| 50 | 50 | 1 | 0.020 | [0.0035, 0.1050] | 104.16 |

### Standalone dev evaluation

```powershell
.venv\Scripts\python.exe -m ppo_lab.evaluate --checkpoint runs\m2-act\checkpoint.pt --episodes 50 --seed 900001 --num-envs 8 --out eval\m2_act_dev.json
```

Took 8.0 s wall-clock on CUDA. Result (committed as `eval/m2_act_dev.json`),
with the earlier random-policy act diagnostic for context (one-off, dev seed
900001, 50 episodes, 8 envs, uncommitted script):

| policy | n | wins | win_rate | Wilson 95% | mean_steps |
| --- | --- | --- | --- | --- | --- |
| random (act, dev seed) | 50 | 0 | 0.000 | [0.0000, 0.0714] | 53.140 |
| M2 checkpoint (update 50) | 50 | 1 | 0.020 | [0.0035, 0.1050] | 104.160 |

Both Wilson intervals overlap over almost their whole range, so at n=50 there is
no statistically meaningful win-rate difference from random; the M2 checkpoint
does take about twice as many decisions per episode.

### Episode completion diagnostics

A one-off greedy diagnostic (uncommitted; mirrors `evaluate_model` on the dev
seed/config, 50 episodes, 8 envs) recorded `ep_stats["outcome"]` and the
terminal floor for each completed episode:

| checkpoint | n | ACT_END | DEATH | truncated |
| --- | --- | --- | --- | --- |
| update 25 | 50 | 0 | 50 | 0 |
| update 50 | 50 | 1 | 49 | 0 |

No episode hit a truncation (`DECISION_CAP` / `TURN_CAP`); every completion was
a death or an act-end. Terminal floors at update 25 were 6–16, with 15/50
ending at floor 16; at update 50 they were 6–17, with 21/50 ending at floor 16
and the single ACT_END at floor 17. For context, the random-policy diagnostic
ended on floors 1–12 (14/50 at floor 1) and never reached floor 13. Floor 16 is
the last floor before ACT_END and is consistent with dying to the Act 1 boss.

### Diagnostics and notes

- **Numerically healthy, but no win learning.** PPO diagnostics (KL, clip
  fraction, value fit, finite parameters/metrics, `epochs_run`) stayed normal
  throughout; the failure to finish the act is not a numerical blow-up. The
  policy clearly improved progress over random (terminal floors and mean steps
  above), but the win signal stayed at about noise level: 1/1,159 training
  episodes and 1/50 dev episodes.
- **Likely cause.** The dense `run` reward paid for floors, elites and bosses
  (floor 0.01, elite 0.02, boss 0.1) while the terminal win bonus is 1.0 and
  was almost never collected; the policy moved to the end of the act (floor 16)
  and died there. Winning required crossing the act-boss fight, which the sparse
  win signal did not teach in 50 updates. This is consistent with the contrast
  to M1, where combat-only episodes had an early dense win signal.
- **Budget and truncation.** The planned 100-update run was not executed; per
  the controller ruling the run stopped at the 50-update cap after the
  update-50 checkpoint (`runs/m2-act/checkpoint.pt` = `checkpoint_u0050.pt`).
  At update 50 both train mean steps and explained variance were still
  improving slowly, so the training curve does not establish that 50 updates is
  a ceiling; it only shows the task was not learned within this budget. Per the
  user's rule, M3 proceeds regardless of this outcome.
- **Minibatch deviation.** The run used `--minibatch-size 1024` instead of the
  brief's 2048 because 2048 OOMs on the 8 GiB card at 521 tokens (attempt 1);
  per-update sample count and all other hyperparameters were kept as planned.
  The blind seed 900002 was not evaluated or tuned on.
