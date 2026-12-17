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

## M3 — Run PPO training (`m3-run`)

Env configuration: `episode=run`, `sampler=act1_starter_strong`,
`ascension=0`, `decision_cap=6000`, `turn_cap=200`. `SpireEnv` adds
`neow_fraction: 1.0` for run episodes, so every episode starts at Neow;
`final_act` is left at the engine default (on), i.e. a winning run is supposed
to continue through Act 4 to the Heart. The engine (1.6.0, schema 2.1) accepted
this config: a 1-update smoke run and the full training run both exited 0.
Training seed 0, dev evaluation seed 900001; the blind seed 900002 was used
only in the final blind command below, after training had finished.

The run initializes from `runs/m2-act/checkpoint.pt` (M2 update 50) through
strict `load_state_dict`. Run and act episodes share `ACT_TABLES` (521
tokens/env), so the state dict loaded with no shape mismatch; the planned
"drop `--init-from` and train from scratch" fallback was not needed.

### Commands and timing

The brief's planned command called for 100 updates with `--minibatch-size 2048`.
The controller's budget ruling capped this run at 50 updates; every other flag
was kept as in the brief:

```powershell
.venv\Scripts\python.exe -m ppo_lab.train --run-name m3-run --episode run --sampler act1_starter_strong --ascension 0 --updates 50 --num-envs 8 --rollout-steps 128 --minibatch-size 2048 --epochs 4 --lr 3e-4 --gamma 0.999 --lam 0.95 --eval-every 25 --eval-episodes 10 --eval-envs 4 --eval-seed 900001 --save-every 25 --init-from runs\m2-act\checkpoint.pt --device auto
```

A 1-update smoke run of the same configuration with `--minibatch-size 1024`
(run name `m3-smoke`, `--eval-every 0 --save-every 0`, directory deleted
afterwards) completed in 17.8 s with exit 0 immediately before the main run;
1024 and 2048 select the same single 1,024-sample minibatch at this rollout
size. It verified the `run` / `neow_fraction` config and the M2 state-dict
load. The training run itself ran
18:39:31–18:49:42 on 2026-12-17: **610.5 s (10m10.5s)** for 50 updates
including the two training-time evaluations, i.e. **~12.2 s/update** at 1,024
samples per update. That is 51,200 env decisions, 560 training episodes, and
~84 env decisions/s. `--device auto` resolved to CUDA; GPU memory was
~7,945 MiB of 8,188 MiB during training and no OOM occurred.

- **No minibatch/OOM deviation.** With 8 envs × 128 rollout steps an update
  contains only 1,024 transitions, so a requested `--minibatch-size 2048` is
  clipped to one 1,024-sample minibatch per epoch (4 gradient steps per update).
  The 2048 flag therefore does not actually build a 2,048-sample batch and did
  not trigger the M2 OOM; it was kept verbatim from the brief. Compared with M2
  (16 envs × 128 steps = 2,048 samples/update, two 1,024 minibatches per
  epoch), M3 saw half the env decisions and half the gradient steps per update.
- The 100-update plan was not executed; training stopped at the 50-update cap
  after the update-50 checkpoint (`runs/m3-run/checkpoint.pt` =
  `checkpoint_u0050.pt`).

### Training curve summary

Metrics are from `runs/m3-run/metrics.jsonl` (one record per update, 50
records). `train_win_rate` and `train_mean_steps` are over the last 1,000
completed episodes under the sampled (on-policy) behaviour policy. Ranges are
means over the update block.

| updates | train_win_rate | entropy | approx_kl | clip_frac | value_loss | explained_var | train_mean_steps |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1–5 | 0.000 | 0.801 | 0.00312 | 0.031 | 0.00108 | 0.478 | 85.99 |
| 6–10 | 0.000 | 0.864 | 0.00233 | 0.023 | 0.000208 | 0.731 | 87.32 |
| 11–15 | 0.000 | 0.858 | 0.00268 | 0.033 | 0.000172 | 0.769 | 89.11 |
| 16–20 | 0.000 | 0.878 | 0.00180 | 0.021 | 0.000177 | 0.749 | 90.27 |
| 21–25 | 0.000 | 0.894 | 0.00286 | 0.035 | 0.000191 | 0.746 | 90.69 |
| 26–30 | 0.000 | 0.957 | 0.000822 | 0.0083 | 0.000157 | 0.730 | 89.94 |
| 31–35 | 0.000 | 0.952 | 0.00266 | 0.026 | 0.000131 | 0.756 | 88.11 |
| 36–40 | 0.000 | 0.888 | 0.00138 | 0.014 | 0.000126 | 0.677 | 88.56 |
| 41–45 | 0.000 | 0.825 | 0.00308 | 0.038 | 0.000202 | 0.618 | 89.74 |
| 46–50 | 0.000 | 0.794 | 0.00133 | 0.011 | 0.000158 | 0.727 | 90.17 |

- First update: train_win_rate 0.000, entropy 0.780, value_loss 0.00262,
  explained_variance 0.759, train_mean_steps 84.625. Final recorded (update
  50): train_win_rate 0.000, entropy 0.813, approx_kl 0.0010, value_loss
  0.000121, explained_variance 0.773, train_mean_steps 90.40.
- **No win in training:** `train_wins = 0` after all 560 completed training
  episodes; `train_win_rate` was 0.000 at every one of the 50 updates.
  `train_mean_steps` stayed in 84.6–91.7 (window means), i.e. the policy kept
  dying in Act 1 at about the same point rather than progressing through the
  run.
- No non-finite metrics or parameters; `epochs_run` was 4.0 every update (no
  early KL stop). approx_kl stayed in [0.000331, 0.00763], well under the
  `max_kl=0.05` threshold; clip_frac stayed in [0.00269, 0.0798]. Entropy rose
  from 0.780 to a maximum of 1.017 (mid-run exploration bump) and ended at
  0.813; there was no entropy collapse. Value loss fell from 0.00262 to
  0.000121; explained variance started at 0.759 and, apart from a minimum of
  0.197, stayed roughly 0.5–0.83. The PPO diagnostics are as healthy as in M2;
  the failure is not numerical.

### Periodic training-time evaluation

`runs/m3-run/eval.jsonl` contains two records (eval every 25 updates, greedy,
10 episodes, 4 envs, seed 900001 at updates 25 and 50):

| update | n | wins | win_rate | Wilson 95% | mean_steps |
| --- | --- | --- | --- | --- | --- |
| 25 | 10 | 0 | 0.000 | [0.0000, 0.2775] | 77.00 |
| 50 | 10 | 0 | 0.000 | [0.0000, 0.2775] | 75.00 |

### Standalone dev evaluation

```powershell
.venv\Scripts\python.exe -m ppo_lab.evaluate --checkpoint runs\m3-run\checkpoint.pt --episodes 10 --seed 900001 --num-envs 4 --out eval\m3_run_dev.json
```

Took 4.4 s wall-clock on CUDA. Result (committed as `eval/m3_run_dev.json`),
identical to the update-50 training-time record as expected for the fixed dev
panel:

| policy | n | wins | win_rate | Wilson 95% | mean_steps |
| --- | --- | --- | --- | --- | --- |
| random (run, dev seed; one-off diagnostic, 50 eps, 8 envs) | 50 | 0 | 0.000 | [0.0000, 0.0714] | 52.580 |
| M3 checkpoint (update 50) | 10 | 0 | 0.000 | [0.0000, 0.2775] | 75.000 |

The random-run diagnostic (`--random --episode run`, seed 900001, 50 episodes,
8 envs, kept uncommitted under `.tmp/m3_run_random_dev_diag.json`) also won
0/50. At these sample sizes the M3 win rate is indistinguishable from random;
as in M2, the checkpoint does take more decisions per episode (75.0 vs 52.58 on
the 10-episode panel; 96.44 vs 52.58 on the 50-episode diagnostic), which is
the only measurable progress.

### Episode completion diagnostics

A one-off greedy diagnostic (uncommitted; mirrors `evaluate_model` on the dev
seed/config, 50 episodes, 8 envs) recorded `ep_stats["outcome"]`, terminal
floor and act for the update-25 and update-50 checkpoints:

| checkpoint | n | ACT_END / wins | DEATH | truncated | act | mean_steps |
| --- | --- | --- | --- | --- | --- | --- |
| update 25 | 50 | 0 | 50 | 0 | all 1 | 90.34 |
| update 50 | 50 | 0 | 50 | 0 | all 1 | 96.44 |

Terminal floors at update 25 were 5–16 (16/50 at floor 6, 5/50 at floor 16);
at update 50 they were 5–16 (12/50 at floor 6, 11/50 at floor 16). No episode
hit a truncation (`DECISION_CAP` / `TURN_CAP`), no episode ever left Act 1,
and no episode beat the Act 1 boss (floor 17 / `ACT_END`) — consistent with
`train_wins = 0`. Compare M2 at update 50: floors 6–17, 21/50 at floor 16 with
one ACT_END; M3's M2-initialized run policy did not progress beyond that
bottleneck.

### Diagnostics and notes

- **Negative result, no gate.** M3 has no win-rate gate per the controller
  ruling; the measured result is 0/10 dev, 0/10 blind, 0/560 training episodes,
  and the agent never completed a run or left Act 1. This is recorded as a
  negative result rather than hidden. The M3 acceptance criterion "agent can
  complete a whole run" was not met.
- **Where it fails.** All completions in the 50-episode diagnostics were
  DEATHs in Act 1, with 10–22% of them at floor 16 (the floor before the Act 1
  boss) and none reaching floor 17. The bottleneck is the same Act 1 boss fight
  that M2 already failed to learn; switching to run episodes did not change it.
  Because every run ends in Act 1 without beating the Act 1 boss, the boss
  reward, all Act 2/3 rewards and the `+1.0` victory are never collected; the
  policy only ever sees Act 1 floor/elite shaping and the death penalty, so it
  has no signal to leave Act 1.
- **Likely causes (consistent with M2).** Sparse terminal win signal against a
  dense floor/elite/boss shaping that is almost entirely collected inside Act 1;
  the boss reward (`+0.1`) sits behind a fight the policy cannot win; and M3
  trained on half the env decisions of M2 (51,200 vs 102,400) in the same 50
  updates because the brief's run command uses 8 envs instead of 16. Nothing in
  the PPO diagnostics (KL, clip, entropy, value fit, finite parameters) points
  to a numerical or optimizer problem; the failure is in exploration/credit
  assignment at the Act 1 boss.
- **Budget.** The 50-update cap was hit with ~12.2 s/update; the intended
  100-update run would have taken ~20 min, so the cap (not wall-clock) ended
  the run. `train_mean_steps` was flat (~85–92) across the run, which is why
  stopping at the cap rather than continuing was acceptable under the ruling.
- **Blind discipline.** Seed 900002 appears only in the three final blind
  commands below, executed after training and after the dev checkpoint was
  fixed; it was never used for tuning or selection. Dev seed 900001 was used
  for the training-time evals, the diagnostics and the standalone dev eval.

### Final blind evaluations

All three blind commands from the brief were run after training finished, with
the final checkpoints, on 2026-12-17. Timing, from wall-clock: M1 4.2 s
(200 episodes, 16 envs), M2 8.1 s (50 episodes, 8 envs), M3 4.6 s (10 episodes,
4 envs).

```powershell
.venv\Scripts\python.exe -m ppo_lab.evaluate --checkpoint runs\m1-combat\checkpoint.pt --episodes 200 --seed 900002 --num-envs 16 --out eval\blind_m1_combat.json
.venv\Scripts\python.exe -m ppo_lab.evaluate --checkpoint runs\m2-act\checkpoint.pt --episodes 50 --seed 900002 --num-envs 8 --out eval\blind_m2_act.json
.venv\Scripts\python.exe -m ppo_lab.evaluate --checkpoint runs\m3-run\checkpoint.pt --episodes 10 --seed 900002 --num-envs 4 --out eval\blind_m3_run.json
```

Committed results (`eval/blind_m1_combat.json`, `eval/blind_m2_act.json`,
`eval/blind_m3_run.json`):

| policy | n | wins | win_rate | Wilson 95% | mean_steps |
| --- | --- | --- | --- | --- | --- |
| M1 combat (blind) | 201 | 200 | 0.995 | [0.9724, 0.9991] | 11.652 |
| M2 act (blind) | 50 | 1 | 0.020 | [0.0035, 0.1050] | 107.660 |
| M3 run (blind) | 10 | 0 | 0.000 | [0.0000, 0.2775] | 79.400 |

- Blind M1/M2 match dev closely (M1 200/201 and 0.995, M2 1/50 and 0.020, same
  win counts), so the dev panels did not overstate the learned policies.
  Blind M3 is 0/10: the negative result generalizes, and at n=10 the Wilson
  interval [0.000, 0.278] still includes any win rate below ~28%.

## Summary — M0 to M3

All rates are greedy evaluation wins / completed episodes with 95% Wilson
intervals. `n` can exceed the requested episode count because parallel envs
overshoot. Dev seed 900001, blind seed 900002; M0 random policies pick uniformly
random legal actions.

| milestone | env config | checkpoint | dev (n, wins, rate, Wilson) | blind (n, wins, rate, Wilson) |
| --- | --- | --- | --- | --- |
| M0 random | combat, A10 | — | 200, 111, 0.555, [0.4857, 0.6222] | 200, 107, 0.535, [0.4659, 0.6028] |
| M1 combat PPO | combat, A10, 32 envs, 25 updates | update 25 | 201, 200, 0.995, [0.9724, 0.9991] | 201, 200, 0.995, [0.9724, 0.9991] |
| M2 act PPO | act, A0, 16 envs, 50 updates | update 50 | 50, 1, 0.020, [0.0035, 0.1050] | 50, 1, 0.020, [0.0035, 0.1050] |
| M3 run PPO | run, A0, 8 envs, 50 updates | update 50 | 10, 0, 0.000, [0.0000, 0.2775] | 10, 0, 0.000, [0.0000, 0.2775] |

Training-time dev evaluations (the panels used for selection) and the
one-off dev diagnostics are in the per-milestone sections above.

### Overall verdict and remaining problems

- The stack (schema-driven entity featurizer, entity transformer with pointer
  action head, masked categorical PPO with GAE and truncation bootstrap, dense
  run shaping, evaluation with Wilson intervals) works and is numerically
  stable through the executed runs at all three episode granularities
  (29 updates for M1, 50 each for M2/M3). On combat
  it learns a near-perfect policy (M1); on act and run it learns to progress
  further than random (longer episodes, higher terminal floors) but does not
  learn to win, and its win rates are indistinguishable from random at the
  sample sizes tested (M2 and M3). M2 and M3 show the same bottleneck: the
  Act 1 boss fight, and the sparse win signal behind it.
- The remaining work is credit assignment/exploration at the boss, not the
  featurizer/model/PPO machinery: e.g. more updates (the 50-update cap was a
  budget choice, not a plateau proven by the curve), larger sample counts,
  curriculum/self-play-style warm starts that reach the boss more often, reward
  reshaping aimed at boss progress, or longer gamma/GAE tuning. Any such change
  should keep the dev/blind seed split and re-evaluate on the same panels.
- M3 did not change the engine or the model/feature architecture; the only
  deviations from the brief's command were the 50-update cap (controller
  ruling), and the extra dev-only diagnostics (50-episode floor/outcome
  diagnostic and the random-run diagnostic) used for this report.
