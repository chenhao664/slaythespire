# Experiments log

Measured results for every milestone. All commands are run from the worktree
root with `.venv\Scripts\python.exe` (Python 3.15.2, torch 2.15.0+cu132,
numpy 2.5.4, `self-sts-engine` 1.6.0, schema 2.1). Training seed is 0; the dev
evaluation seed is 900001 and the blind evaluation seed is 900002 (neither is
ever used for training).

All committed `eval/*.json` files were regenerated with the final evaluation
code (which adds outcomes, terminal floor/HP/HP-loss statistics, floor/act
counts and completed seeds). For M0, M1 and M2 every previously reported
win/rate/mean-step value reproduced exactly; the new fields were added. M3 was
rerun at true ascension 0 (see the M3 correction), so its numbers are the rerun.

## Evaluation protocol and seed discipline

### Panels are deterministic seed streams, not fixed episode-seed lists

`evaluate.py` seeds a `VecEnv` (and the random-action RNG) from the evaluation
stream and counts completed episodes. Which episode seeds complete in the first
K episodes depends on episode lengths (hence on the policy) and on `num_envs`:
an evaluation on 8 envs and one on 16 envs with the same seed stream are not the
same episode set. Every eval JSON now records `completed_seeds` (combined from
`ep_stats.seed_lo`/`seed_hi`) together with `outcomes`, `floor_counts`,
`act_counts`, `mean_floor`, `mean_hp`, `mean_max_hp` and `mean_hp_lost`,
computed by committed `evaluate.py` code. Compare policies only at the same
seed stream, episode count and `num_envs`, and use `completed_seeds` to check
overlap when a paired comparison matters. A fixed seed-list panel is future
work. In particular M1's training-time evaluation (8 envs) and standalone dev
evaluation (16 envs) are not the same episode set even though both use seed
stream 900001. Parallel envs can also overshoot the requested episode count
(the M1 dev eval asks for 200 and completes 201).

`--num-threads` is used only by random-mode evaluation; checkpoint-mode
evaluation creates its env with the checkpoint's `num_threads` (normally
unset).

### Seed discipline

Dev seed 900001 was used for training-time evals, diagnostics and checkpoint
selection. Blind seed 900002 was used for the final trained-checkpoint reporting
(the M1/M2/M3 blind commands, run after training). The M0 random combat blind
baseline (seed 900002) was computed during M0, before final reporting: it never
entered training or checkpoint selection, and the trained-checkpoint blind
evals were final-only (controller ruling). No training run used either seed.

### Reward recipe: implementation vs spec §11

The reward actually trained and reported here is the plan's simplified recipe,
not the per-step HP term written in spec §11:

- combat: terminal-only — at the episode-ending step, `+1` for a win, `-1` for a
  death, plus `0.1 * hp / max_hp` (terminal remaining-HP fraction); every
  non-done step pays 0.
- act/run: per-step floor (+0.01), elite (+0.02), boss (+0.1), victory (+1),
  death (-0.1), plus the terminal remaining-HP bonus `0.1 * hp / max_hp` on the
  done step.

Spec §11 specifies a per-step combat term `-0.1 * hp_lost / max_hp` plus
terminal win/death, and lists an HP term (coefficient 0.1) for M2/M3. The plan's
Global Constraints restated the simplified recipe above, and the implementation
follows the plan. Rationale: it keeps combat rewards terminal and makes the run
shaping only floor/elite/boss/win/death plus a terminal HP fraction, avoiding
an extra per-step HP signal. The controller ruling kept the implemented recipe
and did not retrain solely for reward. All trained M1–M3 results use this
simplified recipe; random baselines do not involve reward. Comparisons against
spec §11's per-step recipe are therefore untested. See the M2 note on the
omitted terminal-only-reward control.

## M0 — Environment, soak, and random baseline

### Random baseline: `act1_starter_strong`, combat, ascension 10

The random policy picks one uniformly random legal action slot per env per
decision, seeded from `--seed` with `np.random.default_rng`; 200 episodes and
16 envs per run. Both runs completed `n = 200` episodes. Wilson intervals are
95% (`z = 1.96`); `mean_steps` is decisions (env steps) per completed episode.

| split | seed | n | wins | win_rate | Wilson 95% | mean_steps | mean_hp | mean_hp_lost | outcomes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| dev | 900001 | 200 | 111 | 0.555 | [0.4857, 0.6222] | 16.705 | 20.140 | 55.190 | COMBAT_WON 111, DEATH 89 |
| blind | 900002 | 200 | 107 | 0.535 | [0.4659, 0.6028] | 15.995 | 20.385 | 54.825 | COMBAT_WON 107, DEATH 93 |

`mean_hp` is terminal HP; `mean_hp_lost` sums `events["hp_lost"]` over each
episode. The blind row is the M0 random baseline that used seed 900002 before
final reporting; it was never used for training or checkpoint selection (see
Seed discipline above). Combat episodes all started and ended on floor 1 of
Act 1 (`floor_counts`/`act_counts` are trivial for this milestone).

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
therefore holds the same weights/update as `checkpoint_u0025.pt` (the files are
not claimed byte-identical). No hyperparameter was changed.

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

The training-time evaluation used 8 envs and 100 episodes; the standalone dev
evaluation below used 16 envs and 200 episodes. Both draw on the dev seed stream
900001, but they are not the same episode set (see Evaluation protocol). The
two results agree in rate, not episode-by-episode.

### Standalone dev evaluation

```powershell
.venv\Scripts\python.exe -m ppo_lab.evaluate --checkpoint runs\m1-combat\checkpoint.pt --episodes 200 --seed 900001 --num-envs 16 --out eval\m1_combat_dev.json
```

Took 5.3 s wall-clock on CUDA in the original run; the final evaluation-code
rerun took 4.2 s and reproduced the same numbers (committed as
`eval/m1_combat_dev.json`):

| policy | n | wins | win_rate | Wilson 95% | mean_steps | mean_hp | mean_hp_lost | outcomes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| random baseline (M0) | 200 | 111 | 0.555 | [0.4857, 0.6222] | 16.705 | 20.140 | 55.190 | COMBAT_WON 111, DEATH 89 |
| M1 checkpoint (update 25) | 201 | 200 | 0.995 | [0.9724, 0.9991] | 11.483 | 49.209 | 28.761 | COMBAT_WON 200, DEATH 1 |

`n` is 201 rather than 200 because 16 envs run in parallel and their episode
completions can overshoot the requested count (same accounting as M0). M1 is
+0.440 win_rate over random (unpooled two-proportion z = 12.4, two-sided
p ≈ 2.7e-35; 95% CI for the difference [0.370, 0.510]); the Wilson intervals do
not overlap. Wins are also faster: 11.483 vs 16.705 decisions per episode.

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
  the plan's simplified terminal-only reward (win/death plus terminal HP
  bonus; not spec §11's per-step HP term — see Reward recipe), greedy
  evaluation, and a saturated dev win rate after 25 updates. This establishes that the
  featurizer/model/PPO/reward stack learns the combat task; full-run learning
  (M2) and any generalization claim need the planned run/episode work. The
  stop at the evaluated update-25 checkpoint (29 updates logged) leaves the
  training curve truncated, so the run cannot
  speak to over-training or long-horizon stability.

## M2 — Act PPO training (`m2-act`)

Env configuration: `episode=act`, `sampler=act1_starter_strong`,
`ascension=0`, `decision_cap=6000`, `turn_cap=200`; `SpireEnv` explicitly sets
`final_act=false`, `neow_fraction=0.0` and `neow_ascension=0` for act episodes,
so an act episode cannot start at Neow. An episode is one act starting in Act 1
(all sampled completions below have `act=1`); it ends with `ACT_END` after the
Act 1 boss at floor 17 or with `DEATH`. Training seed 0; dev evaluation seed
900001; the blind seed 900002 was used only for the final trained-checkpoint
blind evaluation, with no tuning. The model was trained from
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

Took 8.0 s wall-clock on CUDA in the original run; the final evaluation-code
rerun took 7.9 s and reproduced the same numbers (committed as
`eval/m2_act_dev.json`). The random-policy act baseline is now a committed eval
too:

```powershell
.venv\Scripts\python.exe -m ppo_lab.evaluate --random --episode act --sampler act1_starter_strong --ascension 0 --episodes 50 --seed 900001 --num-envs 8 --out eval\dev_random_act.json
```

| policy | n | wins | win_rate | Wilson 95% | mean_steps | mean_floor | mean_hp | mean_hp_lost | outcomes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| random (act, dev seed) | 50 | 0 | 0.000 | [0.0000, 0.0714] | 53.140 | 4.38 | 0.00 | 95.94 | DEATH 50 |
| M2 checkpoint (update 50) | 50 | 1 | 0.020 | [0.0035, 0.1050] | 104.160 | 12.58 | 0.48 | 149.96 | ACT_END 1, DEATH 49 |

At n=50 the win-rate difference from random is not statistically significant
(the 95% Wilson intervals overlap widely); the M2 checkpoint does take about
twice as many decisions per episode and reaches much higher terminal floors.

### Episode completion diagnostics

These are now fields of the committed eval JSONs produced by `evaluate.py`
(dev seed 900001, 50 episodes, 8 envs; same config as the standalone eval).
The update-25 checkpoint is also committed as `eval/m2_act_dev_u0025.json`:

| eval (checkpoint) | n | outcomes | mean_floor | mean_hp | mean_hp_lost | mean_steps |
| --- | --- | --- | --- | --- | --- | --- |
| update 25 (`m2_act_dev_u0025.json`) | 50 | DEATH 50 | 11.16 | 0.00 | 138.32 | 98.00 |
| update 50 (`m2_act_dev.json`) | 50 | ACT_END 1, DEATH 49 | 12.58 | 0.48 | 149.96 | 104.16 |
| random act (`dev_random_act.json`) | 50 | DEATH 50 | 4.38 | 0.00 | 95.94 | 53.14 |

No episode hit a truncation (`DECISION_CAP` / `TURN_CAP`); every completion was
a death or an act-end. Terminal floors at update 25 were 6–16, with 15/50
ending at floor 16 (`floor_counts` in the JSON); at update 50 they were 6–17,
with 21/50 ending at floor 16 and the single ACT_END at floor 17. The random
baseline ended on floors 1–12 (14/50 at floor 1) and never reached floor 13.
Floor 16 is the Act 1 boss floor; the act's `ACT_END` is recorded at floor 17,
so a floor-16 death is consistent with dying to the Act 1 boss.

### Diagnostics and notes

- **Numerically healthy, but no win learning.** PPO diagnostics (KL, clip
  fraction, value fit, finite parameters/metrics, `epochs_run`) stayed normal
  throughout; the failure to finish the act is not a numerical blow-up. The
  policy clearly improved progress over random (terminal floors and mean steps
  above), but the win signal stayed at about noise level: 1/1,159 training
  episodes and 1/50 dev episodes.
- **Likely cause (untested hypothesis).** The dense `run` reward paid for floors, elites and bosses
  (floor 0.01, elite 0.02, boss 0.1) while the terminal win bonus is 1.0 and
  was almost never collected; the policy moved to the end of the act (floor 16)
  and died there. Winning required crossing the act-boss fight, which the sparse
  win signal did not teach in 50 updates. This is consistent with the contrast
  to M1, where combat-only episodes had an early dense win signal. This diagnosis
  is not tested: spec §6's M2 acceptance comparison against the M1
  unshaped-reward recipe (a terminal-only-reward control for act episodes) was
  not run, and the controller budget ruling omitted it. The implemented reward
  is also the plan's simplified recipe, not spec §11's per-step HP term (see
  Reward recipe).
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

## M3 — Run PPO training (`m3-run`, rerun at true A0)

**Correction.** The first M3 run (at commit `0b92acb`) was not an A0 run:
`SpireEnv._engine_config` set `neow_fraction: 1.0` but omitted
`neow_ascension`, so the engine drew each Neow start's ascension from its default
`[0, 20]` by episode seed (for example, an 8-env reset at seed 900001 produced
seven A20 and one A0). Those results and artifacts are superseded and are not
A0 results. `env.py` now sets `sts["neow_ascension"] = cfg.ascension` (and writes
the gameplay-affecting engine defaults explicitly); a committed regression test
asserts the effective `scalars.ascension` after reset for combat, act, and run
episodes. The run below is the rerun at true A0 with the fixed code (commit
`3238900`).

Env configuration: `episode=run`, `sampler=act1_starter_strong`, `ascension=0`,
`decision_cap=6000`, `turn_cap=200`. `SpireEnv` sets `neow_fraction=1.0`,
`neow_ascension=0`, `final_act=true`, so every episode starts at Neow at A0 and
a winning run is supposed to continue through Act 4 to the Heart. The engine
(1.6.0, schema 2.1) accepted this config; every reset observed
`scalars.ascension == 0`. Training seed 0, dev evaluation seed 900001.

The run initializes from `runs/m2-act/checkpoint.pt` (M2 update 50) through
strict `load_state_dict`. Run and act episodes share `ACT_TABLES` (521
tokens/env), so the state dict loaded with no shape mismatch.

### Commands and timing

The brief's planned command called for 100 updates with `--minibatch-size 2048`.
The controller capped this rerun at 50 updates and, per the 8 GiB GPU ruling,
prescribed `--minibatch-size 1024`. Actual command:

```powershell
.venv\Scripts\python.exe -m ppo_lab.train --run-name m3-run --episode run --sampler act1_starter_strong --ascension 0 --updates 50 --num-envs 8 --rollout-steps 128 --minibatch-size 1024 --epochs 4 --lr 3e-4 --gamma 0.999 --lam 0.95 --eval-every 25 --eval-episodes 10 --eval-envs 4 --eval-seed 900001 --save-every 25 --init-from runs\m2-act\checkpoint.pt --device auto
```

It ran 19:13:49–19:23:55 on 2026-12-17: **606.6 s (10m06.6s)** for 50 updates
including the two training-time evaluations, i.e. **~12.1 s/update** at 1,024
samples per update. That is 51,200 env decisions, 459 training episodes, and
~84 env decisions/s. `--device auto` resolved to CUDA; no OOM occurred.
`runs/m3-run/config.json` records the run metadata: git commit
`3238900b177a736f857208bf7044623bf9335235` (clean), `self-sts-engine` 1.6.0,
schema 2.1 hash `7e56c7256371a200` / static digest `7b9c48c0aa9c2aa3`, Python
3.15.2 / torch 2.15.0+cu132 / numpy 2.5.4, the full explicit engine config
(including `neow_ascension: 0` and `final_act: true`), the 12 feature tables, and
the effective ModelConfig/RewardConfig/PPOConfig.

- **Minibatch.** 8 envs × 128 rollout steps = 1,024 transitions per update, so
  `--minibatch-size 1024` is one minibatch per epoch (4 gradient steps per
  update). The original brief's 2048 was reduced to 1024 per the GPU ruling (the
  same choice as M2); no other hyperparameter changed relative to the brief.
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
| 1–5 | 0.000 | 0.822 | 0.00374 | 0.0346 | 0.000984 | 0.681 | 98.11 |
| 6–10 | 0.000 | 0.789 | 0.000767 | 0.00811 | 0.000200 | 0.534 | 103.75 |
| 11–15 | 0.000 | 0.844 | 0.00147 | 0.0140 | 0.000233 | 0.642 | 105.14 |
| 16–20 | 0.000 | 0.880 | 0.00262 | 0.0324 | 0.000286 | 0.504 | 109.71 |
| 21–25 | 0.000 | 0.861 | 0.00239 | 0.0282 | 0.000229 | 0.721 | 108.90 |
| 26–30 | 0.000 | 0.800 | 0.00110 | 0.0141 | 0.000323 | 0.491 | 109.93 |
| 31–35 | 0.000 | 0.790 | 0.00346 | 0.0427 | 0.000386 | 0.401 | 111.00 |
| 36–40 | 0.000 | 0.696 | 0.00129 | 0.0135 | 0.000233 | 0.690 | 110.59 |
| 41–45 | 0.000 | 0.693 | 0.00143 | 0.0155 | 0.000271 | 0.651 | 111.26 |
| 46–50 | 0.000 | 0.715 | 0.00262 | 0.0220 | 0.000180 | 0.760 | 111.36 |

- First update: train_win_rate 0.000, entropy 0.767, value_loss 0.00361,
  explained_variance 0.782, train_mean_steps 94.625. Final recorded (update
  50): train_win_rate 0.000, entropy 0.772, approx_kl 0.00180, value_loss
  0.000192, explained_variance 0.794, train_mean_steps 111.187.
- **No win in training:** `train_wins = 0` after all 459 completed training
  episodes; `train_win_rate` was 0.000 at every one of the 50 updates.
  `train_mean_steps` rose from 94.6 (update 1) to 111.2 (update 50) and stayed
  in 94.6–111.5 (window means): the policy learned to survive longer and
  progress further, but did not finish a run in training.
- No non-finite metrics or parameters; `epochs_run` was 4.0 every update (no
  early KL stop). approx_kl stayed in [0.000378, 0.0113], well under the
  `max_kl=0.05` threshold; clip_frac stayed in [0.000977, 0.0869]. Entropy
  started at 0.767, peaked at 0.916 (update 17), reached a minimum of 0.633
  (update 39), and ended at 0.772; there was no entropy collapse. Value loss
  fell from 0.00361 to 0.000192 (minimum 0.000138 at update 49); explained
  variance started at 0.782, had a minimum of −0.119 (update 34) and a maximum
  of 0.880 (update 40), and ended at 0.794. The PPO diagnostics are healthy;
  the failure is not numerical.

### Periodic training-time evaluation

`runs/m3-run/eval.jsonl` contains two records (eval every 25 updates, greedy,
10 episodes, 4 envs, seed 900001 at updates 25 and 50). The new evaluation code
records these as fields too:

| update | n | wins | win_rate | Wilson 95% | mean_steps | outcomes | mean_floor | mean_hp | mean_hp_lost |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 25 | 10 | 0 | 0.000 | [0.0000, 0.2775] | 94.40 | DEATH 10 | 9.80 | 0.00 | 144.00 |
| 50 | 10 | 0 | 0.000 | [0.0000, 0.2775] | 108.90 | DEATH 10 | 11.30 | 0.00 | 150.90 |

### Standalone dev evaluation

The designated dev panel (10 episodes, 4 envs, seed 900001) reproduced the
update-50 training-time record, as expected for the same 10-episode/4-env seed
stream:

```powershell
.venv\Scripts\python.exe -m ppo_lab.evaluate --checkpoint runs\m3-run\checkpoint.pt --episodes 10 --seed 900001 --num-envs 4 --out eval\m3_run_dev.json
```

Took 5.0 s wall-clock on CUDA in the final rerun. Result (committed as
`eval/m3_run_dev.json`):

| policy | n | wins | win_rate | Wilson 95% | mean_steps | outcomes | mean_floor | mean_hp | mean_hp_lost |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| M3 checkpoint (update 50) | 10 | 0 | 0.000 | [0.0000, 0.2775] | 108.900 | DEATH 10 | 11.30 | 0.00 | 150.90 |

For a matched 50-episode comparison (same seed stream, episode count and 8
envs), the M3 checkpoint and the A0 random-run baseline are both committed:

```powershell
.venv\Scripts\python.exe -m ppo_lab.evaluate --checkpoint runs\m3-run\checkpoint.pt --episodes 50 --seed 900001 --num-envs 8 --out eval\m3_run_dev_50.json
.venv\Scripts\python.exe -m ppo_lab.evaluate --random --episode run --sampler act1_starter_strong --ascension 0 --episodes 50 --seed 900001 --num-envs 8 --out eval\dev_random_run.json
```

| policy | n | wins | win_rate | Wilson 95% | mean_steps | outcomes | mean_floor | mean_hp | mean_hp_lost |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| random run (A0, dev seed) | 50 | 0 | 0.000 | [0.0000, 0.0714] | 65.160 | DEATH 50 | 5.14 | 0.00 | 94.44 |
| M3 checkpoint (update 50) | 50 | 0 | 0.000 | [0.0000, 0.0714] | 108.620 | DEATH 50 | 11.90 | 0.00 | 139.10 |

At n=50 both win rates are 0/50 (Wilson [0.0000, 0.0714]); the checkpoint
reaches higher terminal floors (mean 11.90 vs 5.14) and takes more decisions
(108.62 vs 65.16). This 50-vs-50 comparison replaces the earlier mixed
10-episode-vs-50-episode mean-step comparison; both sides now use the same
seed stream, episode count and `num_envs`. It is still a seed-stream panel, so
the completed episode sets are not identical (`completed_seeds` in the JSONs);
the win counts and floor progress are the reported quantities.

### Episode completion diagnostics

Because `evaluate.py` now records outcomes, terminal floors, HP and completed
seeds, no uncommitted one-off diagnostic is needed. Dev seed 900001 (except the
blind row); the two 50-episode rows use 8 envs, the 10-episode rows use 4 envs:

| eval (checkpoint) | n | envs | outcomes | mean_floor | mean_hp | mean_max_hp | mean_hp_lost | mean_steps |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| update 25, 50 eps (`m3_run_dev_u0025.json`) | 50 | 8 | DEATH 50 | 11.82 | 0.00 | 81.90 | 139.60 | 111.24 |
| update 50, 50 eps (`m3_run_dev_50.json`) | 50 | 8 | DEATH 50 | 11.90 | 0.00 | 80.70 | 139.10 | 108.62 |
| update 50, dev panel (`m3_run_dev.json`) | 10 | 4 | DEATH 10 | 11.30 | 0.00 | 87.00 | 150.90 | 108.90 |
| update 50, blind panel (`blind_m3_run.json`, seed 900002) | 10 | 4 | DEATH 10 | 12.20 | 0.00 | 81.40 | 147.30 | 117.70 |
| random A0 run (`dev_random_run.json`) | 50 | 8 | DEATH 50 | 5.14 | 0.00 | 80.52 | 94.44 | 65.16 |

Terminal-floor counts (`floor_counts`): update 25 (50 eps) `{5: 1, 6: 8, 7: 2,
8: 3, 10: 5, 11: 3, 12: 2, 13: 5, 14: 6, 16: 14, 20: 1}`; update 50 (50 eps)
`{4: 1, 6: 7, 7: 6, 10: 2, 11: 5, 12: 2, 13: 4, 14: 6, 16: 17}`; update 50 dev
panel `{6: 1, 7: 2, 11: 3, 14: 2, 16: 2}`; blind `{6: 1, 7: 2, 11: 1, 13: 1,
14: 1, 16: 4}`; random A0 `{1: 4, 2: 4, 3: 10, 4: 5, 5: 4, 6: 11, 7: 5, 8: 1,
10: 3, 11: 2, 14: 1}`.

- No update-50 dev or blind completion was truncated (`DECISION_CAP` /
  `TURN_CAP`); every completion was a DEATH in Act 1. The update-50 50-episode
  dev diagnostic died at floor 16 in 17/50 episodes (the Act 1 boss floor; a
  win records `ACT_END` at floor 17), versus 14/50 at update 25; the random A0
  baseline reached floor 14 at most and died at floor 5.14 on average.
- One update-25 50-episode diagnostic episode did leave Act 1: `act_counts` is
  `{1: 49, 2: 1}` and one death was at Act 2 floor 20. All update-50 10- and
  50-episode dev/blind completions were Act 1 deaths, so the checkpoint evaluated
  at update 50 did not beat the Act 1 boss on those panels.

### Diagnostics and notes

- **Negative result, no gate.** M3 has no win-rate gate per the controller
  ruling; the measured result is 0/10 dev, 0/10 blind, 0/459 training episodes,
  and 0/50 on the matched dev diagnostic. The update-50 checkpoint did not
  complete a run; the M3 acceptance criterion "agent can complete a whole run"
  was not met. This is recorded as a negative result rather than hidden.
- **Where it fails.** At update 50, all dev/blind completions died in Act 1,
  most often at floor 16 (the Act 1 boss floor); the update-25 50-episode
  diagnostic shows one episode crossing to Act 2 and dying at floor 20. The
  bottleneck is still the Act 1 boss and the long-horizon credit assignment
  behind it; switching to run episodes did not solve it. Because the reported
  update-50 completions never beat the Act 1 boss, the boss reward (`+0.1`),
  Act 2/3 rewards and the `+1.0` victory are almost never collected; the policy
  mostly sees Act 1 floor/elite shaping and the death penalty.
- **Likely causes (untested hypotheses).** Sparse terminal win signal against
  dense floor/elite/boss shaping mostly collected inside Act 1; the boss reward
  sits behind a fight the policy usually cannot win; the brief's run command
  uses 8 envs (51,200 env decisions) versus M2's 16 envs (102,400) in the same
  50 updates; and the implemented reward is the simplified recipe, not spec
  §11's per-step HP term. Nothing in the PPO diagnostics (KL, clip, entropy,
  value fit, finite parameters) points to a numerical or optimizer problem.
- **Budget.** The 50-update cap was hit at ~12.1 s/update; the intended
  100-update run would have taken ~20 min, so the cap (not wall-clock) ended the
  run. `train_mean_steps` plateaued around 110 across the run, which is why
  stopping at the cap rather than continuing was acceptable under the ruling.
- **Blind discipline.** Dev seed 900001 was used for the training-time evals,
  diagnostics and standalone dev evals. Seed 900002 was used for the final
  trained-checkpoint blind evaluations after training and for the M0 random
  combat baseline disclosed in Seed discipline; no blind result was used for
  tuning or selection. In particular, it is not true that 900002 appears only
  in the final blind commands: the M0 baseline is the disclosed exception.

### Final blind evaluations

All three blind trained-checkpoint commands were run after training finished,
with the final checkpoints, on 2026-12-17. Timing from the final-code rerun:
M1 4.1 s (200 episodes, 16 envs), M2 7.9 s (50 episodes, 8 envs), M3 5.1 s
(10 episodes, 4 envs).

```powershell
.venv\Scripts\python.exe -m ppo_lab.evaluate --checkpoint runs\m1-combat\checkpoint.pt --episodes 200 --seed 900002 --num-envs 16 --out eval\blind_m1_combat.json
.venv\Scripts\python.exe -m ppo_lab.evaluate --checkpoint runs\m2-act\checkpoint.pt --episodes 50 --seed 900002 --num-envs 8 --out eval\blind_m2_act.json
.venv\Scripts\python.exe -m ppo_lab.evaluate --checkpoint runs\m3-run\checkpoint.pt --episodes 10 --seed 900002 --num-envs 4 --out eval\blind_m3_run.json
```

Committed results (`eval/blind_m1_combat.json`, `eval/blind_m2_act.json`,
`eval/blind_m3_run.json`):

| policy | n | wins | win_rate | Wilson 95% | mean_steps | outcomes | mean_floor | mean_hp_lost |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| M1 combat (blind) | 201 | 200 | 0.995 | [0.9724, 0.9991] | 11.652 | COMBAT_WON 200, DEATH 1 | 1.00 | 29.03 |
| M2 act (blind) | 50 | 1 | 0.020 | [0.0035, 0.1050] | 107.660 | ACT_END 1, DEATH 49 | 12.60 | 152.86 |
| M3 run (blind) | 10 | 0 | 0.000 | [0.0000, 0.2775] | 117.700 | DEATH 10 | 12.20 | 147.30 |

- Blind M1/M2 match dev closely (M1 200/201 and 0.995, M2 1/50 and 0.020, same
  win counts), so the dev panels did not overstate the learned policies.
  Blind M3 is 0/10 and its 50-episode dev diagnostic is 0/50: the negative
  result generalizes, and at n=10 the Wilson interval [0.000, 0.278] still
  includes any win rate below ~28%.

## Summary — M0 to M3

All rates are greedy evaluation wins / completed episodes with 95% Wilson
intervals. `n` can exceed the requested episode count because parallel envs
overshoot. Dev seed 900001, blind seed 900002; M0 random policies pick uniformly
random legal actions.

| milestone | env config | checkpoint | dev (n, wins, rate, Wilson) | blind (n, wins, rate, Wilson) |
| --- | --- | --- | --- | --- |
| M0 random | combat, A10 | — | 200, 111, 0.555, [0.4857, 0.6222] | 200, 107, 0.535, [0.4659, 0.6028] |
| M1 combat PPO | combat, A10, 32 envs, evaluated checkpoint update 25 (29 updates logged) | update 25 | 201, 200, 0.995, [0.9724, 0.9991] | 201, 200, 0.995, [0.9724, 0.9991] |
| M2 act PPO | act, A0, 16 envs, 50 updates | update 50 | 50, 1, 0.020, [0.0035, 0.1050] | 50, 1, 0.020, [0.0035, 0.1050] |
| M3 run PPO (A0 rerun) | run, A0, 8 envs, 50 updates | update 50 | 10, 0, 0.000, [0.0000, 0.2775] | 10, 0, 0.000, [0.0000, 0.2775] |

M3 is the rerun at true A0 after the `neow_ascension` fix; the earlier
mixed-ascension M3 run is superseded and its numbers are not A0 results. On the
matched M3 dev diagnostic (50 episodes, 8 envs, A0), the update-50 checkpoint
and the random-run baseline are both 0/50 (Wilson [0.0000, 0.0714]); the
checkpoint's mean terminal floor is 11.90 vs 5.14 for random. Training-time dev
evaluations (the panels used for selection) and the committed dev diagnostics
(including the M2/M3 update-25 and 50-episode panels and the A0 random baselines)
are in the per-milestone sections above.

### Overall verdict and remaining problems

- The stack (schema-driven entity featurizer, entity transformer with pointer
  action head, masked categorical PPO with GAE and truncation bootstrap, the
  plan's simplified reward, evaluation with Wilson intervals) works and is numerically
  stable through the executed runs at all three episode granularities
  (29 updates for M1, 50 each for M2/M3). On combat
  it learns a near-perfect policy (M1); on act and run it learns to progress
  further than random (longer episodes, higher terminal floors) but does not
  learn to win reliably, and its win rates are indistinguishable from random at the
  sample sizes tested (M2 and M3). M2 and M3 show the same bottleneck: the
  Act 1 boss fight, and the sparse win signal behind it. In the A0 M3 rerun one
  update-25 50-episode diagnostic reached Act 2 (died at floor 20), but all
  update-50 dev/blind completions were Act 1 deaths (17/50 at the boss floor 16
  on the 50-episode dev diagnostic).
- The remaining work is credit assignment/exploration at the boss, not the
  featurizer/model/PPO machinery: e.g. more updates (the 50-update cap was a
  budget choice, not a plateau proven by the curve), larger sample counts,
  curriculum/self-play-style warm starts that reach the boss more often, reward
  reshaping aimed at boss progress, or longer gamma/GAE tuning. Any such change
  should keep the dev/blind seed split and re-evaluate with the same seed
  streams, episode counts and `num_envs` (check `completed_seeds` for overlap).
- M3 did not change the engine or the model/feature architecture; the only
  deviations from the brief's command were the 50-update cap (controller
  ruling), `--minibatch-size 1024` (per the 8 GiB GPU ruling, the same as M2),
  the rerun itself at true A0 after the `neow_ascension` fix, and the extra
  committed dev diagnostics (50-episode M2/M3 panels, update-25 diagnostics, and
  the random-run/random-act baselines) used for this report.
