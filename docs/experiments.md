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
