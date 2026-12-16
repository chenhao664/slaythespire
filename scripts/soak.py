"""Stepping soak over the real ``sts_env`` engine (M0 acceptance).

Runs 10,000 batched steps with uniformly random legal actions over 8 envs and
prints the number of completed episodes plus the engine's error count. Exits
non-zero when the engine reported any error.

    .venv\\Scripts\\python.exe scripts\\soak.py
"""

from __future__ import annotations

import sys

import numpy as np

from ppo_lab.env import EnvConfig, ObsBatch, SpireEnv

STEPS = 10000


def main() -> int:
    env = SpireEnv(EnvConfig(num_envs=8, num_threads=2, seed=123))
    engine_errors = 0
    try:
        batch = env.reset()
        rng = np.random.default_rng(123)
        completed = 0
        for _ in range(STEPS):
            actions = np.asarray(
                [rng.choice(np.flatnonzero(row)) for row in batch.mask],
                dtype=np.int32,
            )
            step = env.step(actions)
            completed += int(np.count_nonzero(step.terminated | step.truncated))
            batch = ObsBatch(step.obs, step.mask)
        # SpireEnv has no public pass-through yet; read the engine counter
        # before close() releases it.
        engine_errors = env._env.engine_errors
    finally:
        env.close()
    print(
        f"soak: steps={STEPS} envs={env.cfg.num_envs} "
        f"completed_episodes={completed} engine_errors={engine_errors}"
    )
    return 0 if engine_errors == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
