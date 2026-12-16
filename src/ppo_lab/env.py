"""SpireEnv: a thin numpy wrapper over ``sts_env.VecEnv``'s ring and final pool.

Each call to :meth:`SpireEnv.reset` / :meth:`SpireEnv.step` copies the engine's
current ring slot into plain Python/numpy objects, so callers never hold a view
into the double-buffered ring. When an episode truncates, the pre-reset final
observation is copied out of the final pool into ``StepBatch.final_obs``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class EnvConfig:
    num_envs: int = 32
    num_threads: int | None = None
    seed: int = 0
    episode: str = "combat"
    ascension: int = 0
    sampler: str = "act1_starter_strong"
    decision_cap: int = 6000
    turn_cap: int = 200


@dataclass
class ObsBatch:
    obs: dict[str, np.ndarray]
    mask: np.ndarray


@dataclass
class StepBatch:
    obs: dict[str, np.ndarray]
    mask: np.ndarray
    events: dict[str, np.ndarray]
    ep_stats: dict[str, np.ndarray]
    terminated: np.ndarray
    truncated: np.ndarray
    bootstrap_ok: np.ndarray
    final_obs: dict[str, np.ndarray] | None


def _engine_config(cfg: EnvConfig) -> dict[str, Any]:
    """Translate an :class:`EnvConfig` into the engine's config dict."""
    sts: dict[str, Any] = {
        "sampler": cfg.sampler,
        "episode": cfg.episode,
        "ascension": cfg.ascension,
    }
    if cfg.episode == "act":
        # Schema 1.16+ leaves the final act on for act/run episodes; the project
        # stops at Act 3, so turn it off explicitly.
        sts["final_act"] = False
    elif cfg.episode == "run":
        # A run episode starts at Neow.
        sts["neow_fraction"] = 1.0
    return {
        "decision_cap": cfg.decision_cap,
        "turn_cap": cfg.turn_cap,
        "sts": sts,
    }


class SpireEnv:
    """Batched Slay the Spire environment with copied, schema-driven batches."""

    def __init__(self, cfg: EnvConfig):
        import sts_env

        self.cfg = cfg
        self.num_envs = cfg.num_envs
        self._env = sts_env.VecEnv(
            cfg.num_envs,
            num_threads=cfg.num_threads,
            seed=cfg.seed,
            config=_engine_config(cfg),
        )
        self.schema = self._env.schema()
        self.action_layout = self._env.action_layout()
        self.static_tables = self._env.static_tables()
        self._ring = self._env.alloc_ring(2)
        self._final = self._env.alloc_final_pool()
        self._slot = 0

    def _read_obs(self, slot: int) -> tuple[dict[str, np.ndarray], np.ndarray]:
        obs = {
            name: np.array(self._ring[name][slot], copy=True)
            for name in self.schema.obs_tables
            if name != "mask"
        }
        mask = np.array(self._ring["mask"][slot], dtype=bool, copy=True)
        return obs, mask

    def _read_columns(self, table: str, slot: int) -> dict[str, np.ndarray]:
        data = self._ring[table][slot]
        return {
            col.name: np.array(data[:, col.offset], copy=True)
            for col in self.schema[table].columns
            if col.name
        }

    def reset(self) -> ObsBatch:
        """Starts a new episode in every env and returns its first observations."""
        self._env.reset(out_slot=0)
        self._slot = 0
        obs, mask = self._read_obs(0)
        return ObsBatch(obs, mask)

    def step(self, actions: np.ndarray) -> StepBatch:
        """Steps every env with one action each, returning copies of the next slot."""
        slot = 1 - self._slot
        self._env.step(actions, out_slot=slot)
        self._slot = slot

        obs, mask = self._read_obs(slot)
        events = self._read_columns("events", slot)
        ep_stats = self._read_columns("ep_stats", slot)
        terminated = np.array(self._ring["terminated"][slot], dtype=bool, copy=True)
        truncated = np.array(self._ring["truncated"][slot], dtype=bool, copy=True)

        valid_env = np.zeros(self.num_envs, dtype=bool)
        valid_rows: np.ndarray | None = None
        fb = None
        if truncated.any():
            fb = self._env.gather_final(slots=slice(slot, slot + 1))
            valid_rows = np.asarray(fb.valid, dtype=bool)
            valid_env[fb.env[valid_rows]] = True
        bootstrap_ok = truncated & valid_env

        final_obs: dict[str, np.ndarray] | None = None
        if bootstrap_ok.any():
            assert fb is not None and valid_rows is not None
            final_obs = {
                name: np.zeros(
                    (self.num_envs, *self.schema.tables[name].shape),
                    dtype=self.schema.tables[name].dtype,
                )
                for name in obs
            }
            envs = fb.env[valid_rows]
            for name in final_obs:
                final_obs[name][envs] = fb.obs[name][valid_rows]

        return StepBatch(
            obs=obs,
            mask=mask,
            events=events,
            ep_stats=ep_stats,
            terminated=terminated,
            truncated=truncated,
            bootstrap_ok=bootstrap_ok,
            final_obs=final_obs,
        )

    def close(self) -> None:
        """Releases the engine and its buffers (idempotent)."""
        if self._env is None:
            return
        self._env.pool_shrink(0)
        self._env = None
        self._ring = None
        self._final = None
