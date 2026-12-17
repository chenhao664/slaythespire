"""Reward shaping for the Slay the Spire PPO agent.

``compute_reward`` turns a step's schema-keyed ``events`` / ``ep_stats`` columns
into one float32 reward per environment.

Two modes are provided:

- ``combat``: terminal-only. A winning episode earns ``win_reward``, a death
  costs ``death_penalty``, and a surviving win additionally earns an HP bonus
  proportional to the remaining HP fraction. Non-done steps pay zero.
- ``run``: dense shaping for full runs. Every step pays for floors, elites,
  bosses, wins, and deaths; a done step also earns the HP bonus.

Required columns (a missing one raises ``KeyError`` naming the column):

- ``combat``: ``events["death"]`` and ``ep_stats["win" | "hp" | "max_hp"]``.
- ``run``: ``events["floor_delta" | "elite_won" | "boss_won" | "victory" | "death"]``
  and ``ep_stats["hp" | "max_hp"]``.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class RewardConfig:
    """Weights for :func:`compute_reward`; defaults are the M2/M3 recipe."""

    mode: str = "combat"
    win_reward: float = 1.0
    death_penalty: float = 1.0
    hp_coef: float = 0.1
    floor_reward: float = 0.01
    elite_reward: float = 0.02
    boss_reward: float = 0.1


def _event(events: Mapping[str, np.ndarray], name: str) -> np.ndarray:
    """Return ``events[name]``, raising a KeyError that names the column."""
    if name not in events:
        raise KeyError(f"events is missing required column {name!r}")
    return events[name]


def _stat(ep_stats: Mapping[str, np.ndarray], name: str) -> np.ndarray:
    """Return ``ep_stats[name]``, raising a KeyError that names the column."""
    if name not in ep_stats:
        raise KeyError(f"ep_stats is missing required column {name!r}")
    return ep_stats[name]


def _hp_term(ep_stats: Mapping[str, np.ndarray], hp_coef: float) -> np.ndarray:
    """Remaining-HP bonus, with ``max_hp`` clamped so it can never divide by 0."""
    hp = _stat(ep_stats, "hp")
    max_hp = _stat(ep_stats, "max_hp")
    return hp_coef * hp / np.maximum(max_hp, 1.0)


def compute_reward(
    events: Mapping[str, np.ndarray],
    ep_stats: Mapping[str, np.ndarray],
    done: np.ndarray,
    cfg: RewardConfig,
) -> np.ndarray:
    """Compute per-environment rewards as a float32 ``[N]`` array."""
    done_f = np.asarray(done, dtype=np.float32)

    if cfg.mode == "combat":
        reward = (
            cfg.win_reward * _stat(ep_stats, "win")
            - cfg.death_penalty * _event(events, "death")
            + _hp_term(ep_stats, cfg.hp_coef)
        ) * done_f
    elif cfg.mode == "run":
        reward = (
            cfg.floor_reward * _event(events, "floor_delta")
            + cfg.elite_reward * _event(events, "elite_won")
            + cfg.boss_reward * _event(events, "boss_won")
            + cfg.win_reward * _event(events, "victory")
            - cfg.death_penalty * _event(events, "death")
            + done_f * _hp_term(ep_stats, cfg.hp_coef)
        )
    else:
        raise ValueError(
            f"unknown reward mode {cfg.mode!r}; expected 'combat' or 'run'"
        )

    return np.asarray(reward, dtype=np.float32)
