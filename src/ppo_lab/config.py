"""Training configuration and the factories that build env/reward/model objects.

``TrainConfig`` holds every training-time knob (task 8). The ``make_*`` helpers
translate it into the concrete objects the training and evaluation loops need,
so that ``train.py`` and ``evaluate.py`` never hard-code defaults themselves.
"""

from __future__ import annotations

from dataclasses import dataclass

from ppo_lab.env import EnvConfig
from ppo_lab.featurize import ACT_TABLES, COMBAT_TABLES, FeatureSpec
from ppo_lab.model import ModelConfig, PolicyValue
from ppo_lab.reward import RewardConfig


@dataclass(frozen=True)
class TrainConfig:
    """One training run's full configuration (CLI defaults live here)."""

    run_name: str = "run"
    run_dir: str = "runs"
    seed: int = 0
    device: str = "auto"
    num_envs: int = 32
    num_threads: int | None = None
    rollout_steps: int = 128
    updates: int = 100
    minibatch_size: int = 2048
    epochs: int = 4
    lr: float = 3e-4
    gamma: float = 0.99
    lam: float = 0.95
    clip: float = 0.2
    entropy_coef: float = 0.01
    value_coef: float = 0.5
    max_grad_norm: float = 0.5
    max_kl: float = 0.05
    episode: str = "combat"
    sampler: str = "act1_starter_strong"
    ascension: int = 10
    decision_cap: int = 6000
    turn_cap: int = 200
    eval_every: int = 0
    eval_episodes: int = 100
    eval_envs: int = 8
    eval_seed: int = 900001
    save_every: int = 0
    init_from: str = ""


def make_env_config(
    cfg: TrainConfig, seed: int | None = None, num_envs: int | None = None
) -> EnvConfig:
    """Build the :class:`EnvConfig` for training/evaluation.

    ``seed`` and ``num_envs`` override the training values (evaluation uses its
    own fixed seed and a smaller env count).
    """
    return EnvConfig(
        num_envs=cfg.num_envs if num_envs is None else num_envs,
        num_threads=cfg.num_threads,
        seed=cfg.seed if seed is None else seed,
        episode=cfg.episode,
        ascension=cfg.ascension,
        sampler=cfg.sampler,
        decision_cap=cfg.decision_cap,
        turn_cap=cfg.turn_cap,
    )


def make_feature_spec(cfg: TrainConfig) -> FeatureSpec:
    """Combat episodes see combat tables; act/run episodes also see map data."""
    if cfg.episode == "combat":
        return FeatureSpec(COMBAT_TABLES)
    return FeatureSpec(ACT_TABLES)


def make_reward_config(cfg: TrainConfig) -> RewardConfig:
    """Combat uses the terminal-only reward; act/run use dense run shaping."""
    if cfg.episode == "combat":
        return RewardConfig(mode="combat", death_penalty=1.0)
    return RewardConfig(mode="run", death_penalty=0.1)


def make_model(cfg: TrainConfig, featurizer) -> PolicyValue:
    """Build the policy/value network for ``featurizer`` with the default size."""
    return PolicyValue(featurizer, ModelConfig())
