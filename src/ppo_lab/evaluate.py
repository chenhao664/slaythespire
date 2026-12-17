"""Greedy/random model evaluation, Wilson intervals, and the evaluation CLI.

``evaluate_model`` plays episodes greedily with a trained policy, while
``evaluate_random`` picks a uniformly random legal action per row; both report
win rate with a 95% Wilson interval, the mean number of decisions per episode,
the outcome/floor distributions, mean terminal floor/HP and HP lost, and the
completed episode seeds. The CLI runs either evaluation and writes the result
as JSON::

    python -m ppo_lab.evaluate --random --episode combat \
        --sampler act1_starter_strong --ascension 10 --episodes 200 \
        --seed 900001 --num-envs 16 --out eval/dev_random_combat.json
    python -m ppo_lab.evaluate --checkpoint runs/x/checkpoint.pt \
        --episodes 100 --seed 900002 --num-envs 8 --out eval/y.json
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch

from ppo_lab.config import (
    TrainConfig,
    make_env_config,
    make_feature_spec,
    make_model,
)
from ppo_lab.env import EnvConfig, ObsBatch, SpireEnv
from ppo_lab.featurize import Featurizer, to_device
from ppo_lab.ppo import greedy_actions

if TYPE_CHECKING:
    from ppo_lab.model import PolicyValue

# A single env may not accumulate more decisions than this in one episode; the
# engine's own decision/turn caps make hitting it a sign of a broken episode.
MAX_ENV_DECISIONS = 2_000_000


def wilson_interval(wins: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for ``wins`` successes out of ``n`` trials.

    Both bounds are clamped to ``[0, 1]``. ``n <= 0`` (and an impossible
    ``wins`` count) raises :class:`ValueError`.
    """
    if n <= 0:
        raise ValueError(f"n must be positive, got {n}")
    if wins < 0 or wins > n:
        raise ValueError(f"wins must be in [0, n], got wins={wins}, n={n}")
    p = wins / n
    z2 = z * z
    denominator = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denominator
    half_width = z / denominator * math.sqrt(p * (1.0 - p) / n + z2 / (4.0 * n * n))
    low = min(1.0, max(0.0, center - half_width))
    high = min(1.0, max(0.0, center + half_width))
    return low, high


def _episode_seed(seed_lo: int, seed_hi: int) -> int:
    """Combine the engine's signed 32-bit seed halves into a uint64 seed."""
    return ((int(seed_hi) & 0xFFFFFFFF) << 32) | (int(seed_lo) & 0xFFFFFFFF)


class _EpisodeAccumulator:
    """Completed-episode counters and the spec-required diagnostics."""

    def __init__(self, outcome_names: list[str]):
        self.outcome_names = outcome_names
        self.n = 0
        self.wins = 0
        self.total_steps = 0
        self.total_floor = 0
        self.total_hp = 0
        self.total_max_hp = 0
        self.total_hp_lost = 0.0
        self.outcomes: dict[str, int] = {}
        self.floor_counts: dict[int, int] = {}
        self.act_counts: dict[int, int] = {}
        self.seeds: list[int] = []


def _summary(totals: _EpisodeAccumulator, episodes: int) -> dict:
    """Assemble the common result dict from completed-episode counters."""
    n = totals.n
    if n <= 0:
        raise RuntimeError("evaluation finished no episodes")
    low, high = wilson_interval(totals.wins, n)
    return {
        "episodes": episodes,
        "n": n,
        "wins": totals.wins,
        "win_rate": totals.wins / n,
        "wilson_low": low,
        "wilson_high": high,
        "mean_steps": totals.total_steps / n,
        "outcomes": {
            name: totals.outcomes[name]
            for name in totals.outcome_names
            if name in totals.outcomes
        },
        "mean_floor": totals.total_floor / n,
        "mean_hp": totals.total_hp / n,
        "mean_max_hp": totals.total_max_hp / n,
        "mean_hp_lost": totals.total_hp_lost / n,
        "floor_counts": {
            str(floor): count for floor, count in sorted(totals.floor_counts.items())
        },
        "act_counts": {
            str(act): count for act, count in sorted(totals.act_counts.items())
        },
        "completed_seeds": sorted(totals.seeds),
    }


def _check_episodes(episodes: int) -> None:
    if episodes <= 0:
        raise ValueError(f"episodes must be positive, got {episodes}")


def _record_dones(
    step,
    env_steps: np.ndarray,
    env_hp_lost: np.ndarray,
    totals: _EpisodeAccumulator,
) -> None:
    """Account completed episodes from an env step and reset their counters."""
    for env_index in np.flatnonzero(step.terminated | step.truncated):
        totals.n += 1
        totals.wins += int(step.ep_stats["win"][env_index])
        totals.total_steps += int(env_steps[env_index])
        totals.total_floor += int(step.ep_stats["floor"][env_index])
        totals.total_hp += int(step.ep_stats["hp"][env_index])
        totals.total_max_hp += int(step.ep_stats["max_hp"][env_index])
        totals.total_hp_lost += float(env_hp_lost[env_index])
        outcome = totals.outcome_names[int(step.ep_stats["outcome"][env_index])]
        totals.outcomes[outcome] = totals.outcomes.get(outcome, 0) + 1
        floor = int(step.ep_stats["floor"][env_index])
        totals.floor_counts[floor] = totals.floor_counts.get(floor, 0) + 1
        act = int(step.ep_stats["act"][env_index])
        totals.act_counts[act] = totals.act_counts.get(act, 0) + 1
        totals.seeds.append(
            _episode_seed(
                step.ep_stats["seed_lo"][env_index],
                step.ep_stats["seed_hi"][env_index],
            )
        )
        env_steps[env_index] = 0
        env_hp_lost[env_index] = 0.0


def _check_safety_cap(env_steps: np.ndarray) -> None:
    """Abort if any env has run past the per-episode decision safety cap."""
    over = np.flatnonzero(env_steps > MAX_ENV_DECISIONS)
    if over.size:
        raise RuntimeError(
            f"env {int(over[0])} accumulated {int(env_steps[over[0]])} decisions "
            f"in one episode (> {MAX_ENV_DECISIONS}); the episode is not ending"
        )


def evaluate_model(
    model: "PolicyValue",
    featurizer: Featurizer,
    env_cfg: EnvConfig,
    episodes: int,
    device: torch.device,
) -> dict:
    """Play ``episodes`` episodes greedily under ``model`` and summarize them.

    The model is moved to ``device`` and switched to eval mode for the run; its
    original training mode is restored on return (even on error). All forward
    passes happen under ``torch.no_grad()``. Episodes run in parallel across
    ``env_cfg.num_envs`` envs, so the actual completed count ``n`` may exceed
    ``episodes``. The mean step count is the number of env decisions per
    completed episode. A per-env decision safety cap raises ``RuntimeError``.
    """
    _check_episodes(episodes)
    was_training = model.training
    env: SpireEnv | None = None
    try:
        model.to(device)
        model.eval()
        env = SpireEnv(env_cfg)
        with torch.no_grad():
            batch = env.reset()
            env_steps = np.zeros(env_cfg.num_envs, dtype=np.int64)
            env_hp_lost = np.zeros(env_cfg.num_envs, dtype=np.float64)
            totals = _EpisodeAccumulator(list(env.schema.enums["outcome"]))
            while totals.n < episodes:
                features = to_device(featurizer.encode(batch.obs), device)
                mask = torch.as_tensor(batch.mask, dtype=torch.bool, device=device)
                logits, _ = model(features, mask)
                actions = greedy_actions(logits, mask).cpu().numpy().astype(np.int32)
                step = env.step(actions)
                env_steps += 1
                env_hp_lost += np.asarray(step.events["hp_lost"], dtype=np.float64)
                _check_safety_cap(env_steps)
                _record_dones(step, env_steps, env_hp_lost, totals)
                batch = ObsBatch(step.obs, step.mask)
        return _summary(totals, episodes)
    finally:
        if env is not None:
            env.close()
        model.train(was_training)


def evaluate_random(env_cfg: EnvConfig, episodes: int) -> dict:
    """Play ``episodes`` episodes with uniformly random legal actions.

    The RNG is seeded from ``env_cfg.seed`` and shared by every env, so the run
    is reproducible for a fixed config. Uses the same completion accounting,
    Wilson interval, step counter, and safety cap as :func:`evaluate_model`.
    """
    _check_episodes(episodes)
    rng = np.random.default_rng(env_cfg.seed)
    env = SpireEnv(env_cfg)
    try:
        batch = env.reset()
        env_steps = np.zeros(env_cfg.num_envs, dtype=np.int64)
        env_hp_lost = np.zeros(env_cfg.num_envs, dtype=np.float64)
        totals = _EpisodeAccumulator(list(env.schema.enums["outcome"]))
        while totals.n < episodes:
            actions = np.asarray(
                [rng.choice(np.flatnonzero(row)) for row in batch.mask],
                dtype=np.int32,
            )
            step = env.step(actions)
            env_steps += 1
            env_hp_lost += np.asarray(step.events["hp_lost"], dtype=np.float64)
            _check_safety_cap(env_steps)
            _record_dones(step, env_steps, env_hp_lost, totals)
            batch = ObsBatch(step.obs, step.mask)
        return _summary(totals, episodes)
    finally:
        env.close()


def _resolve_device(name: str) -> torch.device:
    """``auto`` picks CUDA when available; anything else is passed to torch."""
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def _run_random(args: argparse.Namespace) -> dict:
    env_cfg = EnvConfig(
        num_envs=args.num_envs,
        num_threads=args.num_threads,
        seed=args.seed,
        episode=args.episode,
        ascension=args.ascension,
        sampler=args.sampler,
        decision_cap=args.decision_cap,
        turn_cap=args.turn_cap,
    )
    result = evaluate_random(env_cfg, args.episodes)
    payload = dict(result)
    payload["mode"] = "random"
    payload["config"] = asdict(env_cfg)
    return payload


def _run_checkpoint(args: argparse.Namespace) -> dict:
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = TrainConfig(**ckpt["config"])
    env_cfg = make_env_config(cfg, seed=args.seed, num_envs=args.num_envs)

    # The featurizer needs the engine schema/action layout; the evaluation env
    # itself is created (and closed) inside evaluate_model.
    schema_env = SpireEnv(env_cfg)
    try:
        featurizer = Featurizer(
            schema_env.schema, schema_env.action_layout, make_feature_spec(cfg)
        )
    finally:
        schema_env.close()

    model = make_model(cfg, featurizer)
    model.load_state_dict(ckpt["model"])
    device = _resolve_device(args.device)
    result = evaluate_model(model, featurizer, env_cfg, args.episodes, device)

    payload = dict(result)
    payload["mode"] = "checkpoint"
    payload["checkpoint"] = str(args.checkpoint)
    payload["config"] = asdict(cfg)
    payload["env_config"] = asdict(env_cfg)
    payload["device"] = str(device)
    return payload


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m ppo_lab.evaluate",
        description="Evaluate a random or checkpoint policy on sts_env.",
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--random",
        action="store_true",
        help="evaluate uniformly random legal actions",
    )
    mode.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="evaluate the model saved in a train.py checkpoint",
    )
    parser.add_argument("--episode", default="combat", help="random mode only")
    parser.add_argument(
        "--sampler", default="act1_starter_strong", help="random mode only"
    )
    parser.add_argument("--ascension", type=int, default=10, help="random mode only")
    parser.add_argument(
        "--decision-cap", type=int, default=6000, help="random mode only"
    )
    parser.add_argument("--turn-cap", type=int, default=200, help="random mode only")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=900001)
    parser.add_argument("--num-envs", type=int, default=8)
    parser.add_argument("--num-threads", type=int, default=None)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, cuda:0, ...")
    parser.add_argument("--out", type=Path, default=None, help="JSON output path")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the evaluation CLI; returns 0 (argparse handles usage errors)."""
    args = _build_parser().parse_args(argv)
    if args.random:
        payload = _run_random(args)
    else:
        payload = _run_checkpoint(args)
    text = json.dumps(payload, indent=2)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
