"""PPO training loop, JSONL logging, checkpoints, and the training CLI.

``train(cfg)`` keeps one ``SpireEnv`` alive for the whole run. For each update
it samples ``rollout_steps`` batched decisions under the current policy (in
eval mode), computes rewards and GAE against the value of the last observation,
runs ``PPOTrainer.update`` (in train mode), and appends one JSON record to
``<run_dir>/<run_name>/metrics.jsonl``. Periodic greedy evaluation is written to
``eval.jsonl``; checkpoints are written to ``checkpoint.pt`` (periodically and
always once at the end) and, when ``save_every > 0``, to
``checkpoint_u%04d.pt``.

The CLI exposes every :class:`TrainConfig` field as a ``--kebab-case`` flag::

    python -m ppo_lab.train --run-name m1-combat --episode combat \\
        --updates 200 --num-envs 32 --rollout-steps 128 --save-every 25
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import subprocess
from collections import deque
from collections.abc import Mapping
from dataclasses import asdict, fields
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from ppo_lab.config import (
    TrainConfig,
    make_env_config,
    make_feature_spec,
    make_model,
    make_reward_config,
)
from ppo_lab.env import ObsBatch, SpireEnv
from ppo_lab.evaluate import evaluate_model
from ppo_lab.featurize import Featurizer, cat_token_batches, to_device
from ppo_lab.ppo import (
    PPOConfig,
    PPOTrainer,
    Rollout,
    compute_gae,
    masked_distribution,
)
from ppo_lab.reward import compute_reward

if TYPE_CHECKING:
    from ppo_lab.model import PolicyValue

# ``train_win_rate`` and ``train_mean_steps`` summarize the most recent
# completed episodes rather than the whole run.
EPISODE_WINDOW = 1000


def _resolve_device(name: str) -> torch.device:
    """``auto`` picks CUDA when available; anything else is passed to torch."""
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def save_checkpoint(
    path: Path,
    model: PolicyValue,
    optimizer: torch.optim.Optimizer,
    cfg: TrainConfig,
    update: int,
) -> None:
    """Write a resumable checkpoint dict to ``path``, creating parents."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "config": asdict(cfg),
            "update": update,
        },
        path,
    )


def load_checkpoint(path: Path) -> dict:
    """Load a checkpoint written by :func:`save_checkpoint` onto the CPU."""
    return torch.load(Path(path), map_location="cpu", weights_only=False)


def _append_jsonl(path: Path, record: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\n")


def _git_metadata() -> dict[str, Any]:
    """Best-effort git commit and dirty flag; ``None`` when unavailable."""
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain"],
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        ).stdout
    except Exception:
        return {"commit": None, "dirty": None}
    return {"commit": commit or None, "dirty": bool(status.strip())}


def _engine_version() -> str | None:
    """Installed ``self-sts-engine`` distribution version, or ``None``."""
    try:
        from importlib import metadata

        return metadata.version("self-sts-engine")
    except Exception:
        return None


def _run_metadata(
    cfg: TrainConfig,
    env: SpireEnv,
    featurizer: Featurizer,
    model: PolicyValue,
    reward_cfg: Any,
    ppo_cfg: PPOConfig,
) -> dict[str, Any]:
    """Identity of the code, engine, schema and effective configuration."""
    return {
        "git": _git_metadata(),
        "engine": {
            "distribution": "self-sts-engine",
            "version": _engine_version(),
        },
        "schema": {
            "version": [int(part) for part in env.schema.version],
            "schema_hash": str(env.schema.schema_hash),
            "static_digest": str(env.schema.static_digest),
        },
        "versions": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": np.__version__,
        },
        "engine_config": env.engine_config,
        "train_env_config": asdict(
            make_env_config(cfg, num_envs=cfg.num_envs, seed=cfg.seed)
        ),
        "feature_tables": [table.name for table in featurizer.tables],
        "model_config": asdict(model.cfg),
        "reward_config": asdict(reward_cfg),
        "ppo_config": asdict(ppo_cfg),
    }


def _require_finite(metrics: Mapping[str, float], what: str) -> None:
    """Raise ``RuntimeError`` if any returned metric is NaN or infinite."""
    non_finite = [
        f"{name}={value!r}"
        for name, value in metrics.items()
        if not math.isfinite(float(value))
    ]
    if non_finite:
        raise RuntimeError(f"non-finite {what}: " + ", ".join(non_finite))


def _require_finite_parameters(model: torch.nn.Module) -> None:
    """Raise ``RuntimeError`` if any model parameter is NaN or infinite."""
    for name, parameter in model.named_parameters():
        if not bool(torch.isfinite(parameter).all()):
            raise RuntimeError(
                f"non-finite model parameter after PPO update: {name}"
            )


def train(cfg: TrainConfig) -> dict:
    """Run ``cfg.updates`` PPO updates and return the final metrics record.

    The run directory is ``Path(cfg.run_dir) / cfg.run_name``; it receives
    ``config.json``, ``metrics.jsonl`` (one record per update), ``eval.jsonl``
    (one record per scheduled evaluation) and checkpoints. Sampling uses
    ``model.eval()`` and ``torch.no_grad()``; every ``PPOTrainer.update`` runs
    with ``model.train()``. Non-finite PPO metrics or model parameters after an
    update raise ``RuntimeError`` immediately instead of being logged.
    ``cfg.init_from`` is loaded with strict ``load_state_dict`` so incompatible
    weights raise instead of being ignored.
    """
    if cfg.updates <= 0:
        raise ValueError(f"updates must be positive, got {cfg.updates}")
    if cfg.rollout_steps <= 0:
        raise ValueError(f"rollout_steps must be positive, got {cfg.rollout_steps}")

    torch.manual_seed(cfg.seed)
    device = _resolve_device(cfg.device)
    num_envs = cfg.num_envs
    env = SpireEnv(make_env_config(cfg, num_envs=num_envs, seed=cfg.seed))
    try:
        featurizer = Featurizer(
            env.schema, env.action_layout, make_feature_spec(cfg)
        )
        model = make_model(cfg, featurizer).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)
        if cfg.init_from:
            ckpt = load_checkpoint(Path(cfg.init_from))
            model.load_state_dict(ckpt["model"])

        reward_cfg = make_reward_config(cfg)
        ppo_cfg = PPOConfig(
            gamma=cfg.gamma,
            lam=cfg.lam,
            clip=cfg.clip,
            epochs=cfg.epochs,
            minibatch_size=cfg.minibatch_size,
            lr=cfg.lr,
            entropy_coef=cfg.entropy_coef,
            value_coef=cfg.value_coef,
            max_grad_norm=cfg.max_grad_norm,
            max_kl=cfg.max_kl,
        )
        trainer = PPOTrainer(model, optimizer, ppo_cfg)

        run_dir = Path(cfg.run_dir) / cfg.run_name
        run_dir.mkdir(parents=True, exist_ok=True)
        config_payload = dict(asdict(cfg))
        config_payload["metadata"] = _run_metadata(
            cfg, env, featurizer, model, reward_cfg, ppo_cfg
        )
        (run_dir / "config.json").write_text(
            json.dumps(config_payload, indent=2) + "\n", encoding="utf-8"
        )
        metrics_path = run_dir / "metrics.jsonl"
        eval_path = run_dir / "eval.jsonl"
        # A new run starts fresh logs even if the directory already exists.
        metrics_path.write_text("", encoding="utf-8")
        eval_path.write_text("", encoding="utf-8")

        obs = env.reset()
        env_steps = np.zeros(num_envs, dtype=np.int64)
        recent_episodes: deque[tuple[int, int]] = deque(maxlen=EPISODE_WINDOW)
        train_episodes = 0
        train_wins = 0
        samples = 0
        metrics: dict[str, Any] = {}

        for update in range(1, cfg.updates + 1):
            features_buf = []
            masks_buf = []
            actions_buf = []
            log_probs_buf = []
            values_buf = []
            rewards_buf = []
            dones_buf = []
            bootstrap_buf = []

            model.eval()
            for _ in range(cfg.rollout_steps):
                features = featurizer.encode(obs.obs)
                mask = torch.as_tensor(obs.mask, dtype=torch.bool)
                features_dev = to_device(features, device)
                mask_dev = mask.to(device)
                with torch.no_grad():
                    logits, values = model(features_dev, mask_dev)
                    dist = masked_distribution(logits, mask_dev)
                    actions = dist.sample()
                    log_probs = dist.log_prob(actions)

                step = env.step(actions.cpu().numpy().astype(np.int32))
                done = step.terminated | step.truncated
                rewards = compute_reward(
                    step.events, step.ep_stats, done, reward_cfg
                )
                bootstrap = np.zeros(num_envs, dtype=np.float32)
                if step.bootstrap_ok.any():
                    final_features = featurizer.encode(step.final_obs)
                    with torch.no_grad():
                        _, final_values = model(
                            to_device(final_features, device),
                            torch.ones_like(mask_dev),
                        )
                    bootstrap[step.bootstrap_ok] = (
                        final_values.cpu().numpy()[step.bootstrap_ok]
                    )

                env_steps += 1
                for env_index in np.flatnonzero(done):
                    win = int(step.ep_stats["win"][env_index])
                    train_episodes += 1
                    train_wins += win
                    recent_episodes.append((win, int(env_steps[env_index])))
                    env_steps[env_index] = 0

                features_buf.append(features)
                masks_buf.append(mask)
                actions_buf.append(actions.cpu())
                log_probs_buf.append(log_probs.cpu())
                values_buf.append(values.cpu())
                rewards_buf.append(
                    torch.from_numpy(np.asarray(rewards, dtype=np.float32))
                )
                dones_buf.append(torch.from_numpy(np.asarray(done, dtype=bool)))
                bootstrap_buf.append(torch.from_numpy(bootstrap))
                samples += num_envs
                obs = ObsBatch(step.obs, step.mask)

            # Value of the observation the next update would act on; GAE uses
            # it only for non-done final transitions.
            last_mask = torch.as_tensor(obs.mask, dtype=torch.bool, device=device)
            model.eval()
            with torch.no_grad():
                _, last_values = model(
                    to_device(featurizer.encode(obs.obs), device), last_mask
                )

            advantages, returns = compute_gae(
                torch.stack(rewards_buf).numpy(),
                torch.stack(values_buf).numpy(),
                torch.stack(dones_buf).numpy().astype(bool),
                torch.stack(bootstrap_buf).numpy(),
                last_values.cpu().numpy(),
                cfg.gamma,
                cfg.lam,
            )
            rollout = Rollout(
                features=cat_token_batches(features_buf),
                masks=torch.cat(masks_buf, dim=0),
                actions=torch.cat(actions_buf, dim=0),
                log_probs=torch.cat(log_probs_buf, dim=0),
                values=torch.cat(values_buf, dim=0),
                advantages=torch.from_numpy(advantages.reshape(-1)),
                returns=torch.from_numpy(returns.reshape(-1)),
            )
            model.train()
            update_metrics = trainer.update(rollout, device)
            _require_finite(update_metrics, "PPO update metrics")
            _require_finite_parameters(model)

            window_n = len(recent_episodes)
            window_wins = sum(win for win, _ in recent_episodes)
            window_steps = sum(steps for _, steps in recent_episodes)
            record: dict[str, Any] = {
                "update": update,
                # Cumulative env transitions seen so far in this run.
                "samples": samples,
                "train_episodes": train_episodes,
                "train_wins": train_wins,
                "train_win_rate": window_wins / window_n if window_n else 0.0,
                "train_mean_steps": window_steps / window_n if window_n else 0.0,
            }
            record.update(update_metrics)
            _append_jsonl(metrics_path, record)
            metrics = record

            if cfg.eval_every > 0 and update % cfg.eval_every == 0:
                eval_env_cfg = make_env_config(
                    cfg, seed=cfg.eval_seed, num_envs=cfg.eval_envs
                )
                result = evaluate_model(
                    model, featurizer, eval_env_cfg, cfg.eval_episodes, device
                )
                _append_jsonl(
                    eval_path, {"update": update, **result, "result": result}
                )

            if cfg.save_every > 0 and update % cfg.save_every == 0:
                save_checkpoint(
                    run_dir / f"checkpoint_u{update:04d}.pt",
                    model,
                    optimizer,
                    cfg,
                    update,
                )
                save_checkpoint(
                    run_dir / "checkpoint.pt", model, optimizer, cfg, update
                )

        save_checkpoint(
            run_dir / "checkpoint.pt", model, optimizer, cfg, cfg.updates
        )
        return metrics
    finally:
        env.close()


def _parse_bool(text: str) -> bool:
    """Parse a command-line boolean value."""
    value = text.strip().lower()
    if value in ("1", "true", "yes", "y", "on"):
        return True
    if value in ("0", "false", "no", "n", "off"):
        return False
    raise argparse.ArgumentTypeError(f"expected a boolean, got {text!r}")


def _arg_type(default: Any) -> type:
    """Argparse converter for a dataclass field default (None means int)."""
    if isinstance(default, bool):
        return _parse_bool
    if isinstance(default, (int, float, str)):
        return type(default)
    if default is None:
        return int
    raise TypeError(f"unsupported CLI field default {default!r}")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m ppo_lab.train",
        description="Train a PPO policy on sts_env.",
    )
    for field in fields(TrainConfig):
        flag = "--" + field.name.replace("_", "-")
        default = field.default
        if isinstance(default, bool):
            parser.add_argument(
                flag,
                dest=field.name,
                nargs="?",
                const=True,
                default=default,
                type=_parse_bool,
                metavar="BOOL",
                help=f"default: {default!r}",
            )
        else:
            parser.add_argument(
                flag,
                dest=field.name,
                default=default,
                type=_arg_type(default),
                help=f"default: {default!r}",
            )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the training CLI and print the final metrics as JSON."""
    args = _build_parser().parse_args(argv)
    cfg = TrainConfig(**vars(args))
    metrics = train(cfg)
    print(json.dumps(metrics, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
