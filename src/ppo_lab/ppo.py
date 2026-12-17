"""PPO configuration, masked categorical policy math, GAE, and updates.

The policy head emits one logit per action slot ``[B, A]`` plus a boolean
action mask; illegal slots must never be sampled and must contribute nothing to
the entropy. :func:`compute_gae` turns a ``[T, N]`` reward/value rollout into
advantages and returns, honouring terminal and truncation bootstraps per env.
:class:`PPOTrainer` consumes a :class:`Rollout` of flattened transitions and
runs clipped-surrogate minibatch updates over the current policy.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import torch

from ppo_lab.featurize import TokenBatch, index_token_batch, to_device

if TYPE_CHECKING:
    from ppo_lab.model import PolicyValue


@dataclass(frozen=True)
class PPOConfig:
    gamma: float = 0.99
    lam: float = 0.95
    clip: float = 0.2
    epochs: int = 4
    minibatch_size: int = 2048
    lr: float = 3e-4
    entropy_coef: float = 0.01
    value_coef: float = 0.5
    max_grad_norm: float = 0.5
    max_kl: float = 0.05


def _masked_logits(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Validate ``logits``/``mask`` and return logits with illegal slots at -inf."""
    if not torch.is_tensor(logits) or not torch.is_tensor(mask):
        raise TypeError("logits and mask must be torch tensors")
    if logits.dim() != 2:
        raise ValueError(
            f"logits must have shape [B, A], got {tuple(logits.shape)}"
        )
    if mask.shape != logits.shape:
        raise ValueError(
            f"mask shape {tuple(mask.shape)} does not match logits shape "
            f"{tuple(logits.shape)}"
        )
    if not torch.is_floating_point(logits):
        raise TypeError(f"logits must be floating point, got {logits.dtype}")
    if mask.dtype != torch.bool:
        raise TypeError(f"mask must be bool, got {mask.dtype}")
    if not bool(mask.any(dim=-1).all()):
        raise ValueError("no legal action available for at least one row")
    return logits.masked_fill(~mask, float("-inf"))


def masked_distribution(
    logits: torch.Tensor, mask: torch.Tensor
) -> torch.distributions.Categorical:
    """Categorical over the legal action slots only; illegal probs are 0."""
    masked = _masked_logits(logits, mask)
    probs = torch.softmax(masked, dim=-1)
    return torch.distributions.Categorical(probs=probs)


def sample_actions(
    logits: torch.Tensor, mask: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample a legal action per row and return ``(actions, log_probs)``."""
    dist = masked_distribution(logits, mask)
    actions = dist.sample()
    return actions, dist.log_prob(actions)


def greedy_actions(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Argmax over the legal action slots only."""
    return _masked_logits(logits, mask).argmax(dim=-1)


def masked_entropy(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Per-row entropy of the masked categorical distribution, shape ``[B]``."""
    masked = _masked_logits(logits, mask)
    log_probs = torch.log_softmax(masked, dim=-1)
    probs = torch.exp(log_probs)
    # Illegal slots have ``log_probs == -inf`` and ``probs == 0``; zeroing
    # their log-probabilities *before* the product keeps the backward pass
    # finite (``0 * -inf`` would otherwise poison gradients through the mask).
    safe_log_probs = torch.where(mask, log_probs, torch.zeros_like(log_probs))
    entropy = -(probs * safe_log_probs).sum(dim=-1)
    return entropy


def compute_gae(
    rewards: np.ndarray,
    values: np.ndarray,
    dones: np.ndarray,
    bootstrap: np.ndarray,
    last_value: np.ndarray,
    gamma: float,
    lam: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Generalized advantage estimation over a ``[T, N]`` rollout.

    ``bootstrap[t]`` is the pre-reset value used on done steps (zero for true
    terminals, ``V(s_T)`` for truncated episodes). Non-done steps continue with
    ``values[t + 1]``, or ``last_value`` at the final step. Both returned arrays
    are float32 with shape ``[T, N]``; returns are ``advantages + values``.
    """
    rewards = np.asarray(rewards, dtype=np.float32)
    values = np.asarray(values, dtype=np.float32)
    dones = np.asarray(dones, dtype=bool)
    bootstrap = np.asarray(bootstrap, dtype=np.float32)
    last_value = np.asarray(last_value, dtype=np.float32)

    if rewards.ndim != 2:
        raise ValueError(f"rewards must have shape [T, N], got {rewards.shape}")
    horizon, num_envs = rewards.shape
    expected = (horizon, num_envs)
    if values.shape != expected:
        raise ValueError(
            f"values must have shape {expected}, got {values.shape}"
        )
    if dones.shape != expected:
        raise ValueError(f"dones must have shape {expected}, got {dones.shape}")
    if bootstrap.shape != expected:
        raise ValueError(
            f"bootstrap must have shape {expected}, got {bootstrap.shape}"
        )
    if last_value.shape != (num_envs,):
        raise ValueError(
            f"last_value must have shape {(num_envs,)}, got {last_value.shape}"
        )

    advantages = np.zeros(expected, dtype=np.float32)
    gae = np.zeros(num_envs, dtype=np.float32)
    for t in range(horizon - 1, -1, -1):
        continuation = last_value if t == horizon - 1 else values[t + 1]
        next_values = np.where(dones[t], bootstrap[t], continuation).astype(
            np.float32
        )
        delta = rewards[t] + gamma * next_values - values[t]
        gae = delta + gamma * lam * (~dones[t]) * gae
        advantages[t] = gae

    returns = (advantages + values).astype(np.float32)
    return advantages, returns


@dataclass
class Rollout:
    """Flattened transitions collected under one fixed policy.

    Every per-transition tensor has the same leading batch dimension ``B``;
    ``log_probs`` and ``values`` are the behaviour-policy estimates that the
    PPO ratio and value targets are measured against.
    """

    features: TokenBatch
    masks: torch.Tensor
    actions: torch.Tensor
    log_probs: torch.Tensor
    values: torch.Tensor
    advantages: torch.Tensor
    returns: torch.Tensor


class PPOTrainer:
    """Clipped-surrogate PPO update over a :class:`Rollout`."""

    def __init__(
        self,
        model: PolicyValue,
        optimizer: torch.optim.Optimizer,
        cfg: PPOConfig,
    ):
        self.model = model
        self.optimizer = optimizer
        self.cfg = cfg

    def _explained_variance(self, rollout: Rollout) -> float:
        """Share of return variance explained by the old value estimates."""
        returns = rollout.returns.detach().float()
        old_values = rollout.values.detach().float()
        if returns.numel() == 0:
            return 0.0
        variance = returns.var(unbiased=False)
        if not bool(torch.isfinite(variance)) or float(variance) <= 1e-8:
            return 0.0
        explained = 1.0 - (returns - old_values).var(unbiased=False) / variance
        explained = float(explained)
        return explained if np.isfinite(explained) else 0.0

    def update(self, rollout: Rollout, device: torch.device) -> dict[str, float]:
        """Run ``cfg.epochs`` passes of minibatch PPO and return metrics."""
        cfg = self.cfg
        n = rollout.actions.shape[0]
        if n == 0:
            raise ValueError("rollout contains no transitions")

        totals = {
            "policy_loss": 0.0,
            "value_loss": 0.0,
            "entropy": 0.0,
            "approx_kl": 0.0,
            "clip_frac": 0.0,
        }
        updates = 0
        epochs_run = 0

        for _ in range(cfg.epochs):
            permutation = torch.randperm(n)
            epoch_kl = 0.0
            epoch_batches = 0
            for start in range(0, n, cfg.minibatch_size):
                idx = permutation[start : start + cfg.minibatch_size]
                features = to_device(index_token_batch(rollout.features, idx), device)
                masks = rollout.masks[idx].to(device)
                actions = rollout.actions[idx].to(device)
                old_log_probs = rollout.log_probs[idx].to(device)
                old_values = rollout.values[idx].to(device)
                advantages = rollout.advantages[idx].to(device)
                returns = rollout.returns[idx].to(device)

                logits, values = self.model(features, masks)
                log_probs_all = logits.log_softmax(dim=-1)
                # Illegal slots are -inf; zero them before the gather so an
                # (impossible) illegal action cannot poison the loss with NaN.
                safe_log_probs = torch.where(
                    masks, log_probs_all, torch.zeros_like(log_probs_all)
                )
                log_probs = safe_log_probs.gather(1, actions[:, None]).squeeze(1)

                # Population (zero-correction) std stays finite for a
                # single-transition minibatch, where the unbiased estimate
                # has zero degrees of freedom and would yield NaN.
                advantages = (advantages - advantages.mean()) / (
                    advantages.std(unbiased=False) + 1e-8
                )
                ratio = (log_probs - old_log_probs).exp()
                surrogate = torch.min(
                    ratio * advantages,
                    ratio.clamp(1.0 - cfg.clip, 1.0 + cfg.clip) * advantages,
                )
                policy_loss = -surrogate.mean()
                value_loss = 0.5 * ((values - returns) ** 2).mean()
                entropy = masked_entropy(logits, masks).mean()
                loss = (
                    policy_loss
                    + cfg.value_coef * value_loss
                    - cfg.entropy_coef * entropy
                )

                approx_kl = ((ratio - 1.0) - torch.log(ratio)).mean()
                clip_frac = ((ratio - 1.0).abs() > cfg.clip).float().mean()

                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), cfg.max_grad_norm
                )
                self.optimizer.step()

                with torch.no_grad():
                    totals["policy_loss"] += float(policy_loss)
                    totals["value_loss"] += float(value_loss)
                    totals["entropy"] += float(entropy)
                    totals["approx_kl"] += float(approx_kl)
                    totals["clip_frac"] += float(clip_frac)
                    epoch_kl += float(approx_kl)
                    updates += 1
                    epoch_batches += 1

            epochs_run += 1
            if (
                cfg.max_kl is not None
                and epoch_batches > 0
                and epoch_kl / epoch_batches > cfg.max_kl
            ):
                break

        metrics = {name: total / updates for name, total in totals.items()}
        metrics["explained_variance"] = self._explained_variance(rollout)
        metrics["epochs_run"] = float(epochs_run)
        return metrics
