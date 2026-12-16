"""PPO configuration, masked categorical policy math, and GAE.

The policy head emits one logit per action slot ``[B, A]`` plus a boolean
action mask; illegal slots must never be sampled and must contribute nothing to
the entropy. :func:`compute_gae` turns a ``[T, N]`` reward/value rollout into
advantages and returns, honouring terminal and truncation bootstraps per env.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch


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
