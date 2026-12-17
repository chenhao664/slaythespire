import unittest
import numpy as np
import torch
from ppo_lab.env import EnvConfig, SpireEnv
from ppo_lab.featurize import (
    COMBAT_TABLES, FeatureSpec, Featurizer, index_token_batch,
)
from ppo_lab.model import ModelConfig, PolicyValue
from ppo_lab.ppo import PPOConfig, PPOTrainer, Rollout, masked_distribution

try:
    import sts_env
except ImportError:
    sts_env = None

@unittest.skipIf(sts_env is None, "sts_env not installed")
class TestPPOUpdate(unittest.TestCase):
    def test_update_changes_weights(self):
        env = SpireEnv(EnvConfig(num_envs=2, num_threads=1, seed=1))
        batch = env.reset()
        f = Featurizer(env.schema, env.action_layout, FeatureSpec(COMBAT_TABLES))
        model = PolicyValue(f, ModelConfig())
        opt = torch.optim.Adam(model.parameters(), lr=3e-4)
        feats = f.encode(batch.obs)
        mask = torch.from_numpy(batch.mask)
        with torch.no_grad():
            logits, values = model(feats, mask)
            dist = masked_distribution(logits, mask)
            actions = dist.sample()
            logp = dist.log_prob(actions)
        reps = 4
        feats4 = {t: {k: torch.cat([feats[t][k]] * reps, 0) for k in feats[t]} for t in feats}
        B = 2 * reps
        rep = lambda t: torch.cat([t] * reps, 0)
        rollout = Rollout(
            features=feats4, masks=rep(mask), actions=rep(actions),
            log_probs=rep(logp), values=rep(values),
            advantages=torch.linspace(-1.0, 1.0, B), returns=rep(values) + 0.5,
        )
        before = [p.detach().clone() for p in model.parameters()]
        trainer = PPOTrainer(model, opt, PPOConfig(epochs=1, minibatch_size=4))
        metrics = trainer.update(rollout, torch.device("cpu"))
        for k in ("policy_loss", "value_loss", "entropy", "approx_kl", "clip_frac",
                  "explained_variance", "epochs_run"):
            self.assertIn(k, metrics)
            self.assertTrue(np.isfinite(metrics[k]))
        self.assertTrue(any(not torch.equal(a, p.detach()) for a, p in zip(before, model.parameters())))

    def test_single_transition_remainder_minibatch_stays_finite(self):
        env = SpireEnv(EnvConfig(num_envs=2, num_threads=1, seed=2))
        batch = env.reset()
        f = Featurizer(env.schema, env.action_layout, FeatureSpec(COMBAT_TABLES))
        model = PolicyValue(f, ModelConfig())
        opt = torch.optim.Adam(model.parameters(), lr=3e-4)
        feats = f.encode(batch.obs)
        mask = torch.from_numpy(batch.mask)
        with torch.no_grad():
            logits, values = model(feats, mask)
            dist = masked_distribution(logits, mask)
            actions = dist.sample()
            logp = dist.log_prob(actions)
        # Five transitions with minibatch_size=4 leave a remainder of one.
        idx = torch.tensor([0, 1, 0, 1, 0])
        rollout = Rollout(
            features=index_token_batch(feats, idx),
            masks=mask[idx], actions=actions[idx], log_probs=logp[idx],
            values=values[idx], advantages=torch.linspace(-1.0, 1.0, 5),
            returns=values[idx] + 0.5,
        )
        trainer = PPOTrainer(model, opt, PPOConfig(epochs=1, minibatch_size=4))
        metrics = trainer.update(rollout, torch.device("cpu"))
        for k in ("policy_loss", "value_loss", "entropy", "approx_kl", "clip_frac",
                  "explained_variance", "epochs_run"):
            self.assertIn(k, metrics)
            self.assertTrue(np.isfinite(metrics[k]), k)
        for p in model.parameters():
            self.assertTrue(torch.isfinite(p).all())
