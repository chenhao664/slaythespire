import dataclasses
import unittest

import torch
from ppo_lab.env import EnvConfig, SpireEnv
from ppo_lab.featurize import COMBAT_TABLES, FeatureSpec, Featurizer
from ppo_lab.model import ModelConfig, PolicyValue

try:
    import sts_env
except ImportError:
    sts_env = None


class TestModelConfig(unittest.TestCase):
    def test_defaults_and_frozen(self):
        cfg = ModelConfig()
        self.assertEqual(
            dataclasses.asdict(cfg),
            {
                "d_model": 128,
                "n_layers": 2,
                "n_heads": 4,
                "ff": 256,
                "dropout": 0.0,
                "id_embed": 32,
                "num_hidden": 64,
                "verb_embed": 32,
                "head_hidden": 128,
            },
        )
        with self.assertRaises(dataclasses.FrozenInstanceError):
            cfg.d_model = 64


@unittest.skipIf(sts_env is None, "sts_env not installed")
class TestModel(unittest.TestCase):
    def test_forward_backward(self):
        env = SpireEnv(EnvConfig(num_envs=2, num_threads=1, seed=1))
        batch = env.reset()
        f = Featurizer(env.schema, env.action_layout, FeatureSpec(COMBAT_TABLES))
        model = PolicyValue(f, ModelConfig())
        feats = f.encode(batch.obs)
        mask = torch.from_numpy(batch.mask)
        logits, values = model(feats, mask)
        self.assertEqual(tuple(logits.shape), (2, 256))
        self.assertEqual(tuple(values.shape), (2,))
        self.assertTrue(torch.isneginf(logits[~mask]).all())
        self.assertTrue(torch.isfinite(logits[mask]).all())
        values.square().mean().backward()
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        self.assertTrue(grads)
        self.assertTrue(all(torch.isfinite(g).all() for g in grads))

    def test_sparse_mask(self):
        env = SpireEnv(EnvConfig(num_envs=2, num_threads=1, seed=1))
        batch = env.reset()
        f = Featurizer(env.schema, env.action_layout, FeatureSpec(COMBAT_TABLES))
        model = PolicyValue(f, ModelConfig())
        feats = f.encode(batch.obs)
        mask = torch.from_numpy(batch.mask)
        sparse = torch.zeros_like(mask)
        for row in range(mask.shape[0]):
            legal = torch.nonzero(mask[row], as_tuple=False)
            self.assertGreater(legal.numel(), 0)
            sparse[row, legal[0, 0]] = True
        logits, values = model(feats, sparse)
        self.assertTrue(torch.isneginf(logits[~sparse]).all())
        self.assertTrue(torch.isfinite(logits[sparse]).all())
        self.assertEqual(tuple(values.shape), (mask.shape[0],))

    def test_invalid_rows_are_ignored(self):
        env = SpireEnv(EnvConfig(num_envs=2, num_threads=1, seed=1))
        batch = env.reset()
        f = Featurizer(env.schema, env.action_layout, FeatureSpec(COMBAT_TABLES))
        model = PolicyValue(f, ModelConfig())
        model.eval()
        feats = f.encode(batch.obs)
        mask = torch.from_numpy(batch.mask)
        changed = {
            name: {key: value.clone() for key, value in fields.items()}
            for name, fields in feats.items()
        }
        for fields in changed.values():
            invalid = ~fields["valid"]
            fields["ids"][invalid] = 1
            fields["nums"][invalid] = 3.0
        with torch.no_grad():
            base_logits, base_values = model(feats, mask)
            new_logits, new_values = model(changed, mask)
        self.assertTrue(torch.equal(base_logits, new_logits))
        self.assertTrue(torch.equal(base_values, new_values))
