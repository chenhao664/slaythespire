import unittest
import numpy as np
from ppo_lab.env import EnvConfig, SpireEnv, ObsBatch

try:
    import sts_env
except ImportError:
    sts_env = None

def _random_actions(mask, rng):
    return np.asarray([rng.choice(np.flatnonzero(row)) for row in mask], dtype=np.int32)

@unittest.skipIf(sts_env is None, "sts_env not installed")
class TestSpireEnv(unittest.TestCase):
    def test_shapes_and_columns(self):
        env = SpireEnv(EnvConfig(num_envs=2, num_threads=1, seed=1))
        batch = env.reset()
        self.assertEqual(batch.mask.shape, (2, 256))
        self.assertEqual(batch.mask.dtype, bool)
        self.assertTrue(batch.mask.any(axis=1).all())
        for t in ("cards", "cards_b", "hand_dmg", "monsters", "powers", "potions", "relics", "scalars"):
            self.assertIn(t, batch.obs)
        self.assertNotIn("mask", batch.obs)
        rng = np.random.default_rng(0)
        step = env.step(_random_actions(batch.mask, rng))
        for col in ("hp_lost", "victory", "death", "floor_delta", "elite_won", "boss_won", "combat_won"):
            self.assertIn(col, step.events)
        for col in ("win", "hp", "max_hp"):
            self.assertIn(col, step.ep_stats)
        self.assertEqual(step.terminated.shape, (2,))
        self.assertEqual(step.truncated.shape, (2,))
        self.assertEqual(step.bootstrap_ok.shape, (2,))

    def test_truncation_has_bootstrap_observation(self):
        env = SpireEnv(EnvConfig(num_envs=2, num_threads=1, seed=7, decision_cap=5))
        batch = env.reset()
        rng = np.random.default_rng(0)
        seen = False
        for _ in range(40):
            step = env.step(_random_actions(batch.mask, rng))
            if step.truncated.any():
                seen = True
                self.assertTrue(step.bootstrap_ok[step.truncated].any())
                self.assertIsNotNone(step.final_obs)
                self.assertIn("cards", step.final_obs)
                break
            batch = ObsBatch(step.obs, step.mask)
        self.assertTrue(seen)
