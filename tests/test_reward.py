import unittest
import numpy as np
from ppo_lab.reward import RewardConfig, compute_reward

def _events(n=1, **over):
    keys = ("hp_lost", "victory", "death", "floor_delta", "elite_won", "boss_won", "combat_won")
    d = {k: np.zeros(n, dtype=np.float32) for k in keys}
    d.update({k: np.asarray(v, dtype=np.float32) for k, v in over.items()})
    return d

def _stats(n=1, **over):
    d = {"win": np.zeros(n, dtype=np.float32), "hp": np.zeros(n, dtype=np.float32),
         "max_hp": np.full(n, 80.0, dtype=np.float32)}
    d.update({k: np.asarray(v, dtype=np.float32) for k, v in over.items()})
    return d

class TestReward(unittest.TestCase):
    def test_combat_win_and_death(self):
        cfg = RewardConfig(mode="combat")
        win = compute_reward(_events(), _stats(win=[1], hp=[60]), np.array([True]), cfg)
        self.assertAlmostEqual(float(win[0]), 1.075, places=6)
        lose = compute_reward(_events(death=[1]), _stats(win=[0], hp=[0]), np.array([True]), cfg)
        self.assertAlmostEqual(float(lose[0]), -1.0, places=6)

    def test_combat_nondone_zero(self):
        r = compute_reward(_events(), _stats(win=[1], hp=[60]), np.array([False]), RewardConfig())
        self.assertEqual(float(r[0]), 0.0)

    def test_run_shaping_and_hp_bonus(self):
        cfg = RewardConfig(mode="run", death_penalty=0.1)
        r = compute_reward(_events(floor_delta=[1]), _stats(), np.array([False]), cfg)
        self.assertAlmostEqual(float(r[0]), 0.01, places=6)
        r = compute_reward(_events(boss_won=[1], victory=[1]), _stats(hp=[40]), np.array([True]), cfg)
        self.assertAlmostEqual(float(r[0]), 1.15, places=6)

    def test_missing_column_raises(self):
        with self.assertRaises(KeyError):
            compute_reward({}, {}, np.array([True]), RewardConfig())

    def test_invalid_mode_raises(self):
        with self.assertRaises(ValueError):
            compute_reward(_events(), _stats(), np.array([False]), RewardConfig(mode="bogus"))

    def test_output_is_float32_and_batched(self):
        cfg = RewardConfig(mode="combat")
        r = compute_reward(
            _events(2, death=[0, 1]),
            _stats(2, win=[1, 0], hp=[40, 0]),
            np.array([True, True]),
            cfg,
        )
        self.assertEqual(r.dtype, np.float32)
        self.assertEqual(r.shape, (2,))
        self.assertAlmostEqual(float(r[0]), 1.05, places=6)
        self.assertAlmostEqual(float(r[1]), -1.0, places=6)

    def test_missing_column_error_names_column(self):
        with self.assertRaises(KeyError) as ctx:
            compute_reward(_events(), {}, np.array([True]), RewardConfig())
        self.assertIn("win", str(ctx.exception))
