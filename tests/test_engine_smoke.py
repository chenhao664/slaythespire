import unittest

try:
    import sts_env
except ImportError:
    sts_env = None


@unittest.skipIf(sts_env is None, "sts_env not installed")
class TestEngineSmoke(unittest.TestCase):
    def test_schema_and_step(self):
        env = sts_env.VecEnv(2, num_threads=1, seed=1)
        schema = env.schema()
        self.assertEqual(schema.version[0], 2)
        ring = env.alloc_ring(2)
        env.alloc_final_pool()
        env.reset(0)
        mask = ring["mask"][0]
        self.assertEqual(mask.shape, (2, 256))
        self.assertTrue((mask != 0).any(axis=1).all())
        env.step(mask.argmax(axis=1).astype("int32"), 1)
        self.assertEqual(env.engine_errors, 0)

    def test_episode_configs_are_accepted(self):
        configs = [
            {"sts": {"sampler": "act1_starter_strong", "episode": "combat", "ascension": 10}},
            {"sts": {"sampler": "act1_starter_strong", "episode": "act", "final_act": False, "ascension": 0}},
            {"sts": {"episode": "run", "sampler": "act1_starter_strong", "neow_fraction": 1.0}},
        ]
        for cfg in configs:
            env = sts_env.VecEnv(1, num_threads=1, seed=1, config=cfg)
            env.alloc_ring(2)
            env.alloc_final_pool()
            env.reset(0)
