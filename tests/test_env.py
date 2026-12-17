import unittest
from types import SimpleNamespace

import numpy as np
from ppo_lab.env import (
    EXPECTED_SCHEMA_HASH,
    EXPECTED_SCHEMA_VERSION,
    EXPECTED_STATIC_DIGEST,
    EnvConfig,
    ObsBatch,
    SpireEnv,
    check_schema_identity,
)

try:
    import sts_env
except ImportError:
    sts_env = None

def _random_actions(mask, rng):
    return np.asarray([rng.choice(np.flatnonzero(row)) for row in mask], dtype=np.int32)


class TestSchemaIdentity(unittest.TestCase):
    def _schema(self, version=(2, 1), schema_hash=EXPECTED_SCHEMA_HASH,
                static_digest=EXPECTED_STATIC_DIGEST):
        return SimpleNamespace(
            version=version, schema_hash=schema_hash, static_digest=static_digest
        )

    def test_expected_identity_is_accepted(self):
        check_schema_identity(self._schema())

    def test_mismatched_schema_raises(self):
        bad_schemas = [
            self._schema(schema_hash="0000000000000000"),
            self._schema(version=(2, 2)),
            self._schema(static_digest="0000000000000000"),
        ]
        for schema in bad_schemas:
            with self.assertRaises(RuntimeError) as caught:
                check_schema_identity(schema)
            message = str(caught.exception)
            self.assertIn("schema identity", message)
            self.assertIn("self-sts-engine 1.6.0", message)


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

    def test_effective_ascension_combat_act_run(self):
        cases = [
            ("combat", 10),
            ("act", 0),
            ("run", 0),
            ("run", 5),
        ]
        for episode, ascension in cases:
            with self.subTest(episode=episode, ascension=ascension):
                env = SpireEnv(
                    EnvConfig(
                        num_envs=8,
                        num_threads=1,
                        seed=900001,
                        episode=episode,
                        ascension=ascension,
                    )
                )
                try:
                    batch = env.reset()
                    column = env.schema.col("scalars", "ascension")
                    values = batch.obs["scalars"][:, column]
                    self.assertEqual(values.tolist(), [ascension] * 8)
                    sts = env.engine_config["sts"]
                    self.assertEqual(sts["neow_ascension"], ascension)
                    self.assertEqual(sts["ascension"], ascension)
                    self.assertEqual(
                        sts["neow_fraction"], 1.0 if episode == "run" else 0.0
                    )
                    self.assertEqual(
                        sts["final_act"], episode == "run"
                    )
                finally:
                    env.close()
