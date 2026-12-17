import unittest
from types import SimpleNamespace

import numpy as np
import torch
from ppo_lab.env import EnvConfig, SpireEnv
from ppo_lab.featurize import (
    ACT_TABLES,
    COMBAT_TABLES,
    FeatureSpec,
    Featurizer,
    cat_token_batches,
    index_token_batch,
    normalize_numeric,
    to_device,
)
from ppo_lab.model import PolicyValue

try:
    import sts_env
except ImportError:
    sts_env = None


@unittest.skipIf(sts_env is None, "sts_env not installed")
class TestFeaturizer(unittest.TestCase):
    def setUp(self):
        self.env = SpireEnv(EnvConfig(num_envs=2, num_threads=1, seed=1))
        self.batch = self.env.reset()
        self.f = Featurizer(self.env.schema, self.env.action_layout, FeatureSpec(COMBAT_TABLES))

    def test_encode_shapes(self):
        out = self.f.encode(self.batch.obs)
        self.assertEqual(set(out), set(COMBAT_TABLES))
        cards = out["cards"]
        self.assertEqual(tuple(cards["ids"].shape[:2]), (2, 96))
        self.assertEqual(cards["ids"].dtype, torch.long)
        self.assertEqual(cards["nums"].dtype, torch.float32)
        self.assertEqual(cards["valid"].dtype, torch.bool)
        self.assertEqual(self.f.n_tokens, 1 + sum(s.rows for s in self.f.tables))

    def test_action_spec_mapping(self):
        a, off = self.f.action_spec, self.f.offsets
        self.assertEqual(int(a.src_token[0]), -1)
        play = 1 + 7 * 3 + (2 + 1)        # PLAY hand 3 -> target 2
        self.assertEqual(int(a.src_token[play]), off["cards"] + 3)
        self.assertEqual(int(a.tgt_token[play]), off["monsters"] + 2)
        potion = 71 + 7 * 1 + (0 + 1)     # USE_POTION slot 1 -> target 0
        self.assertEqual(int(a.src_token[potion]), off["potions"] + 1)
        self.assertEqual(int(a.tgt_token[potion]), off["monsters"] + 0)
        self.assertEqual(int(a.src_token[111 + 5]), off["cards"] + 5)    # SELECT_CARD row 5
        self.assertEqual(int(a.src_token[207 + 4]), off["options"] + 4)  # CHOOSE_OPTION row 4

    def test_missing_table_raises(self):
        obs = dict(self.batch.obs)
        del obs["monsters"]
        with self.assertRaises(KeyError):
            self.f.encode(obs)

    def test_batch_shape_mismatch_raises(self):
        obs = {k: v.copy() for k, v in self.batch.obs.items()}
        obs["cards"] = obs["cards"][:1]
        with self.assertRaises(ValueError):
            self.f.encode(obs)

    def test_zero_dim_obs_raises(self):
        obs = {k: v.copy() for k, v in self.batch.obs.items()}
        obs["scalars"] = np.asarray(0)
        with self.assertRaises(ValueError):
            self.f.encode(obs)

    def test_companion_validity_and_scaling(self):
        out = self.f.encode(self.batch.obs)
        np.testing.assert_array_equal(out["cards"]["valid"].numpy(), out["cards_b"]["valid"].numpy())
        scaled = normalize_numeric(np.array([-3.0, 0.0, 3.0], dtype=np.float32))
        np.testing.assert_allclose(scaled, [-np.log1p(3.0), 0.0, np.log1p(3.0)], rtol=1e-6)

    def test_cat_and_index(self):
        out = self.f.encode(self.batch.obs)
        c = cat_token_batches([out, out])
        self.assertEqual(c["cards"]["ids"].shape[0], 4)
        i = index_token_batch(out, torch.tensor([1, 0]))
        self.assertEqual(i["cards"]["ids"].shape[0], 2)

    def test_specs_offsets_and_scalars(self):
        self.assertEqual(tuple(COMBAT_TABLES), ("scalars", "cards", "cards_b", "hand_dmg", "monsters",
                                                "powers", "potions", "options", "relics"))
        self.assertEqual(ACT_TABLES, COMBAT_TABLES + ("map", "paths", "bags"))
        self.assertEqual(tuple(s.name for s in self.f.tables), COMBAT_TABLES)
        cards = next(s for s in self.f.tables if s.name == "cards")
        self.assertEqual(cards.rows, 96)
        self.assertEqual(tuple(c.name for c in cards.id_columns), ("card_id", "loc"))
        self.assertNotIn("_reserved", " ".join(c.name for s in self.f.tables
                                               for c in s.id_columns + s.num_columns))
        expected = 1
        for s in self.f.tables:
            self.assertEqual(self.f.offsets[s.name], expected)
            expected += s.rows
        self.assertEqual(self.f.n_tokens, expected)
        out = self.f.encode(self.batch.obs)
        self.assertEqual(tuple(out["scalars"]["ids"].shape[:2]), (2, 1))
        self.assertEqual(tuple(out["scalars"]["valid"].shape), (2, 1))
        self.assertTrue(out["scalars"]["valid"].all())

    def test_companion_validity_follows_cards(self):
        out = self.f.encode(self.batch.obs)
        self.assertTrue(torch.equal(out["hand_dmg"]["valid"], out["cards"]["valid"][:, :10]))

    def test_validity_rules(self):
        def col(table, name):
            return next(c.offset for c in self.env.schema[table].columns if c.name == name)

        cases = [
            ("cards", "card_id", "cards"),
            ("monsters", "monster_id", "monsters"),
            ("powers", "power_id", "powers"),
            ("potions", "potion_id", "potions"),
            ("relics", "relic_id", "relics"),
            ("options", "kind", "options"),
        ]
        for table, column, target in cases:
            obs = {k: v.copy() for k, v in self.batch.obs.items()}
            obs[table][..., col(table, column)] = 0
            self.assertFalse(self.f.encode(obs)[target]["valid"].any(), f"{table}.{column}")

        obs = {k: v.copy() for k, v in self.batch.obs.items()}
        obs["cards"][..., col("cards", "card_id")] = 0
        out = self.f.encode(obs)
        self.assertFalse(out["cards_b"]["valid"].any())
        self.assertFalse(out["hand_dmg"]["valid"].any())

    def test_action_spec_dtypes_and_unencoded_tables(self):
        a = self.f.action_spec
        for arr in (a.src_token, a.tgt_token, a.verb):
            self.assertEqual(arr.shape, (256,))
            self.assertEqual(arr.dtype, np.int64)
        np.testing.assert_array_equal(a.verb, self.env.action_layout["verb"].astype(np.int64))
        self.assertEqual(int(a.tgt_token[1]), -1)  # PLAY with no target
        f2 = Featurizer(self.env.schema, self.env.action_layout, FeatureSpec(("scalars",)))
        self.assertTrue((f2.action_spec.src_token == -1).all())
        self.assertTrue((f2.action_spec.tgt_token == -1).all())

    def test_unknown_table_raises(self):
        for name in ("events", "nope"):
            with self.assertRaises(ValueError):
                Featurizer(self.env.schema, self.env.action_layout, FeatureSpec((name,)))

    def test_missing_embedding_size_raises(self):
        column = SimpleNamespace(name="decision_kind", kind="enum", offset=0, size=None)
        table = SimpleNamespace(shape=(1,), columns=(column,))
        schema = SimpleNamespace(tables={"scalars": table})
        with self.assertRaises(ValueError):
            Featurizer(schema, self.env.action_layout, FeatureSpec(("scalars",)))

    def test_companion_without_cards_schema_table_raises(self):
        column = SimpleNamespace(name="eligible", kind="bool", offset=0, size=None)
        table = SimpleNamespace(shape=(1, 1), columns=(column,))
        schema = SimpleNamespace(tables={"cards_b": table})
        with self.assertRaises(ValueError):
            Featurizer(schema, self.env.action_layout, FeatureSpec(("cards_b",)))

    def test_normalize_dtype_and_to_device(self):
        scaled = normalize_numeric(np.array([-3, 0, 3], dtype=np.int64))
        self.assertEqual(scaled.dtype, np.float32)
        out = self.f.encode(self.batch.obs)
        moved = to_device(out, torch.device("cpu"))
        self.assertEqual(set(moved), set(out))
        for table in out:
            for key in ("ids", "nums", "valid"):
                self.assertEqual(moved[table][key].device.type, "cpu")

    def test_act_tables(self):
        env = SpireEnv(EnvConfig(num_envs=2, num_threads=1, seed=1, episode="act"))
        batch = env.reset()
        f = Featurizer(env.schema, env.action_layout, FeatureSpec(ACT_TABLES))
        out = f.encode(batch.obs)
        self.assertEqual(set(out), set(ACT_TABLES))
        self.assertEqual(tuple(out["map"]["ids"].shape[:2]), (2, 106))
        self.assertEqual(tuple(out["paths"]["valid"].shape), (2, 8))
        self.assertEqual(tuple(out["bags"]["ids"].shape), (2, 48, 0))

        def col(table, name):
            return next(c.offset for c in env.schema[table].columns if c.name == name)

        obs = {k: v.copy() for k, v in batch.obs.items()}
        for name in ("symbol", "edges", "dyn"):
            obs["map"][..., col("map", name)] = 0
        self.assertFalse(f.encode(obs)["map"]["valid"].any())

        obs = {k: v.copy() for k, v in batch.obs.items()}
        obs["paths"][..., col("paths", "exists")] = 0
        self.assertFalse(f.encode(obs)["paths"]["valid"].any())

        obs = {k: v.copy() for k, v in batch.obs.items()}
        obs["bags"][..., col("bags", "p")] = 0
        self.assertFalse(f.encode(obs)["bags"]["valid"].any())

    def test_act_tables_model_forward_backward(self):
        env = SpireEnv(
            EnvConfig(
                num_envs=2, num_threads=1, seed=1, episode="act", ascension=0
            )
        )
        batch = env.reset()
        f = Featurizer(env.schema, env.action_layout, FeatureSpec(ACT_TABLES))
        out = f.encode(batch.obs)
        for name in ("map", "paths", "bags"):
            self.assertIn(name, out)
        model = PolicyValue(f)
        mask = torch.from_numpy(batch.mask)
        logits, values = model(out, mask)
        self.assertEqual(tuple(logits.shape), (2, 256))
        self.assertEqual(tuple(values.shape), (2,))
        self.assertTrue(torch.isneginf(logits[~mask]).all())
        self.assertTrue(torch.isfinite(logits[mask]).all())
        values.square().mean().backward()
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        self.assertTrue(grads)
        self.assertTrue(all(torch.isfinite(g).all() for g in grads))
