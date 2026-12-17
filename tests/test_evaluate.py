import json
import shutil
import unittest
import uuid
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path

import torch

from ppo_lab.config import (
    TrainConfig,
    make_env_config,
    make_feature_spec,
    make_model,
    make_reward_config,
)
from ppo_lab.env import EnvConfig, SpireEnv
from ppo_lab.evaluate import (
    _episode_seed,
    evaluate_model,
    evaluate_random,
    main,
    wilson_interval,
)
from ppo_lab.featurize import ACT_TABLES, COMBAT_TABLES, FeatureSpec, Featurizer
from ppo_lab.model import ModelConfig, PolicyValue

try:
    import sts_env
except ImportError:
    sts_env = None


@contextmanager
def _tempdir():
    """Create a writable temporary directory under the workspace.

    ``tempfile.TemporaryDirectory`` is unusable here: Python 3.15's Windows
    ``os.mkdir(mode=0o700)`` builds a user-only ACL (gh-118486) that the
    sandboxed test process cannot write into. A plain mkdir inherits the
    workspace grant.
    """
    directory = Path(__file__).resolve().parents[1] / ".tmp" / (
        f"test_evaluate_{uuid.uuid4().hex}"
    )
    directory.mkdir(parents=True, exist_ok=True)
    try:
        yield str(directory)
    finally:
        shutil.rmtree(directory, ignore_errors=True)


class TestWilson(unittest.TestCase):
    def test_known(self):
        lo, hi = wilson_interval(0, 10)
        self.assertEqual(lo, 0.0)
        self.assertAlmostEqual(hi, 0.2775, places=3)
        lo, hi = wilson_interval(10, 10)
        self.assertAlmostEqual(lo, 0.7225, places=3)
        self.assertEqual(hi, 1.0)
        with self.assertRaises(ValueError):
            wilson_interval(0, 0)

    def test_interior_and_bounds(self):
        lo, hi = wilson_interval(5, 10)
        self.assertAlmostEqual(lo + hi, 1.0, places=12)
        self.assertLess(lo, 0.5)
        self.assertGreater(hi, 0.5)
        self.assertTrue(0.0 <= lo <= hi <= 1.0)
        for wins, n in ((-1, 10), (11, 10), (1, 0), (0, -1)):
            with self.assertRaises(ValueError):
                wilson_interval(wins, n)


class TestEpisodeSeed(unittest.TestCase):
    def test_seed_halves_are_unsigned_32_bit(self):
        self.assertEqual(_episode_seed(0, 0), 0)
        self.assertEqual(_episode_seed(1, 0), 1)
        self.assertEqual(_episode_seed(0, 1), 1 << 32)
        # The engine stores the unsigned halves as signed int32 bit patterns.
        self.assertEqual(_episode_seed(-1, 0), 0xFFFFFFFF)
        self.assertEqual(_episode_seed(0, -1), 0xFFFFFFFF00000000)


class TestConfigFactories(unittest.TestCase):
    def test_train_config_defaults(self):
        expected = {
            "run_name": "run",
            "run_dir": "runs",
            "seed": 0,
            "device": "auto",
            "num_envs": 32,
            "num_threads": None,
            "rollout_steps": 128,
            "updates": 100,
            "minibatch_size": 2048,
            "epochs": 4,
            "lr": 3e-4,
            "gamma": 0.99,
            "lam": 0.95,
            "clip": 0.2,
            "entropy_coef": 0.01,
            "value_coef": 0.5,
            "max_grad_norm": 0.5,
            "max_kl": 0.05,
            "episode": "combat",
            "sampler": "act1_starter_strong",
            "ascension": 10,
            "decision_cap": 6000,
            "turn_cap": 200,
            "eval_every": 0,
            "eval_episodes": 100,
            "eval_envs": 8,
            "eval_seed": 900001,
            "save_every": 0,
            "init_from": "",
        }
        self.assertEqual(asdict(TrainConfig()), expected)

    def test_make_env_config(self):
        cfg = TrainConfig(
            seed=3,
            num_envs=4,
            num_threads=2,
            episode="act",
            sampler="custom",
            ascension=7,
            decision_cap=11,
            turn_cap=13,
        )
        self.assertEqual(
            make_env_config(cfg),
            EnvConfig(
                num_envs=4,
                num_threads=2,
                seed=3,
                episode="act",
                ascension=7,
                sampler="custom",
                decision_cap=11,
                turn_cap=13,
            ),
        )
        overridden = make_env_config(cfg, seed=99, num_envs=16)
        self.assertEqual((overridden.seed, overridden.num_envs), (99, 16))
        self.assertEqual(
            (overridden.episode, overridden.sampler, overridden.ascension),
            ("act", "custom", 7),
        )

    def test_feature_and_reward_configs(self):
        combat = TrainConfig(episode="combat")
        self.assertEqual(make_feature_spec(combat), FeatureSpec(COMBAT_TABLES))
        for episode in ("act", "run"):
            cfg = TrainConfig(episode=episode)
            self.assertEqual(make_feature_spec(cfg), FeatureSpec(ACT_TABLES))
            reward = make_reward_config(cfg)
            self.assertEqual((reward.mode, reward.death_penalty), ("run", 0.1))
        reward = make_reward_config(combat)
        self.assertEqual((reward.mode, reward.death_penalty), ("combat", 1.0))


@unittest.skipIf(sts_env is None, "sts_env not installed")
class TestEvaluate(unittest.TestCase):
    def test_random_eval(self):
        cfg = EnvConfig(num_envs=4, num_threads=1, seed=900001, episode="combat",
                        sampler="act1_starter_strong", ascension=10)
        result = evaluate_random(cfg, episodes=8)
        self.assertGreaterEqual(result["n"], 8)
        self.assertTrue(0.0 <= result["win_rate"] <= 1.0)
        for k in (
            "wins", "wilson_low", "wilson_high", "mean_steps", "outcomes",
            "mean_floor", "mean_hp", "mean_max_hp", "mean_hp_lost",
            "floor_counts", "act_counts", "completed_seeds",
        ):
            self.assertIn(k, result)
        self.assertEqual(sum(result["outcomes"].values()), result["n"])
        self.assertEqual(sum(result["floor_counts"].values()), result["n"])
        self.assertEqual(sum(result["act_counts"].values()), result["n"])
        self.assertEqual(len(result["completed_seeds"]), result["n"])
        self.assertEqual(
            result["completed_seeds"], sorted(result["completed_seeds"])
        )
        self.assertTrue(all(isinstance(seed, int) for seed in result["completed_seeds"]))
        self.assertGreaterEqual(result["mean_hp_lost"], 0.0)
        self.assertGreaterEqual(result["mean_hp"], 0.0)
        self.assertGreaterEqual(result["mean_max_hp"], result["mean_hp"])

    def test_random_cli_writes_out(self):
        with _tempdir() as d:
            out = Path(d) / "eval.json"
            main(["--random", "--episode", "combat", "--sampler", "act1_starter_strong",
                  "--ascension", "10", "--episodes", "4", "--seed", "900001",
                  "--num-envs", "2", "--out", str(out)])
            data = json.loads(out.read_text(encoding="utf-8"))
            self.assertIn("win_rate", data)

    def test_make_model(self):
        cfg = TrainConfig()
        env = SpireEnv(make_env_config(cfg, seed=1, num_envs=1))
        try:
            featurizer = Featurizer(
                env.schema, env.action_layout, make_feature_spec(cfg)
            )
        finally:
            env.close()
        model = make_model(cfg, featurizer)
        self.assertIsInstance(model, PolicyValue)
        self.assertEqual(model.cfg, ModelConfig())

    def _eval_fixture(self):
        cfg = TrainConfig(
            seed=7,
            episode="combat",
            sampler="act1_starter_strong",
            ascension=10,
        )
        env_cfg = make_env_config(cfg, num_envs=2)
        env = SpireEnv(env_cfg)
        try:
            featurizer = Featurizer(
                env.schema, env.action_layout, make_feature_spec(cfg)
            )
        finally:
            env.close()
        model = make_model(cfg, featurizer)
        return cfg, env_cfg, featurizer, model

    def test_evaluate_model_restores_training_mode(self):
        _, env_cfg, featurizer, model = self._eval_fixture()
        model.train()
        self.assertTrue(model.training)
        result = evaluate_model(
            model, featurizer, env_cfg, episodes=2, device=torch.device("cpu")
        )
        self.assertTrue(model.training)
        for key in (
            "n", "wins", "win_rate", "wilson_low", "wilson_high",
            "mean_steps", "episodes", "outcomes", "mean_floor", "mean_hp",
            "mean_max_hp", "mean_hp_lost", "floor_counts", "act_counts",
            "completed_seeds",
        ):
            self.assertIn(key, result)
        self.assertGreaterEqual(result["n"], 2)
        self.assertEqual(result["episodes"], 2)
        self.assertGreaterEqual(result["wins"], 0)
        self.assertLessEqual(result["wins"], result["n"])
        self.assertAlmostEqual(result["win_rate"], result["wins"] / result["n"])
        self.assertTrue(0.0 <= result["wilson_low"] <= result["win_rate"])
        self.assertTrue(result["win_rate"] <= result["wilson_high"] <= 1.0)
        self.assertGreater(result["mean_steps"], 0)
        self.assertEqual(sum(result["outcomes"].values()), result["n"])
        self.assertEqual(len(result["completed_seeds"]), result["n"])
        # Evaluation runs under torch.no_grad(): no parameter accumulates grads.
        self.assertTrue(all(p.grad is None for p in model.parameters()))
        model.eval()
        self.assertFalse(model.training)
        evaluate_model(model, featurizer, env_cfg, episodes=2,
                       device=torch.device("cpu"))
        self.assertFalse(model.training)

    def test_checkpoint_cli_writes_out(self):
        cfg, _, featurizer, model = self._eval_fixture()
        with _tempdir() as d:
            ckpt_path = Path(d) / "checkpoint.pt"
            torch.save(
                {"model": model.state_dict(), "config": asdict(cfg), "update": 1},
                ckpt_path,
            )
            out = Path(d) / "eval.json"
            rc = main([
                "--checkpoint", str(ckpt_path),
                "--episodes", "2", "--seed", "900002", "--num-envs", "2",
                "--device", "cpu", "--out", str(out),
            ])
            self.assertEqual(rc, 0)
            data = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(data["mode"], "checkpoint")
            self.assertEqual(data["checkpoint"], str(ckpt_path))
            self.assertEqual(data["config"]["episode"], "combat")
            self.assertEqual(data["config"]["ascension"], 10)
            self.assertIn("win_rate", data)
            self.assertEqual(data["env_config"]["seed"], 900002)
            self.assertEqual(data["env_config"]["num_envs"], 2)
