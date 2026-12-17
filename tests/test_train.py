import io
import json
import shutil
import unittest
import uuid
from contextlib import contextmanager, redirect_stdout
from dataclasses import asdict, replace
from pathlib import Path

import torch

from ppo_lab.config import (
    TrainConfig,
    make_env_config,
    make_feature_spec,
    make_model,
    make_reward_config,
)
from ppo_lab.env import SpireEnv
from ppo_lab.featurize import ACT_TABLES, Featurizer
from ppo_lab.model import ModelConfig
from ppo_lab.train import (
    _build_parser,
    load_checkpoint,
    main,
    save_checkpoint,
    train,
)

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
    workspace grant. Same helper as ``tests/test_evaluate.py``.
    """
    directory = Path(__file__).resolve().parents[1] / ".tmp" / (
        f"test_train_{uuid.uuid4().hex}"
    )
    directory.mkdir(parents=True, exist_ok=True)
    try:
        yield str(directory)
    finally:
        shutil.rmtree(directory, ignore_errors=True)


class TestTrainCLI(unittest.TestCase):
    def test_parser_exposes_every_field_and_defaults(self):
        parser = _build_parser()
        self.assertEqual(TrainConfig(**vars(parser.parse_args([]))), TrainConfig())
        values = {
            "run_name": "cli-run",
            "run_dir": "cli-runs",
            "seed": 7,
            "device": "cpu",
            "num_envs": 3,
            "num_threads": 2,
            "rollout_steps": 11,
            "updates": 5,
            "minibatch_size": 9,
            "epochs": 2,
            "lr": 0.0007,
            "gamma": 0.98,
            "lam": 0.9,
            "clip": 0.15,
            "entropy_coef": 0.02,
            "value_coef": 0.4,
            "max_grad_norm": 1.0,
            "max_kl": 0.03,
            "episode": "act",
            "sampler": "custom",
            "ascension": 3,
            "decision_cap": 123,
            "turn_cap": 45,
            "eval_every": 6,
            "eval_episodes": 7,
            "eval_envs": 4,
            "eval_seed": 555,
            "save_every": 8,
            "init_from": "",
        }
        argv = []
        for name, value in values.items():
            argv.extend(["--" + name.replace("_", "-"), str(value)])
        cfg = TrainConfig(**vars(parser.parse_args(argv)))
        for name, value in values.items():
            self.assertEqual(getattr(cfg, name), value, name)


class TestTrainFiniteChecks(unittest.TestCase):
    def test_non_finite_metrics_raise(self):
        from ppo_lab.train import _require_finite

        _require_finite({"policy_loss": 0.1, "entropy": 0.0}, "PPO update metrics")
        for bad in (float("nan"), float("inf"), float("-inf")):
            with self.assertRaises(RuntimeError) as caught:
                _require_finite(
                    {"value_loss": 0.0, "entropy": bad}, "PPO update metrics"
                )
            self.assertIn("entropy", str(caught.exception))

    def test_non_finite_parameters_raise(self):
        from ppo_lab.train import _require_finite_parameters

        module = torch.nn.Linear(1, 1)
        _require_finite_parameters(module)
        with torch.no_grad():
            module.weight.fill_(float("nan"))
        with self.assertRaises(RuntimeError) as caught:
            _require_finite_parameters(module)
        self.assertIn("weight", str(caught.exception))


@unittest.skipIf(sts_env is None, "sts_env not installed")
class TestTrainSmoke(unittest.TestCase):
    def test_one_update_and_checkpoint(self):
        with _tempdir() as d:
            cfg = TrainConfig(
                run_name="smoke", run_dir=d, seed=0, device="cpu", num_envs=2,
                rollout_steps=8, updates=1, minibatch_size=8, epochs=1, lr=3e-4,
                episode="combat", sampler="act1_starter_strong", ascension=10,
                eval_every=0, save_every=0,
            )
            metrics = train(cfg)
            run_dir = Path(d) / "smoke"
            self.assertTrue((run_dir / "config.json").is_file())
            self.assertTrue((run_dir / "metrics.jsonl").is_file())
            config_data = json.loads(
                (run_dir / "config.json").read_text(encoding="utf-8")
            )
            for name, value in asdict(cfg).items():
                self.assertEqual(config_data[name], value, name)
            self.assertEqual(
                set(config_data), set(asdict(cfg)) | {"metadata"}
            )
            ckpt_path = run_dir / "checkpoint.pt"
            self.assertTrue(ckpt_path.is_file())
            ckpt = load_checkpoint(ckpt_path)
            for k in ("model", "optimizer", "config", "update"):
                self.assertIn(k, ckpt)
            self.assertEqual(ckpt["update"], 1)
            self.assertEqual(ckpt["config"], asdict(cfg))
            lines = (run_dir / "metrics.jsonl").read_text(encoding="utf-8").strip().splitlines()
            record = json.loads(lines[-1])
            for k in ("update", "policy_loss", "value_loss", "approx_kl", "clip_frac", "entropy"):
                self.assertIn(k, record)
            for k in ("samples", "train_episodes", "train_win_rate", "train_mean_steps"):
                self.assertIn(k, record)
            self.assertEqual(metrics["update"], 1)
            self.assertEqual(record, metrics)

    def test_config_metadata(self):
        with _tempdir() as d:
            cfg = TrainConfig(
                run_name="metadata", run_dir=d, seed=0, device="cpu", num_envs=1,
                rollout_steps=1, updates=1, minibatch_size=1, epochs=1,
                episode="run", sampler="act1_starter_strong", ascension=5,
                eval_every=0, save_every=0,
            )
            train(cfg)
            data = json.loads(
                (Path(d) / "metadata" / "config.json").read_text(encoding="utf-8")
            )
            meta = data["metadata"]
            for key in (
                "git", "engine", "schema", "versions", "engine_config",
                "train_env_config", "feature_tables", "model_config",
                "reward_config", "ppo_config",
            ):
                self.assertIn(key, meta)
            self.assertEqual(set(meta["git"]), {"commit", "dirty"})
            self.assertTrue(
                meta["git"]["commit"] is None or isinstance(meta["git"]["commit"], str)
            )
            self.assertTrue(
                meta["git"]["dirty"] is None or isinstance(meta["git"]["dirty"], bool)
            )
            self.assertTrue(
                meta["engine"]["version"] is None
                or isinstance(meta["engine"]["version"], str)
            )
            self.assertEqual(
                meta["schema"],
                {
                    "version": [2, 1],
                    "schema_hash": "7e56c7256371a200",
                    "static_digest": "7b9c48c0aa9c2aa3",
                },
            )
            self.assertTrue(meta["versions"]["torch"])
            self.assertTrue(meta["versions"]["numpy"])
            sts = meta["engine_config"]["sts"]
            self.assertEqual(sts["episode"], "run")
            self.assertEqual(sts["ascension"], 5)
            self.assertEqual(sts["neow_ascension"], 5)
            self.assertEqual(sts["neow_fraction"], 1.0)
            self.assertTrue(sts["final_act"])
            self.assertIn("decision_cap", meta["engine_config"])
            self.assertEqual(meta["train_env_config"]["episode"], "run")
            self.assertEqual(meta["train_env_config"]["ascension"], 5)
            self.assertEqual(meta["train_env_config"]["num_envs"], 1)
            self.assertEqual(meta["feature_tables"], list(ACT_TABLES))
            self.assertEqual(meta["model_config"], asdict(ModelConfig()))
            self.assertEqual(
                meta["reward_config"], asdict(make_reward_config(cfg))
            )
            self.assertEqual(meta["ppo_config"]["gamma"], cfg.gamma)
            self.assertEqual(meta["ppo_config"]["lam"], cfg.lam)
            self.assertEqual(meta["ppo_config"]["minibatch_size"], 1)

    def test_train_raises_on_non_finite_update_metric(self):
        from unittest.mock import patch

        from ppo_lab.ppo import PPOTrainer

        with _tempdir() as d:
            cfg = TrainConfig(
                run_name="nan", run_dir=d, seed=0, device="cpu", num_envs=1,
                rollout_steps=1, updates=1, minibatch_size=1, epochs=1,
                episode="combat", sampler="act1_starter_strong", ascension=10,
                eval_every=0, save_every=0,
            )
            with patch.object(
                PPOTrainer,
                "update",
                return_value={
                    "policy_loss": float("nan"),
                    "value_loss": 0.0,
                    "entropy": 0.0,
                },
            ):
                with self.assertRaises(RuntimeError) as caught:
                    train(cfg)
            self.assertIn("policy_loss", str(caught.exception))
            self.assertEqual(
                (Path(d) / "nan" / "metrics.jsonl").read_text(encoding="utf-8"),
                "",
            )

    def test_save_and_load_checkpoint(self):
        with _tempdir() as d:
            cfg = TrainConfig(seed=0, episode="combat", sampler="act1_starter_strong", ascension=10)
            env = SpireEnv(make_env_config(cfg, num_envs=1, seed=0))
            try:
                featurizer = Featurizer(
                    env.schema, env.action_layout, make_feature_spec(cfg)
                )
            finally:
                env.close()
            model = make_model(cfg, featurizer)
            optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)
            path = Path(d) / "nested" / "checkpoint.pt"
            save_checkpoint(path, model, optimizer, cfg, 7)
            ckpt = load_checkpoint(path)
            self.assertEqual(set(ckpt), {"model", "optimizer", "config", "update"})
            self.assertEqual(ckpt["update"], 7)
            self.assertEqual(ckpt["config"], asdict(cfg))
            self.assertEqual(set(ckpt["model"]), set(model.state_dict()))
            self.assertEqual(set(ckpt["optimizer"]), set(optimizer.state_dict()))

    def test_init_from_loads_weights(self):
        with _tempdir() as d:
            base_cfg = TrainConfig(
                run_name="base", run_dir=d, seed=0, device="cpu", num_envs=1,
                rollout_steps=4, updates=1, minibatch_size=4, epochs=1, lr=0.0,
                episode="combat", sampler="act1_starter_strong", ascension=10,
                eval_every=0, save_every=0,
            )
            train(base_cfg)
            base_dir = Path(d) / "base"
            base_ckpt = load_checkpoint(base_dir / "checkpoint.pt")
            resumed_cfg = replace(
                base_cfg, run_name="resumed", init_from=str(base_dir / "checkpoint.pt")
            )
            train(resumed_cfg)
            resumed = load_checkpoint(Path(d) / "resumed" / "checkpoint.pt")
            for name, tensor in base_ckpt["model"].items():
                self.assertTrue(torch.equal(tensor, resumed["model"][name]), name)

    def test_eval_and_periodic_checkpoints(self):
        with _tempdir() as d:
            cfg = TrainConfig(
                run_name="evalrun", run_dir=d, seed=0, device="cpu", num_envs=2,
                rollout_steps=4, updates=2, minibatch_size=8, epochs=1, lr=3e-4,
                episode="combat", sampler="act1_starter_strong", ascension=10,
                eval_every=1, eval_episodes=1, eval_envs=1, eval_seed=123,
                save_every=1,
            )
            metrics = train(cfg)
            run_dir = Path(d) / "evalrun"
            self.assertEqual(metrics["update"], 2)
            self.assertTrue((run_dir / "checkpoint_u0001.pt").is_file())
            self.assertTrue((run_dir / "checkpoint_u0002.pt").is_file())
            self.assertTrue((run_dir / "checkpoint.pt").is_file())
            self.assertEqual(load_checkpoint(run_dir / "checkpoint.pt")["update"], 2)
            metric_lines = (
                (run_dir / "metrics.jsonl").read_text(encoding="utf-8")
                .strip().splitlines()
            )
            self.assertEqual(len(metric_lines), 2)
            records = [json.loads(line) for line in metric_lines]
            self.assertEqual([r["update"] for r in records], [1, 2])
            self.assertEqual(records[-1], metrics)
            self.assertGreaterEqual(records[-1]["samples"], 2 * 4 * 2)
            for record in records:
                for key in (
                    "policy_loss", "value_loss", "entropy", "approx_kl",
                    "clip_frac", "explained_variance", "epochs_run",
                ):
                    self.assertIn(key, record)
                    self.assertTrue(torch.isfinite(torch.tensor(record[key])), key)
            eval_lines = (
                (run_dir / "eval.jsonl").read_text(encoding="utf-8")
                .strip().splitlines()
            )
            self.assertEqual(len(eval_lines), 2)
            for line, update in zip(eval_lines, (1, 2)):
                eval_record = json.loads(line)
                self.assertEqual(eval_record["update"], update)
                for key in (
                    "n", "wins", "win_rate", "wilson_low", "wilson_high",
                    "mean_steps", "episodes",
                ):
                    self.assertIn(key, eval_record)
                self.assertEqual(
                    eval_record["result"]["win_rate"], eval_record["win_rate"]
                )

    def test_init_from_incompatible_weights_raises(self):
        with _tempdir() as d:
            cfg = TrainConfig(
                run_name="badinit", run_dir=d, seed=0, device="cpu", num_envs=1,
                rollout_steps=1, updates=1, minibatch_size=1, epochs=1,
                episode="combat", sampler="act1_starter_strong", ascension=10,
                eval_every=0, save_every=0,
            )
            bad = Path(d) / "bad.pt"
            torch.save(
                {
                    "model": {"bogus": torch.zeros(1)},
                    "config": asdict(cfg),
                    "update": 0,
                },
                bad,
            )
            with self.assertRaises(RuntimeError):
                train(replace(cfg, init_from=str(bad)))

    def test_cli_main_smoke(self):
        with _tempdir() as d:
            out = io.StringIO()
            with redirect_stdout(out):
                rc = main([
                    "--run-name", "cli", "--run-dir", d, "--seed", "0",
                    "--device", "cpu", "--num-envs", "2", "--rollout-steps", "4",
                    "--updates", "1", "--minibatch-size", "4", "--epochs", "1",
                    "--episode", "combat", "--sampler", "act1_starter_strong",
                    "--ascension", "10", "--eval-every", "0", "--save-every", "0",
                ])
            self.assertEqual(rc, 0)
            run_dir = Path(d) / "cli"
            self.assertTrue((run_dir / "metrics.jsonl").is_file())
            self.assertTrue((run_dir / "checkpoint.pt").is_file())
            printed = json.loads(out.getvalue())
            self.assertEqual(printed["update"], 1)
