import dataclasses
import unittest

import numpy as np
import torch
from ppo_lab.ppo import (
    PPOConfig, masked_distribution, sample_actions, greedy_actions,
    masked_entropy, compute_gae,
)


class TestPPOConfig(unittest.TestCase):
    def test_defaults_and_frozen(self):
        cfg = PPOConfig()
        self.assertEqual(
            dataclasses.asdict(cfg),
            {
                "gamma": 0.99,
                "lam": 0.95,
                "clip": 0.2,
                "epochs": 4,
                "minibatch_size": 2048,
                "lr": 3e-4,
                "entropy_coef": 0.01,
                "value_coef": 0.5,
                "max_grad_norm": 0.5,
                "max_kl": 0.05,
            },
        )
        with self.assertRaises(dataclasses.FrozenInstanceError):
            cfg.gamma = 0.5


class TestMasked(unittest.TestCase):
    def test_illegal_zero_probability(self):
        logits = torch.zeros(2, 4)
        mask = torch.tensor([[True, False, True, False], [False, True, False, True]])
        dist = masked_distribution(logits, mask)
        probs = dist.probs
        self.assertTrue(torch.allclose(probs.sum(-1), torch.ones(2)))
        self.assertTrue((probs[~mask] == 0).all())
        self.assertTrue(torch.allclose(probs[mask], torch.full_like(probs[mask], 0.5)))
        self.assertTrue(torch.allclose(masked_entropy(logits, mask), torch.full((2,), np.log(2.0))))

    def test_no_legal_raises(self):
        with self.assertRaises(ValueError):
            masked_distribution(torch.zeros(1, 4), torch.zeros(1, 4, dtype=torch.bool))

    def test_sample_and_greedy_legal(self):
        torch.manual_seed(0)
        logits = torch.tensor([[5.0, 1.0, -3.0, 0.0]] * 10)
        mask = torch.tensor([[True, True, True, False]] * 10)
        actions, logp = sample_actions(logits, mask)
        self.assertTrue(mask.gather(1, actions[:, None]).all())
        self.assertEqual(greedy_actions(logits, mask).unique().tolist(), [0])
        self.assertTrue(torch.isfinite(logp).all())

    def test_validation_rejects_shape_and_dtype(self):
        mask = torch.tensor([[True, False], [False, True]])
        with self.assertRaises(ValueError):
            masked_distribution(torch.zeros(1, 2), mask)
        with self.assertRaises(TypeError):
            masked_distribution(torch.zeros(2, 2, dtype=torch.long), mask)
        with self.assertRaises(TypeError):
            masked_distribution(torch.zeros(2, 2), mask.to(torch.int8))
        with self.assertRaises(ValueError):
            masked_distribution(torch.zeros(2), torch.tensor([True, False]))

    def test_entropy_matches_reference(self):
        logits = torch.tensor([[1.0, 2.0, -1.0]])
        mask = torch.tensor([[True, True, False]])
        reference = torch.distributions.Categorical(
            logits=logits.masked_fill(~mask, float("-inf"))
        ).entropy()
        self.assertTrue(torch.allclose(masked_entropy(logits, mask), reference))

    def test_all_helpers_reject_no_legal_action(self):
        logits = torch.zeros(1, 4)
        mask = torch.zeros(1, 4, dtype=torch.bool)
        for fn in (masked_distribution, sample_actions, greedy_actions, masked_entropy):
            with self.assertRaises(ValueError):
                fn(logits, mask)

    def test_illegal_logits_are_ignored(self):
        logits = torch.tensor([[0.0, 100.0], [0.0, 100.0]])
        mask = torch.tensor([[True, False], [True, False]])
        dist = masked_distribution(logits, mask)
        self.assertTrue(torch.allclose(dist.probs[:, 0], torch.ones(2)))
        self.assertTrue(torch.equal(dist.probs[:, 1], torch.zeros(2)))
        self.assertTrue(torch.allclose(masked_entropy(logits, mask), torch.zeros(2)))

    def test_greedy_ignores_illegal_logits(self):
        logits = torch.tensor([[0.0, 100.0, 0.0]])
        mask = torch.tensor([[True, False, True]])
        self.assertEqual(greedy_actions(logits, mask).tolist(), [0])

    def test_entropy_gradient_is_finite(self):
        logits = torch.tensor(
            [[0.3, 0.0, -1.2, 0.7], [0.0, 2.0, 0.0, 0.0]], requires_grad=True
        )
        mask = torch.tensor([[True, False, True, False], [False, True, False, True]])
        masked_entropy(logits, mask).sum().backward()
        self.assertTrue(torch.isfinite(logits.grad).all())


class TestGAE(unittest.TestCase):
    def test_terminal_and_truncated(self):
        r = np.array([[1.0], [2.0]], dtype=np.float32)
        v = np.array([[0.5], [0.3]], dtype=np.float32)
        dones = np.array([[False], [True]])
        last = np.array([0.2], dtype=np.float32)
        adv, ret = compute_gae(r, v, dones, np.zeros((2, 1), np.float32), last, 0.9, 0.5)
        self.assertAlmostEqual(float(adv[1, 0]), 1.7, places=5)
        self.assertAlmostEqual(float(adv[0, 0]), 1.535, places=5)
        np.testing.assert_allclose(ret, adv + v)
        adv2, _ = compute_gae(r, v, dones, np.array([[0.0], [0.7]], np.float32), last, 0.9, 0.5)
        self.assertAlmostEqual(float(adv2[1, 0]), 2.0 + 0.9 * 0.7 - 0.3, places=5)

    def test_last_value_bootstrap(self):
        r = np.zeros((1, 1), np.float32)
        v = np.zeros((1, 1), np.float32)
        adv, _ = compute_gae(r, v, np.array([[False]]), np.zeros((1, 1), np.float32),
                             np.array([1.0], np.float32), 0.5, 1.0)
        self.assertAlmostEqual(float(adv[0, 0]), 0.5, places=6)

    def test_validation_rejects_bad_shapes(self):
        r = np.zeros((2, 1), np.float32)
        v = np.zeros((2, 1), np.float32)
        dones = np.zeros((2, 1), bool)
        bootstrap = np.zeros((2, 1), np.float32)
        last = np.zeros(1, np.float32)
        with self.assertRaises(ValueError):
            compute_gae(r[:, 0], v, dones, bootstrap, last, 0.9, 0.5)
        with self.assertRaises(ValueError):
            compute_gae(r, np.zeros((1, 1), np.float32), dones, bootstrap, last, 0.9, 0.5)
        with self.assertRaises(ValueError):
            compute_gae(r, v, np.zeros((2,), bool), bootstrap, last, 0.9, 0.5)
        with self.assertRaises(ValueError):
            compute_gae(r, v, dones, np.zeros((3, 1), np.float32), last, 0.9, 0.5)
        with self.assertRaises(ValueError):
            compute_gae(r, v, dones, bootstrap, np.zeros(2, np.float32), 0.9, 0.5)

    def test_float32_outputs_and_bootstrap_only_when_done(self):
        adv, ret = compute_gae(
            np.zeros((1, 1), np.float64),
            np.zeros((1, 1), np.float64),
            np.array([[False]]),
            np.array([[9.0]]),
            np.array([0.25]),
            0.5,
            0.5,
        )
        self.assertEqual(adv.dtype, np.float32)
        self.assertEqual(ret.dtype, np.float32)
        self.assertAlmostEqual(float(adv[0, 0]), 0.5 * 0.25, places=6)
