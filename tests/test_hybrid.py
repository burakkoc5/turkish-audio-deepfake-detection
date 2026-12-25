"""Tests for the logistic regression, the MLP, the fused input and the selection rules."""
from pathlib import Path
import sys
import unittest

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tools")]
import hybrid_data  # noqa: E402
from models import linear, mlp, svm  # noqa: E402
from models.metrics import ClusterBootstrap, at_threshold  # noqa: E402

CONFIG = mlp.load_config()
RNG = np.random.default_rng(42)


def data(clips=400, size=20, shift=1.0):
    y = np.arange(clips) % 2
    return RNG.normal(size=(clips, size)) * 3 + 5 + shift * y[:, None], y


class LinearTest(unittest.TestCase):
    def test_alpha_one_is_the_c_one_optimum(self):
        x, y = data(shift=0.5)
        pipeline = linear.make_lr({**CONFIG["logistic_regression"], "tol": 1e-8}, 42).fit(x, y)
        self.assertTrue(linear.converged(pipeline))
        self.assertLess(linear.largest_gradient(pipeline, x, y), 1e-6)

    def test_positive_score_means_synthetic(self):
        x, y = data(shift=3.0)
        found = svm.scores(linear.make_lr(CONFIG["logistic_regression"], 42).fit(x, y), x)
        self.assertGreater(found[y == 1].mean(), found[y == 0].mean())


class MlpTest(unittest.TestCase):
    def test_parameter_counts(self):
        for size, count in ((282, 40385), (1536, 200897), (1818, 236993)):
            self.assertEqual(sum(p.numel() for p in mlp.make_mlp(size, CONFIG["mlp"]).parameters()), count)

    def test_training_is_repeatable_and_returns_the_best_epoch(self):
        x, y = data()
        settings = {**CONFIG["mlp"], "max_epochs": 6}
        runs = [mlp.fit(x[:300], y[:300], x[300:], y[300:], settings, 42) for _ in range(2)]
        a, b = (mlp.logits(m, x[300:], s.mean_, s.scale_) for m, s, _, _ in runs)
        self.assertTrue(np.array_equal(a, b))
        history, best = runs[0][2], runs[0][3]
        losses = [h["common_loss"] for h in history]
        self.assertEqual(best, int(np.argmin(losses)) + 1)
        self.assertEqual(mlp.bce(y[300:], a), min(losses))

    def test_initial_weights_depend_on_the_seed_only(self):
        x, y = data(64)
        found = []
        for shift, seed in ((0, 42), (9, 42), (0, 43)):
            mlp.fit(x + shift, y, x, y, {**CONFIG["mlp"], "max_epochs": 1}, seed, lambda m: found.append(m[0].weight.detach().clone()))
        self.assertTrue(torch.equal(found[0], found[1]))
        self.assertFalse(torch.equal(found[0], found[2]))

    def test_scaler_uses_training_clips_only(self):
        x, y = data(128)
        _, scaler, _, _ = mlp.fit(x, y, x + 100, y, {**CONFIG["mlp"], "max_epochs": 1}, 42)
        self.assertTrue(np.allclose(scaler.mean_, x.mean(axis=0)))

    def test_logit_does_not_depend_on_the_batch(self):
        x, _ = data(50)
        model, unit = mlp.make_mlp(20, CONFIG["mlp"]), (np.zeros(20), np.ones(20))
        self.assertTrue(np.allclose(mlp.logits(model, x, *unit)[7], mlp.logits(model, x[7:8], *unit)[0], atol=1e-5))


class FusionTest(unittest.TestCase):
    def test_columns(self):
        if not (ROOT / "data/manifests/feature_names.json").exists():
            self.skipTest("local manifests are not available")
        w, c, h = (hybrid_data.names_of(k, 9) for k in ("wavlm", "classical", "hybrid"))
        self.assertEqual((len(w), len(c), len(h), len(set(h))), (1536, 282, 1818, 1818))
        self.assertEqual(h, w + c)
        self.assertEqual(h[0], "wavlm_l9_mean_0")

    def test_clips_are_found_by_id_not_by_position(self):
        f = hybrid_data.Features.__new__(hybrid_data.Features)
        rows = [{"source": "mms", "sample_id": str(i)} for i in range(5)]
        f.config, f.store = {"layers": [3, 6, 9, 12]}, np.zeros((5, 4, 1536), np.float32)
        f.store[:, 2, :] = np.arange(5)[::-1, None]  # The cache holds the clips in reverse order.
        f.embedded = {("mms", str(i)): {9: (4 - i, hybrid_data.layer_hashes(f.store[4 - i, 2:3])[0])} for i in range(5)}
        f.vectors, f.classical = np.arange(5)[:, None] * np.ones((5, 282)), {("mms", str(i)): i for i in range(5)}
        found = f.matrix(rows, "hybrid", 9)
        self.assertTrue(np.array_equal(found, np.arange(5)[:, None] * np.ones((5, 1818))))
        f.store[1, 2, 7] += 1
        with self.assertRaises(ValueError):
            f.matrix(rows, "hybrid", 9)

    def test_mms_validation_is_refused(self):
        base = {"split": "validation", "sample_id": "1"}
        rows = [{**base, "source": "common_voice", "role": "real_core"}, {**base, "source": "mms", "role": "mms"}]
        self.assertEqual(len(hybrid_data.common_rows(rows)), 1)
        with self.assertRaises(ValueError):
            hybrid_data.common_rows([{**rows[1], "role": "alania_core"}])


class BootstrapRateTest(unittest.TestCase):
    def test_rates_match_the_metrics_when_every_cluster_is_drawn_once(self):
        y, s = np.array([0] * 6 + [1] * 6), RNG.normal(size=12)
        b = ClusterBootstrap(y, np.repeat(np.arange(6), 2), 3, 42)
        b.sides = [(codes, size, np.ones_like(weights)) for codes, size, weights in b.sides]
        fpr, fnr = b.rates(s, 0.1)
        found = at_threshold(y, s, 0.1)
        self.assertTrue(np.allclose(fpr, found["fpr"]) and np.allclose(fnr, found["fnr"]))


if __name__ == "__main__":
    unittest.main()
