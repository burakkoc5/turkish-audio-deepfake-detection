"""Tests for the CNN: padding, normalisation, batching, determinism and resuming."""
import copy
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tools")]
import train_cnn  # noqa: E402
from models import cnn, inference  # noqa: E402

CONFIG = cnn.load_config()
RNG = np.random.default_rng(42)
UNIT = (np.zeros(80), np.ones(80))


def clip(frames, shift=0.0):
    return (RNG.normal(size=(frames, 80)) + shift).astype(np.float32)


def trained():
    """A model whose running statistics and weights moved away from their initial values."""
    train_cnn.seed_everything(0)
    model = cnn.make_cnn(CONFIG)
    optimizer = train_cnn.make_optimizer(model, CONFIG["training"])
    for _ in range(3):
        x, n = cnn.collate([clip(int(k)) for k in RNG.integers(98, 300, 8)], UNIT)
        train_cnn.step(model, optimizer, x, n, torch.tensor([0.0, 1.0] * 4), 5.0)
    return model.eval()


class PaddingTest(unittest.TestCase):
    model = trained()

    def test_logit_does_not_depend_on_the_batch(self):
        for frames in (1, 15, 16, 17, 98, 131, 250, 255, 256):
            target = clip(frames)
            alone = cnn.logits(self.model, [target], UNIT)[0]
            for others in ([20, 30], [frames], [700, 400], [40, 699]):
                together = cnn.logits(self.model, [target] + [clip(k, 3.0) for k in others], UNIT)[0]
                self.assertAlmostEqual(alone, together, delta=2e-5, msg=f"{frames} with {others}")

    def test_padding_content_is_ignored(self):
        x, n = cnn.collate([clip(100), clip(300)], UNIT)
        dirty = x.clone()
        dirty[0, :, :, 100:] = 50.0
        for training in (False, True):
            self.model.train(training)
            results = []
            for value in (x, dirty):
                torch.manual_seed(0)
                results.append(copy.deepcopy(self.model)(value, n))
            self.model.eval()
            self.assertTrue(torch.equal(*results))

    def test_extra_padding_changes_nothing_in_training_statistics(self):
        x, n = cnn.collate([clip(96), clip(160)], UNIT)
        states = []
        for value in (x, nn.functional.pad(x, (0, 320))):
            model = copy.deepcopy(self.model).train()
            model(value, n)
            states.append(model.state_dict())
        for name in states[0]:
            self.assertTrue(torch.allclose(states[0][name].float(), states[1][name].float(), atol=1e-5), name)

    def test_padding_follows_standardisation(self):
        x, n = cnn.collate([clip(10), clip(30)], (np.full(80, 5.0), np.full(80, 2.0)))
        self.assertTrue((x[0, :, :, 10:] == 0).all())
        self.assertEqual(n.tolist(), [10, 30])


class ModelTest(unittest.TestCase):
    def test_masked_norm_equals_batch_norm_without_padding(self):
        ours, reference, x = cnn.MaskedBatchNorm2d(4), nn.BatchNorm2d(4), torch.randn(5, 4, 8, 9)
        self.assertTrue(torch.allclose(ours(x, torch.ones(5, 1, 1, 9)), reference(x), atol=1e-5))
        self.assertTrue(torch.allclose(ours.running_var, reference.running_var, atol=1e-6))
        self.assertTrue(torch.allclose(ours.running_mean, reference.running_mean, atol=1e-6))

    def test_shapes_and_size(self):
        model, trace = cnn.make_cnn(CONFIG), []
        out = model(torch.zeros(2, 1, 80, 326), torch.tensor([326, 200]), trace)
        self.assertEqual(tuple(out.shape), (2,))
        self.assertEqual(trace, [(2, 16, 40, 163), (2, 32, 20, 81), (2, 64, 10, 40), (2, 128, 5, 20)])
        self.assertEqual(sum(p.numel() for p in model.parameters()), 97521)

    def test_statistics_use_real_frames(self):
        matrices = [clip(50, 2.0), clip(200, -1.0)]
        mean, std = cnn.fit_statistics(matrices)
        self.assertTrue(np.allclose(mean, np.concatenate(matrices).astype(np.float64).mean(axis=0)))
        self.assertTrue(np.allclose(std, np.concatenate(matrices).astype(np.float64).std(axis=0)))

    def test_order_is_restored(self):
        model, clips = trained(), [clip(k) for k in (300, 100, 200)]
        together = cnn.logits(model, clips, UNIT)
        self.assertTrue(np.allclose(together, [cnn.logits(model, [c], UNIT)[0] for c in clips], atol=2e-5))


class TrainingTest(unittest.TestCase):
    lengths = RNG.integers(98, 700, 1000)

    def test_batches_cover_every_clip_once(self):
        found = train_cnn.batches(self.lengths, 32, 8, 42, 1)
        self.assertEqual(sorted(np.concatenate(found).tolist()), list(range(1000)))
        self.assertFalse(np.array_equal(np.concatenate(found), np.concatenate(train_cnn.batches(self.lengths, 32, 8, 42, 2))))
        self.assertTrue(np.array_equal(np.concatenate(found), np.concatenate(train_cnn.batches(self.lengths, 32, 8, 42, 1))))

    def test_interrupted_run_equals_uninterrupted_run(self):
        config = copy.deepcopy(CONFIG)
        config["training"].update(max_epochs=4, batch_size=8)
        labels = np.arange(48) % 2
        data = {"train": [clip(int(k), 0.3 * y) for k, y in zip(RNG.integers(98, 200, 48), labels)], "train_labels": labels,
                "valid": [clip(120, 0.3 * y) for y in labels[:20]], "valid_labels": labels[:20]}
        torch.set_num_threads(2)
        with tempfile.TemporaryDirectory() as folder:
            whole, _ = train_cnn.fit(data, config, 7, Path(folder) / "whole")
            train_cnn.fit(data, config, 7, Path(folder) / "cut", stop_after=2)
            torch.manual_seed(999)
            resumed, _ = train_cnn.fit(data, config, 7, Path(folder) / "cut")
        self.assertEqual(train_cnn.state_hash(whole["model"]), train_cnn.state_hash(resumed["model"]))
        self.assertEqual([r["common_loss"] for r in whole["history"]], [r["common_loss"] for r in resumed["history"]])
        self.assertEqual(whole["best_epoch"], int(np.argmin([r["common_loss"] for r in whole["history"]])) + 1)

    def test_seed_sets_the_initial_weights(self):
        found = []
        for seed in (42, 42, 43):
            train_cnn.seed_everything(seed)
            found.append(train_cnn.state_hash(cnn.make_cnn(CONFIG).state_dict()))
        self.assertEqual(found[0], found[1])
        self.assertNotEqual(found[0], found[2])

    def test_inference_refuses_other_settings(self):
        with self.assertRaises(ValueError):
            inference.prepare("unused.wav", {"preprocessing_version": "0.9", "feature_config_hash": "x"})


if __name__ == "__main__":
    unittest.main()
