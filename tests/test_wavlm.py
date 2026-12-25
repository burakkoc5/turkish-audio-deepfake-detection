"""Tests for the WavLM embeddings: pooling, padding-free batches, layer numbering and the resumable cache."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
import warnings

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tools")]
import extract_wavlm as tool  # noqa: E402
from features import wavlm  # noqa: E402
from features.wavlm.encoder import MODEL_DIR  # noqa: E402

warnings.filterwarnings("ignore", message="Support for mismatched")
CONFIG = wavlm.load_config()
RNG = np.random.default_rng(42)


def noise(seconds):
    return (0.05 * RNG.normal(size=int(16000 * seconds))).astype(np.float32)


class PoolingTest(unittest.TestCase):
    def test_mean_and_population_deviation(self):
        self.assertTrue(np.allclose(wavlm.pool(np.array([[1.0, 5.0], [3.0, 5.0]])), [2, 5, 1, 0]))

    def test_one_frame_has_no_deviation_and_none_is_refused(self):
        self.assertTrue(np.array_equal(wavlm.pool(np.ones((1, 3))), [1, 1, 1, 0, 0, 0]))
        with self.assertRaises(ValueError):
            wavlm.pool(np.zeros((0, 3)))

    def test_names_support_the_hybrid_vector(self):
        names = wavlm.column_names(12)
        classical = json.loads((ROOT / "data/manifests/feature_names.json").read_text(encoding="utf-8")) if (ROOT / "data/manifests/feature_names.json").exists() else [f"c{i}" for i in range(282)]
        self.assertEqual((len(names), len(set(names + classical))), (1536, 1818))
        self.assertEqual((names[0], names[768]), ("wavlm_l12_mean_0", "wavlm_l12_std_0"))


@unittest.skipUnless((MODEL_DIR / "pytorch_model.bin").exists(), "the local model is not available")
class EncoderTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.encoder = wavlm.WavlmEncoder()

    def test_frozen(self):
        net = self.encoder.model
        self.assertFalse(any(m.training for m in net.modules()) or any(p.requires_grad for p in net.parameters()))

    def test_shape_and_repeatability(self):
        x = noise(1.0)
        first = self.encoder.embed(x, 16000)
        self.assertEqual((first.shape, first.dtype), ((4, 1536), np.float32))
        self.assertTrue(np.array_equal(first, self.encoder.embed(x, 16000)))

    def test_equal_lengths_match_single_clips_and_padding_does_not(self):
        x, same, longer = noise(1.2), noise(1.2), noise(3.0)
        alone = self.encoder.embed(x, 16000)
        pooled = lambda batch: np.stack([wavlm.pool(self.encoder.hidden(batch, 16000)[0][k]) for k in CONFIG["layers"]])
        self.assertLess(np.abs(pooled([x, same]) - alone).max(), 1e-5)
        self.assertGreater(np.abs(pooled([x, longer]) - alone).max(), 1e-3)

    def test_layers_come_from_one_pass_in_transformer_numbering(self):
        x, calls, seen = noise(1.0), [], {}
        net = self.encoder.model
        hooks = [net.feature_extractor.register_forward_hook(lambda *a: calls.append(1))]
        hooks += [net.encoder.layers[k - 1].register_forward_hook(lambda m, i, o, k=k: seen.__setitem__(k, o[0][0].clone().numpy())) for k in CONFIG["layers"]]
        found = self.encoder.hidden([x], 16000)[0]
        for h in hooks:
            h.remove()
        self.assertEqual(len(calls), 1)
        self.assertTrue(all(np.array_equal(found[k], seen[k]) for k in CONFIG["layers"]))

    def test_wrong_rate_and_stereo_are_refused(self):
        with self.assertRaises(ValueError):
            self.encoder.embed(noise(1.0), 8000)
        with self.assertRaises(ValueError):
            self.encoder.embed(np.zeros((16000, 2), np.float32), 16000)


class FakeEncoder:
    """Stands in for the model: a value per clip, and it can stop like an interrupted run."""

    def __init__(self, stop_after=None):
        self.model, self.calls, self.stop_after = torch.nn.Linear(1, 1), 0, stop_after

    def embed(self, samples, rate):
        if self.calls == self.stop_after:
            raise KeyboardInterrupt
        self.calls += 1
        return np.full((4, 1536), samples.sum(), np.float32)


class CacheTest(unittest.TestCase):
    def setUp(self):
        self.read, self.folder = tool.read_audio, tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.addCleanup(lambda: setattr(tool, "read_audio", self.read))
        tool.read_audio = lambda row: (np.array([float(row["sample_id"])], np.float32), 16000)
        self.rows = [{"sample_id": str(i), "source": "mms", "split": "train", "input_audio_hash": hashlib.sha256(bytes([i])).hexdigest()} for i in range(60)]
        self.path = Path(self.folder.name)

    def run_with(self, encoder, rows=None, config=CONFIG):
        tool.extract(rows or self.rows, self.path, config, encoder)
        return encoder.calls

    def test_resume_repairs_and_never_repeats(self):
        with self.assertRaises(KeyboardInterrupt):
            self.run_with(FakeEncoder(stop_after=30))
        self.assertEqual(self.run_with(FakeEncoder()), 35)  # 25 were saved before the stop.
        self.assertEqual(self.run_with(FakeEncoder()), 0)
        store = np.lib.format.open_memmap(self.path / "embeddings.npy", mode="r+")
        self.assertTrue(np.array_equal(store[:, 0, 0], np.arange(60)))
        store[3, 1, 5] = -1
        store.flush()
        del store
        self.assertEqual(self.run_with(FakeEncoder()), 1)

    def test_other_audio_is_redone_and_other_settings_are_refused(self):
        self.run_with(FakeEncoder())
        self.assertEqual(self.run_with(FakeEncoder(), [{**self.rows[0], "input_audio_hash": "new"}, *self.rows[1:]]), 1)
        with self.assertRaises(SystemExit):
            self.run_with(FakeEncoder(), config={**CONFIG, "config_hash": "other"})


if __name__ == "__main__":
    unittest.main()
