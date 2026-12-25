"""Tests for the shared preprocessing, the MP3 history step and the E01 tool."""
import inspect
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tools")]
from audio_prep import load_config, preprocess_file, preprocess_waveform  # noqa: E402
from audio_prep.codec_history import PROFILES, encode_mp3, find_ffmpeg  # noqa: E402
from audio_prep.preprocess import activity, frame_levels, resample  # noqa: E402
import preprocess_dataset as dataset  # noqa: E402
import run_e01 as e01  # noqa: E402

CONFIG = load_config()
RATE = 16000


def tone(frequency, seconds, rate, level=0.1):
    return level * np.sin(2 * np.pi * frequency * np.arange(round(seconds * rate)) / rate)


def speech_like(rate=RATE, before=0.5, seconds=1.0, after=0.7, level=0.1, noise=0.0, seed=0):
    rng = np.random.default_rng(seed)
    wave = np.concatenate([np.zeros(round(before * rate)), tone(440, seconds, rate, level), np.zeros(round(after * rate))])
    return wave + rng.normal(0, noise, len(wave)) if noise else wave


class ResampleTest(unittest.TestCase):
    def test_unit_gain_for_every_rate_pair(self):
        for source, target in ((48000, 16000), (32000, 16000), (44100, 16000), (48000, 32000), (16000, 32000), (16000, 48000), (24000, 16000)):
            wave = resample(tone(1000, 1, source), source, target)
            middle = wave[target // 4: -target // 4]
            self.assertAlmostEqual(20 * np.log10(np.sqrt((middle ** 2).mean()) / (0.1 / 2 ** 0.5)), 0, delta=0.02, msg=(source, target))

    def test_no_aliasing(self):
        wave = resample(tone(9000, 1, 48000), 48000, 16000)[2000:-2000]
        self.assertLess(20 * np.log10(np.abs(wave).max() / 0.1), -75)

    def test_upsampling_adds_no_high_frequencies(self):
        rng = np.random.default_rng(0)
        wave = resample(rng.normal(0, 0.1, 32000), 16000, 48000)
        power = np.abs(np.fft.rfft(wave[4800:-4800] * np.hanning(len(wave) - 9600))) ** 2
        freqs = np.fft.rfftfreq(len(wave) - 9600, 1 / 48000)
        self.assertLess(10 * np.log10(power[freqs > 8100].mean() / power[freqs < 7500].mean()), -75)


class ChainTest(unittest.TestCase):
    def test_edges_level_and_format(self):
        for rate in (16000, 32000, 48000):
            result = preprocess_waveform(speech_like(rate), rate, CONFIG)
            self.assertEqual((result.rate, result.samples.dtype, result.samples.ndim), (RATE, np.float32, 1))
            self.assertAlmostEqual(len(result.samples) / RATE, 1.2, delta=0.03)
            self.assertAlmostEqual(result.info["active_rms_out_dbfs"], -20, places=6)

    def test_inner_pause_is_kept(self):
        wave = np.concatenate([speech_like(after=0.0), np.zeros(RATE), speech_like(before=0.0)])
        self.assertAlmostEqual(len(preprocess_waveform(wave, RATE, CONFIG).samples) / RATE, 3.2, delta=0.03)

    def test_peak_limit_wins_over_level(self):
        wave = speech_like(level=0.01)
        wave[RATE] = 0.5
        result = preprocess_waveform(wave, RATE, CONFIG)
        self.assertTrue(result.info["peak_limited"])
        self.assertAlmostEqual(20 * np.log10(np.abs(result.samples).max()), -1, places=3)
        self.assertGreater(result.info["level_shortfall_db"], 0)

    def test_gain_is_one_constant(self):
        wave = speech_like(noise=1e-4)
        result = preprocess_waveform(wave, RATE, CONFIG)
        start = round(result.info["trimmed_start_s"] * RATE)
        part = wave[start:start + len(result.samples)]
        self.assertTrue(np.allclose(result.samples, part * 10 ** (result.info["applied_gain_db"] / 20), atol=1e-6))

    def test_input_volume_does_not_matter(self):
        wave = speech_like(noise=1e-4)
        a, b = (preprocess_waveform(wave * k, RATE, CONFIG).samples for k in (1, 0.05))
        self.assertTrue(np.allclose(a, b, atol=1e-5))

    def test_click_far_away_is_ignored_but_stop_release_is_kept(self):
        settings, levels = CONFIG["activity"], np.full(200, -90.0)
        levels[100:150] = -20
        levels[10] = -25   # Click 0.9 s before speech.
        levels[170] = -40  # Release 0.2 s after speech.
        active = np.flatnonzero(activity(levels, settings)[0])
        self.assertEqual((active[0], active[-1]), (100, 170))

    def test_noise_raises_the_threshold(self):
        levels, _ = frame_levels(speech_like(noise=0.002), RATE, 0.01)
        self.assertLess(levels.max() - activity(levels, CONFIG["activity"])[1], 39)
        self.assertAlmostEqual(len(preprocess_waveform(speech_like(noise=0.002), RATE, CONFIG).samples) / RATE, 1.2, delta=0.05)

    def test_bad_input_is_an_error(self):
        for bad in (np.zeros(0), np.zeros(RATE), np.full(RATE, np.nan)):
            with self.assertRaises(ValueError):
                preprocess_waveform(bad, RATE, CONFIG)

    def test_interface_has_no_label_or_source(self):
        self.assertEqual(list(inspect.signature(preprocess_waveform).parameters), ["samples", "rate", "config"])
        self.assertEqual(list(inspect.signature(preprocess_file).parameters), ["path", "config"])


class PipelineTest(unittest.TestCase):
    def test_mp3_step_keeps_level_and_is_repeatable(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "in.wav"
            sf.write(str(source), tone(1000, 1, RATE), RATE, subtype="FLOAT")
            for name, (rate, _) in PROFILES.items():
                files = [Path(tmp) / f"{name}_{i}.mp3" for i in range(2)]
                for file in files:
                    encode_mp3(source, file, name, find_ffmpeg(), CONFIG["resampling"])
                self.assertEqual(files[0].read_bytes(), files[1].read_bytes())
                self.assertNotIn(b"Xing", files[0].read_bytes()[:2000])
                wave, found = sf.read(str(files[0]))
                self.assertEqual(found, rate)
                middle = wave[rate // 3: 2 * rate // 3]
                self.assertAlmostEqual(20 * np.log10(np.sqrt((middle ** 2).mean()) / (0.1 / 2 ** 0.5)), 20 * np.log10(0.95), delta=0.02)  # LAME scales its input by 0.95.

    def test_dataset_run_resumes_and_reports_failures(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sf.write(str(root / "good.wav"), speech_like(), RATE, subtype="FLOAT")
            sf.write(str(root / "silent.wav"), np.zeros(RATE), RATE, subtype="FLOAT")
            jobs = [{"sample_id": n, "source": s, "split": "train", "role": "x", "pair_id": "p", "file": f"{n}.wav",
                     "assigned_codec_profile": "32kHz_48kbps", "codec_origin": o}
                    for n, s, o in (("good", "alania", "added"), ("silent", "common_voice", "original"))]
            with mock.patch.multiple(dataset, ROOT=root, INTERIM=root / "mp3", PROCESSED=root / "out", MANIFESTS=root):
                records = [dataset.process(j) for j in jobs]
                self.assertEqual([r["quality_control_status"] for r in records], ["pass", "fail"])
                self.assertIn("no signal", records[1]["failure_reason"])
                again = dataset.process(jobs[0])
                self.assertEqual(records[0]["output_audio_hash"], again["output_audio_hash"])
                log = root / "log.jsonl"
                log.write_text(json.dumps(records[0]) + '\n{"source": "cut', encoding="utf-8")
                self.assertEqual(list(dataset.read_log(log)), [("alania", "good")])


class E01Test(unittest.TestCase):
    def test_equal_error_rate(self):
        labels = np.array([0, 0, 0, 0, 1, 1, 1, 1])
        self.assertAlmostEqual(e01.equal_error_rate(labels, labels.astype(float)), 0)
        self.assertAlmostEqual(e01.equal_error_rate(labels, np.array([.1, .2, .3, .8, .2, .7, .9, .95])), 0.25)
        scores = np.random.default_rng(0).random(20000)
        self.assertAlmostEqual(e01.equal_error_rate((np.arange(20000) % 2), scores), 0.5, delta=0.02)

    def test_scaler_sees_training_rows_only(self):
        x = np.array([[0.0], [2.0], [0.0], [2.0]])
        model = e01.make_model().fit(x, [0, 1, 0, 1])
        model.predict_proba(np.array([[1000.0]]))
        self.assertEqual(model[0].mean_[0], 1.0)

    def test_features_carry_no_identity(self):
        names = set(e01.GROUPS["E01c combined"])
        self.assertFalse(names & {"source", "generator", "speaker", "sample_id", "file", "format", "input_rate_hz", "assigned_codec_profile"})
        self.assertEqual(set(e01.text_features("ışık çok güzel")), set(e01.TEXT))

    def test_test_part_is_never_loaded(self):
        rows = [{"split": s, "source": "common_voice", "sample_id": s, "pair_id": s} for s in ("train", "validation", "test")]
        master = [{**r, "speaker": "a", "normalized_text": "bir iki"} for r in rows]
        with mock.patch.object(e01, "load_inspected", return_value=(rows, rows)), mock.patch.object(e01, "read_csv", return_value=master):
            self.assertEqual({r["split"] for r in e01.load()}, {"train", "validation"})


if __name__ == "__main__":
    unittest.main()
