"""Tests for the feature implementations against theory and independent references."""
import inspect
from pathlib import Path
import sys
import unittest

import numpy as np
from scipy import fft, linalg, signal

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tools")]
from features import extract, feature_names, load_config, select_columns  # noqa: E402
from features.cepstrum import dct_matrix, delta, lfcc, mfcc  # noqa: E402
from features.filterbanks import hz_to_mel, mel_to_hz, triangular_filters  # noqa: E402
from features.lpc import autocorrelation, envelope, levinson_durbin, lpc  # noqa: E402
from features.pipeline import GROUPS, analyse  # noqa: E402
from features.stft import frame_signal, hann, stft  # noqa: E402

RATE = 16000
CONFIG = load_config()
RNG = np.random.default_rng(42)
TIME = np.arange(RATE) / RATE
SIGNALS = {
    "sinusoid": 0.5 * np.sin(2 * np.pi * 1000 * TIME),
    "sinusoids": sum(0.2 * np.sin(2 * np.pi * f * TIME) for f in (500, 1500, 4000)),
    "chirp": 0.5 * signal.chirp(TIME, 200, 1, 7000), "impulse": np.eye(1, RATE, 5000)[0],
    "noise": RNG.normal(0, 0.1, RATE), "zero": np.zeros(RATE), "short": RNG.normal(0, 0.1, 150)}


def reference_stft(x):
    """scipy.signal.stft with the same window, no padding, and its scaling removed."""
    x = np.pad(x, (0, max(400 - len(x), 0)))
    window = signal.get_window("hann", 400, fftbins=True)
    return signal.stft(x, RATE, window, 400, 240, 512, boundary=None, padded=False, scaling="spectrum")[2].T * window.sum()


class StftTest(unittest.TestCase):
    def test_window_and_shape(self):
        self.assertTrue(np.allclose(hann(400), signal.get_window("hann", 400, fftbins=True), atol=1e-15))
        for count, frames in ((1, 1), (399, 1), (400, 1), (559, 1), (560, 2), (16000, 98)):
            result = stft(np.ones(count), RATE)
            self.assertEqual(result.spectrum.shape, (frames, 257))
        self.assertEqual((result.frequencies[0], result.frequencies[1], result.frequencies[-1]), (0, 31.25, 8000))
        self.assertTrue(np.allclose(result.times[:2], [0.0125, 0.0225]))

    def test_agreement_with_scipy(self):
        for name, x in SIGNALS.items():
            self.assertLess(np.abs(stft(x, RATE).spectrum - reference_stft(x)).max(), 1e-11, name)

    def test_definition_without_fft(self):
        x = SIGNALS["noise"][:720]
        kernel = np.exp(-2j * np.pi * np.outer(np.arange(400), np.arange(257)) / 512)
        self.assertLess(np.abs((frame_signal(x, 400, 160) * hann(400)) @ kernel - stft(x, RATE).spectrum).max(), 1e-10)

    def test_peak_frequencies(self):
        result = stft(SIGNALS["sinusoid"], RATE)
        self.assertTrue((result.frequencies[result.magnitude.argmax(axis=1)] == 1000).all())
        self.assertTrue(np.allclose(result.magnitude.max(axis=1), 0.5 * hann(400).sum() / 2, rtol=1e-3))
        mean = stft(SIGNALS["sinusoids"], RATE).magnitude.mean(axis=0)
        self.assertEqual([result.frequencies[i] for i in signal.find_peaks(mean, height=mean.max() / 2)[0]], [500, 1500, 4000])

    def test_time_alignment(self):
        result = stft(SIGNALS["chirp"], RATE)
        self.assertLess(np.abs(result.frequencies[result.magnitude.argmax(axis=1)] - (200 + 6800 * result.times)).max(), 40)
        energy = stft(SIGNALS["impulse"], RATE).power.sum(axis=1)
        self.assertLess(abs(result.times[energy.argmax()] - 5000 / RATE), 0.005 + 1e-9)
        self.assertEqual(int((energy > 0).sum()), 3)

    def test_energy(self):
        for name in ("noise", "chirp", "impulse"):
            result = stft(SIGNALS[name], RATE)
            two_sided = result.magnitude ** 2
            total = (two_sided[:, 0] + two_sided[:, -1] + 2 * two_sided[:, 1:-1].sum(axis=1)) / 512
            direct = ((frame_signal(SIGNALS[name], 400, 160) * hann(400)) ** 2).sum(axis=1)
            self.assertTrue(np.allclose(total, direct, rtol=1e-12, atol=1e-15), name)
        self.assertAlmostEqual(stft(SIGNALS["noise"], RATE).power[:, 5:-5].mean() / 0.01, 1, delta=0.05)

    def test_bad_input(self):
        for bad in (np.zeros(0), np.array([np.nan]), np.zeros((2, 500))):
            with self.assertRaises(ValueError):
                stft(bad, RATE)


class CepstrumTest(unittest.TestCase):
    def test_filters_against_reference(self):
        from transformers.audio_utils import mel_filter_bank
        self.assertAlmostEqual(float(hz_to_mel(1000)), 1000, delta=0.02)
        self.assertTrue(np.allclose(mel_to_hz(hz_to_mel(np.arange(0, 8001, 50))), np.arange(0, 8001, 50)))
        bins = np.arange(257) * 31.25
        for count in (40, 80):
            ours = triangular_filters(bins, count, 0, 8000, "mel")
            self.assertLess(np.abs(ours.T - mel_filter_bank(257, count, 0, 8000, RATE)).max(), 1e-12)
        linear = triangular_filters(bins, 40, 0, 8000, "linear")
        edges = np.linspace(0, 8000, 42)
        self.assertLess(np.abs(linear - [np.interp(bins, edges[i:i + 3], [0, 1, 0]) for i in range(40)]).max(), 1e-12)
        inside = (bins >= edges[1]) & (bins <= edges[-2])
        self.assertTrue(np.allclose(linear.sum(axis=0)[inside], 1))

    def test_dct(self):
        full, x = dct_matrix(40, 40), RNG.normal(size=(5, 40))
        self.assertTrue(np.allclose(full @ full.T, np.eye(40), atol=1e-13))
        self.assertTrue(np.allclose(x @ dct_matrix(20, 40).T, fft.dct(x, type=2, norm="ortho")[:, :20], atol=1e-13))

    def test_mfcc_and_lfcc_against_reference(self):
        from transformers.audio_utils import mel_filter_bank
        edges = np.linspace(0, 8000, 42)
        linear = np.array([np.interp(np.arange(257) * 31.25, edges[i:i + 3], [0, 1, 0]) for i in range(40)]).T
        for name, x in SIGNALS.items():
            power = np.abs(reference_stft(x)) ** 2 / (signal.get_window("hann", 400) ** 2).sum()
            for ours, bank in ((mfcc, mel_filter_bank(257, 40, 0, 8000, RATE)), (lfcc, linear)):
                expected = fft.dct(np.log(np.maximum(power @ bank, 1e-10)), type=2, norm="ortho")[:, :20]
                self.assertLess(np.abs(ours(stft(x, RATE), CONFIG["cepstrum"]) - expected).max(), 1e-7, name)

    def test_gain_changes_only_c0(self):
        a, b = (mfcc(stft(SIGNALS["noise"] * g, RATE), CONFIG["cepstrum"]) for g in (1, 2))
        self.assertTrue(np.allclose(b[:, 1:], a[:, 1:], atol=1e-10))
        self.assertTrue(np.allclose(b[:, 0] - a[:, 0], np.log(4) * np.sqrt(40)))

    def test_delta(self):
        x = RNG.normal(size=(50, 3))
        self.assertTrue(np.allclose(delta(x), signal.savgol_filter(x, 5, 1, deriv=1, axis=0, mode="nearest"), atol=1e-12))
        self.assertTrue(np.allclose(delta(np.arange(20.0)[:, None])[2:-2], 1))
        self.assertTrue((delta(np.ones((1, 4))) == 0).all())


class LpcTest(unittest.TestCase):
    def test_levinson_against_toeplitz_solver(self):
        frames = frame_signal(np.convolve(SIGNALS["noise"], [1, 0.8, 0.3]), 400, 160) * hann(400)
        r = autocorrelation(frames, 16)
        a, k, error, unstable = levinson_durbin(r)
        self.assertFalse(unstable.any())
        for i in range(len(r)):
            solved = linalg.solve_toeplitz(r[i, :16], -r[i, 1:])
            self.assertLess(np.abs(a[i, 1:] - solved).max(), 1e-8)
            self.assertAlmostEqual(error[i] / (r[i, 0] + solved @ r[i, 1:]), 1, places=8)

    def test_known_process(self):
        true = np.array([1, -1.6, 0.9])
        x = signal.lfilter([1], true, np.random.default_rng(0).normal(0, 0.01, 5 * RATE))
        result = lpc(x, RATE, 400, 160, {**CONFIG["lpc"], "order": 2})
        self.assertLess(np.abs(result.polynomial.mean(axis=0) - true).max(), 0.03)

    def test_residual_and_stability(self):
        for name in ("noise", "chirp", "sinusoid"):
            result = lpc(SIGNALS[name], RATE, 400, 160, CONFIG["lpc"])
            self.assertTrue(result.valid.all(), name)
            self.assertLess(np.abs(result.reflection).max(), 1)
            self.assertLess(max(np.abs(np.roots(p)).max() for p in result.polynomial), 1)
            # E = a'(R + d r0 I)a, so the residual energy a'Ra is E - d r0 |a|^2, not exactly E.
            extra = CONFIG["lpc"]["regularization"] * result.frame_energy * (result.polynomial ** 2).sum(axis=1)
            self.assertTrue(np.allclose(result.residual_energy + extra, result.error, rtol=1e-6, atol=0), name)
            self.assertTrue((result.residual_energy < result.error).all(), name)
        frame = 7
        expected = np.convolve(frame_signal(SIGNALS["chirp"], 400, 160)[frame] * hann(400), lpc(SIGNALS["chirp"], RATE, 400, 160, CONFIG["lpc"]).polynomial[frame])
        self.assertTrue(np.allclose(lpc(SIGNALS["chirp"], RATE, 400, 160, CONFIG["lpc"]).residual[frame], expected, atol=1e-10))

    def test_silent_and_unstable_frames_are_flagged(self):
        x = SIGNALS["noise"].copy()
        x[:RATE // 2] = 0
        result = lpc(x, RATE, 400, 160, CONFIG["lpc"])
        self.assertGreater(result.silent.sum(), 40)
        self.assertTrue(np.isfinite(result.polynomial).all() and np.isfinite(result.residual).all())
        self.assertTrue(levinson_durbin(np.array([[1.0, 1.5, 0.2], [0.0, 0.0, 0.0]]))[3].all())

    def test_envelope_scale(self):
        result, power = lpc(SIGNALS["noise"], RATE, 400, 160, CONFIG["lpc"]), stft(SIGNALS["noise"], RATE).power
        shape = envelope(result.polynomial, result.error, 512, (hann(400) ** 2).sum())
        self.assertAlmostEqual(shape.mean() / power.mean(), 1, delta=0.03)


class PipelineTest(unittest.TestCase):
    sizes = {"F1": 40, "F2": 120, "F3": 40, "F4": 120, "F5": 32, "F6": 10, "F7": 282}

    def test_dimensions_and_names(self):
        names = feature_names(CONFIG)
        vector, log_mel, counts = extract(SIGNALS["noise"], RATE, CONFIG)
        self.assertEqual((len(names), len(set(names)), len(vector)), (282, 282, 282))
        self.assertEqual((log_mel.shape, log_mel.dtype), ((98, 80), np.float32))
        self.assertEqual({g: len(select_columns(names, g)) for g in GROUPS}, self.sizes)
        self.assertEqual(len(select_columns(names, "F7", exclude_energy=True)), 282 - 14)
        for word in ("source", "speaker", "generator", "label", "sample", "file"):
            self.assertFalse(any(word in n for n in names))

    def test_names_match_values(self):
        names, x = feature_names(CONFIG), SIGNALS["chirp"]
        frames, vector = analyse(x, RATE, CONFIG), extract(x, RATE, CONFIG)[0]
        value = dict(zip(names, vector))
        self.assertAlmostEqual(value["mfcc_static_c03_mean"], frames["mfcc"][:, 3].mean())
        self.assertAlmostEqual(value["lfcc_static_c19_std"], frames["lfcc"][:, 19].std())
        self.assertAlmostEqual(value["mfcc_delta2_c05_std"], delta(delta(frames["mfcc"]))[:, 5].std())
        self.assertAlmostEqual(value["lpc_a02_mean"], frames["lpc"].polynomial[:, 2].mean())
        self.assertAlmostEqual(value["lpc_log_residual_energy_mean"], np.log(frames["lpc"].residual_energy / 416).mean())

    def test_level_affects_only_energy_columns(self):
        names = feature_names(CONFIG)
        a, b = (extract(SIGNALS["noise"] * g, RATE, CONFIG)[0] for g in (1, 0.5))
        keep = select_columns(names, "F7", exclude_energy=True)
        self.assertTrue(np.allclose(a[keep], b[keep], atol=1e-8))
        changed = {names[i] for i in np.flatnonzero(np.abs(a - b) > 1e-6)}
        self.assertEqual(changed, {"mfcc_static_c00_mean", "lfcc_static_c00_mean", "lpc_log_residual_energy_mean"})

    def test_interface_and_edge_cases(self):
        self.assertEqual(list(inspect.signature(extract).parameters), ["samples", "rate", "config"])
        self.assertTrue(np.isfinite(extract(SIGNALS["short"], RATE, CONFIG)[0]).all())
        with self.assertRaises(ValueError):
            extract(SIGNALS["zero"], RATE, CONFIG)
        with self.assertRaises(ValueError):
            extract(SIGNALS["noise"], 8000, CONFIG)


if __name__ == "__main__":
    unittest.main()
