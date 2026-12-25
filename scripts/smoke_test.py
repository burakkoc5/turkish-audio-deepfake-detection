"""End-to-end check of the signal chain on generated audio. No dataset, model weight or network is needed.

A voiced signal with a moving pitch, two pauses and edge silence is written as a 48 kHz WAV file. It then goes
through the project's preprocessing, feature extraction and (untrained) classifiers. The classifier scores have
no meaning; only shapes, limits and agreement with SciPy are checked.
Run from any folder:  python scripts/smoke_test.py
"""
from pathlib import Path
import sys
import tempfile

import numpy as np
from scipy import signal
import soundfile as sf
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from audio_prep import distort, load_config, preprocess_file  # noqa: E402
from audio_prep.codec_history import find_ffmpeg  # noqa: E402
import features  # noqa: E402
from features.stft import stft  # noqa: E402
from models import cnn, mlp  # noqa: E402

failures = 0


def check(name, passed, detail=""):
    global failures
    failures += not passed
    print("PASS" if passed else "FAIL", "|", name, "|", detail)


def voice(rate=48000, seconds=2.4):
    """Harmonics of a 110-150 Hz pitch with a falling spectrum, syllable-like loudness and weak noise."""
    t = np.arange(int(rate * seconds)) / rate
    phase = 2 * np.pi * np.cumsum(130 + 20 * np.sin(2 * np.pi * 0.8 * t)) / rate
    tone = sum(np.sin(k * phase) / k for k in range(1, 40))
    loudness = 0.55 + 0.45 * np.sin(2 * np.pi * 3 * t)
    loudness[(t > 0.9) & (t < 1.1)] = 0
    body = 0.08 * tone * loudness
    silence = np.zeros(int(0.5 * rate))
    return np.r_[silence, body, silence] + 1e-4 * np.random.default_rng(42).normal(size=len(body) + 2 * len(silence)), rate


def main():
    preparation, settings = load_config(), features.load_config()
    samples, rate = voice()
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "generated.wav"
        sf.write(str(path), samples, rate, subtype="FLOAT")
        result = preprocess_file(path, preparation)
    seconds = len(result.samples) / result.rate
    check("mono, 16 kHz, float32", result.rate == 16000 and result.samples.ndim == 1 and result.samples.dtype == np.float32)
    check("edge silence trimmed to 0.1 s", 2.4 <= seconds <= 2.65, f"3.40 s in, {seconds:.2f} s out")
    level = distort.active_level(result.samples.astype(np.float64), preparation["activity"])
    peak = 20 * np.log10(np.abs(result.samples).max())
    check("active level at most -20 dBFS, peak at most -1 dBFS", level <= -19.9 and peak <= -0.99, f"{level:.2f} and {peak:.2f} dBFS")

    x = result.samples.astype(np.float64)
    own = stft(x, 16000).spectrum
    window = signal.get_window("hann", 400, fftbins=True)
    _, _, reference = signal.stft(x, 16000, window=window, nperseg=400, noverlap=240, nfft=512, boundary=None, padded=False)
    reference = reference.T * window.sum()
    check("own STFT equals SciPy", own.shape == reference.shape and np.allclose(own, reference, atol=1e-9 * np.abs(reference).max()), f"{own.shape[0]} frames x {own.shape[1]} bins")

    vector, log_mel, _ = features.extract(result.samples, result.rate, settings)
    names = features.feature_names(settings)
    check("282 classical values, all finite", vector.shape == (282,) == (len(names),) and np.isfinite(vector).all())
    check("log-Mel matrix, frames x 80", log_mel.shape == (own.shape[0], 80) and np.isfinite(log_mel).all(), str(log_mel.shape))

    torch.manual_seed(42)
    network = cnn.make_cnn(cnn.load_config()).eval()
    score = cnn.logits(network, [log_mel], (log_mel.mean(axis=0), log_mel.std(axis=0) + 1e-6))
    check("untrained CNN gives one finite score", len(score) == 1 and np.isfinite(score).all())
    fused = np.r_[np.random.default_rng(42).normal(size=1536), vector][None]  # Random stand-in for the WavLM part.
    perceptron = mlp.make_mlp(1818, mlp.load_config()["mlp"])
    count = sum(p.numel() for p in perceptron.parameters())
    score = mlp.logits(perceptron, fused, np.zeros(1818), np.ones(1818))
    check("untrained fusion MLP accepts 1536 + 282 values", len(score) == 1 and np.isfinite(score).all() and count == 236_993, f"{count:,} weights")

    try:
        ffmpeg = find_ffmpeg()
    except RuntimeError:
        print("SKIP | GSM coding | FFmpeg was not found")
    else:
        import yaml
        codec = yaml.safe_load((ROOT / "configs" / "robustness.yaml").read_text(encoding="utf-8"))["codecs"]["gsm"]
        coded = distort.through_codec(x, codec, 13, ffmpeg, preparation["resampling"])[0]
        share = lambda s: np.sum(np.abs(np.fft.rfft(s))[int(len(s) * 5000 / 16000):] ** 2) / np.sum(np.abs(np.fft.rfft(s)) ** 2)  # noqa: E731
        check("GSM coding removes the band above 5 kHz", share(coded) < 0.01 * share(x), f"share of energy {share(x):.1e} before, {share(coded):.1e} after")
    print("no failures" if not failures else f"{failures} failed")
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
