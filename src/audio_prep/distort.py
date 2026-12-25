"""Label-blind distortions for robustness training and testing: codecs, noise and rooms.

Every function gets samples and parameters only, never a label, a source or a file name.
"""
import subprocess

import numpy as np
from scipy import signal

from .preprocess import activity, frame_levels, resample

RATE = 16000


def active_level(samples, settings, rate=RATE):
    """Active-speech RMS in dBFS, with the activity rule of the shared preprocessing."""
    levels, _ = frame_levels(samples, rate, settings["frame_seconds"])
    mask, _ = activity(levels, settings)
    return float(10 * np.log10(np.mean(10 ** (levels[mask] / 10))))


def rms_db(samples):
    return float(10 * np.log10(np.mean(np.square(samples)) + 1e-20))


def take_segment(noise, start, length):
    """`length` samples from `start`; a shorter recording is repeated."""
    return noise[(start + np.arange(length)) % len(noise)]


def add_noise(speech, segment, snr_db, settings):
    """Return the mixture and the SNR measured again from the difference to the speech."""
    level = active_level(speech, settings)
    mixture = speech + segment * 10 ** ((level - snr_db - rms_db(segment)) / 20)
    return mixture, level - rms_db(mixture - speech)


def add_room(speech, response, change=None):
    """Convolve; the strongest peak is time zero, the energy is one and the length is kept.

    `change` (a filter) runs after the alignment, so it can never move time zero.
    """
    direct = response[int(np.argmax(np.abs(response))):]
    if change:
        direct = change(direct)
    return signal.fftconvolve(speech, direct / np.sqrt(np.sum(direct ** 2)))[:len(speech)]


def through_codec(speech, codec, kbps, ffmpeg, resampling):
    """Encode and decode in memory. Returns 16 kHz samples, encoded bytes and samples over full scale."""
    settings = (resampling["passband"], resampling["stopband_attenuation_db"])
    rate, kind = codec["rate_hz"], codec["extension"]
    wave = resample(speech, RATE, rate, *settings)
    options = list(codec.get("options", [])) + (["-write_xing", "0"] if kind == "mp3" else [])
    if kind != "wav":
        options += ["-b:a", f"{kbps}k"]
    quiet = [ffmpeg, "-hide_banner", "-loglevel", "error"]
    container = "ogg" if kind == "opus" else kind
    encoded = subprocess.run(quiet + ["-f", "f32le", "-ar", str(rate), "-ac", "1", "-i", "pipe:0", "-map_metadata", "-1", "-fflags", "+bitexact",
                                      "-flags:a", "+bitexact", "-c:a", codec["encoder"], *options, "-f", container, "pipe:1"],
                             input=wave.astype(np.float32).tobytes(), check=True, capture_output=True, timeout=60).stdout
    decoded_rate = 48000 if kind == "opus" else rate  # Opus always decodes at 48 kHz.
    decoder = ["-c:a", "libgsm"] if kind == "gsm" else []
    raw = subprocess.run(quiet + ["-f", container, *decoder, "-i", "pipe:0", "-f", "f32le", "-ar", str(decoded_rate), "-ac", "1", "pipe:1"],
                         input=encoded, check=True, capture_output=True, timeout=60).stdout
    decoded = np.frombuffer(raw, dtype=np.float32).astype(np.float64)
    over = int((np.abs(wave) >= 1).sum() + (np.abs(decoded) >= 1).sum())
    return resample(decoded, decoded_rate, RATE, *settings), len(encoded), over


def high_pass(response, order, cutoff, rate=RATE):
    """Causal Butterworth high-pass for a room response."""
    return signal.sosfilt(signal.butter(order, cutoff, "highpass", fs=rate, output="sos"), response)


def low_pass(samples, cutoff, transition, attenuation, rate=RATE):
    """Linear-phase Kaiser low-pass (-6 dB at `cutoff`) without delay; the length is kept."""
    taps, beta = signal.kaiserord(attenuation, transition / (rate / 2))
    kernel = signal.firwin(taps | 1, cutoff, window=("kaiser", beta), fs=rate)
    return signal.oaconvolve(samples, kernel, mode="full")[len(kernel) // 2:][:len(samples)]


def align(samples, delay, length):
    """Remove a known constant delay and return exactly `length` samples."""
    kept = samples[delay:delay + length]
    return np.pad(kept, (0, length - len(kept)))


def envelope_match(before, after, rate=RATE):
    """Delay of `after` in ms and the correlation of the aligned 10 ms energy envelopes.

    The absolute correlation is used: a room response may invert the polarity.
    """
    lags = signal.correlation_lags(len(after), len(before))
    lag = int(lags[np.argmax(np.abs(signal.correlate(after, before, method="fft")))])
    a, b = before[max(-lag, 0):], after[max(lag, 0):]
    size = min(len(a), len(b))
    if size < rate // 10:
        return lag / rate * 1000, 0.0
    x, y = (np.sqrt(10 ** (frame_levels(s[:size], rate, 0.01)[0] / 10)) for s in (a, b))
    return lag / rate * 1000, float(np.corrcoef(x, y)[0, 1])
