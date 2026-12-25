"""One preprocessing chain for every recording, at training and at inference.

decode -> mono -> 16 kHz -> speech bounds -> trim -> active-level gain -> float32

The functions receive audio and settings only. They never receive a label, a source or
a generator, so an unknown recording is treated exactly like a training recording.
"""
from dataclasses import dataclass
from functools import lru_cache
import math

import numpy as np
from scipy import signal
import soundfile as sf


@dataclass
class Result:
    samples: np.ndarray  # float32, mono, at the target rate
    rate: int
    info: dict


def to_db(value):
    return 20 * math.log10(value) if value > 0 else -math.inf


@lru_cache(maxsize=16)
def _filter(up, down, rate, target, passband, attenuation):
    """Unit-gain Kaiser low-pass; stops at the lower Nyquist. SciPy applies the factor `up`."""
    common, nyquist = rate * up, min(rate, target) / 2
    taps, beta = signal.kaiserord(attenuation, (1 - passband) * nyquist / (common / 2))
    return signal.firwin(taps | 1, (1 + passband) / 2 * nyquist, window=("kaiser", beta), fs=common)


def resample(samples, rate, target, passband=0.95, attenuation=80.0):
    """Anti-aliased polyphase resampling. Creates no content above the old Nyquist."""
    if rate == target:
        return samples
    common = math.gcd(rate, target)
    up, down = target // common, rate // common
    return signal.resample_poly(samples, up, down, window=_filter(up, down, rate, target, passband, attenuation))


def frame_levels(samples, rate, frame_seconds):
    """RMS level in dB of consecutive frames (the last one is zero padded)."""
    hop = round(rate * frame_seconds)
    framed = np.pad(samples, (0, -len(samples) % hop)).reshape(-1, hop)
    return 10 * np.log10((framed ** 2).mean(axis=1) + 1e-20), hop


def activity(levels, settings):
    """Active-frame mask and threshold in dB.

    T = min(max(Lmax - range_db, N + noise_margin_db), Lmax - min_range_db)
    N is a low percentile of the frame levels. A run shorter than `min_run_frames` is a
    click, unless it lies within `max_gap_frames` of accepted speech: a final "t" or "k"
    is a short burst after a closure. Without any longer run the plain mask is kept.
    """
    top = levels.max()
    noise = np.percentile(levels, settings["noise_percentile"])
    threshold = min(max(top - settings["range_db"], noise + settings["noise_margin_db"]),
                    top - settings["min_range_db"])
    mask = levels >= threshold
    edges = np.flatnonzero(np.diff(np.concatenate([[0], mask.astype(int), [0]])))
    runs = list(zip(edges[::2], edges[1::2]))
    accepted = [stop - start >= settings["min_run_frames"] for start, stop in runs]
    for order in (range(1, len(runs)), range(len(runs) - 2, -1, -1)):  # Forward, then backward.
        for i in order:
            j = i - 1 if order.step > 0 else i + 1
            gap = runs[max(i, j)][0] - runs[min(i, j)][1]
            if accepted[j] and gap <= settings["max_gap_frames"]:
                accepted[i] = True
    keep = np.zeros_like(mask)
    for (start, stop), good in zip(runs, accepted):
        keep[start:stop] = good
    return (keep if keep.any() else mask), float(threshold)


def preprocess_waveform(samples, rate, config):
    """Apply the chain to samples of shape (n,) or (n, channels)."""
    samples = np.asarray(samples, dtype=np.float64)
    channels = 1 if samples.ndim == 1 else samples.shape[1]
    if not samples.size or not np.isfinite(samples).all():
        raise ValueError("empty or non-finite audio")
    clipped = int((np.abs(samples) >= config["clipping"]["input_full_scale"]).sum())
    mono = samples if samples.ndim == 1 else samples.mean(axis=1)
    target = config["target_rate_hz"]
    settings = config["resampling"]
    wave = resample(mono, rate, target, settings["passband"], settings["stopband_attenuation_db"])
    levels, hop = frame_levels(wave, target, config["activity"]["frame_seconds"])
    if levels.max() < config["activity"]["min_peak_frame_dbfs"]:
        raise ValueError("no signal above the minimum level")
    mask, threshold = activity(levels, config["activity"])
    first, last = np.flatnonzero(mask)[[0, -1]]
    margin = round(config["trim"]["max_edge_seconds"] * target)
    start = max(first * hop - margin, 0)
    stop = min((last + 1) * hop + margin, len(wave))
    active = 10 * math.log10(np.mean(10 ** (levels[mask] / 10)))
    trimmed = wave[start:stop]
    peak = to_db(float(np.abs(trimmed).max()))
    wanted = config["level"]["active_rms_dbfs"] - active
    allowed = config["level"]["peak_limit_dbfs"] - peak
    gain = min(wanted, allowed)
    output = (trimmed * 10 ** (gain / 20)).astype(np.float32)
    return Result(output, target, {
        "input_rate_hz": rate, "input_channels": channels, "input_samples_at_full_scale": clipped,
        "original_duration": len(mono) / rate, "processed_duration": len(output) / target,
        "trimmed_start_s": start / target, "trimmed_end_s": (len(wave) - stop) / target,
        "speech_start_s": first * hop / target, "speech_end_s": min((last + 1) * hop, len(wave)) / target,
        "activity_threshold_db": threshold, "activity_threshold_below_peak_db": float(levels.max()) - threshold,
        "active_rms_in_dbfs": active, "applied_gain_db": gain, "peak_limited": bool(allowed < wanted),
        "level_shortfall_db": max(wanted - allowed, 0.0), "active_rms_out_dbfs": active + gain,
        "preprocessing_version": config["version"], "config_fingerprint": config["fingerprint"]})


def preprocess_file(path, config):
    samples, rate = sf.read(str(path), dtype="float64", always_2d=True)
    return preprocess_waveform(samples, rate, config)
