"""Shared text, audio-measurement and statistics helpers for data analysis.

Measurements never modify files. Both corpora must go through the same functions.
"""
import csv
import math
import unicodedata

import numpy as np
import soundfile as sf

FRAME_SECONDS = 0.01
SILENCE_LEVELS_DB = (-40, -30)  # Relative to the loudest frame; two levels show sensitivity.
BANDWIDTH_DROP_DB = 60          # Bandwidth: highest frequency within this drop of the PSD peak.
PSD_SIZE = 2048


def normalize_text(text):
    """NFC, Turkish lower case, letters/digits/spaces only. Keeps â, î and û."""
    text = unicodedata.normalize("NFC", text or "")
    text = text.replace("I", "ı").replace("İ", "i").lower()
    text = text.replace("'", "").replace("\u2019", "")  # Paris'tedir -> paristedir
    return " ".join("".join(c if c.isalnum() else " " for c in text).split())


def dbfs(value):
    return 20 * math.log10(value) if value > 0 else -math.inf


def measure(path):
    """Return signal measurements for one file at its native sample rate."""
    info = sf.info(str(path))
    samples, rate = sf.read(str(path), dtype="float32", always_2d=True)
    mono = samples.mean(axis=1, dtype=np.float64)
    if not len(mono) or not np.isfinite(mono).all() or not np.any(mono):
        raise ValueError("empty, silent or non-finite audio")
    seconds = len(mono) / rate
    hop = round(rate * FRAME_SECONDS)
    framed = np.pad(mono, (0, -len(mono) % hop)).reshape(-1, hop)
    frames = np.sqrt((framed ** 2).mean(axis=1))
    result = {
        "format": info.format, "subtype": info.subtype, "sample_rate_hz": rate,
        "channels": samples.shape[1], "measured_duration_s": round(seconds, 4),
        "rms_dbfs": round(dbfs(float(np.sqrt((mono ** 2).mean()))), 3),
        "peak_dbfs": round(dbfs(float(np.abs(samples).max())), 3)}
    for level in SILENCE_LEVELS_DB:
        active = np.flatnonzero(frames >= frames.max() * 10 ** (level / 20))
        tag = f"{-level}db"
        result[f"leading_silence_s_{tag}"] = round(active[0] * FRAME_SECONDS, 3)
        result[f"trailing_silence_s_{tag}"] = round(
            max(seconds - (active[-1] + 1) * FRAME_SECONDS, 0), 3)
        result[f"active_speech_s_{tag}"] = round(min(len(active) * FRAME_SECONDS, seconds), 3)
    padded = np.pad(mono, (0, max(PSD_SIZE - len(mono), 0)))
    windows = np.lib.stride_tricks.sliding_window_view(padded, PSD_SIZE)[::PSD_SIZE // 2]
    psd = (np.abs(np.fft.rfft(windows * np.hanning(PSD_SIZE), axis=1)) ** 2).mean(axis=0)
    freqs = np.fft.rfftfreq(PSD_SIZE, 1 / rate)
    loud = np.flatnonzero(psd >= psd.max() * 10 ** (-BANDWIDTH_DROP_DB / 10))
    result["bandwidth_hz"] = round(float(freqs[loud[-1]]))
    result["rolloff99_hz"] = round(float(freqs[np.searchsorted(np.cumsum(psd), 0.99 * psd.sum())]))
    return result


def safe_measure(job):
    """Process-pool wrapper: an unreadable file is a finding, not a crash."""
    key, path = job
    try:
        return key, {**measure(path), "readable": True, "error": ""}
    except Exception as error:
        return key, {"readable": False, "error": type(error).__name__}


def describe(values):
    values = np.asarray([v for v in values if v is not None], dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        return None
    p5, p25, median, p75, p95 = np.percentile(values, [5, 25, 50, 75, 95])
    std = float(values.std(ddof=1)) if len(values) > 1 else 0.0
    numbers = {"mean": values.mean(), "std": std, "min": values.min(), "p5": p5, "p25": p25,
               "median": median, "p75": p75, "p95": p95, "max": values.max()}
    return {"n": len(values), **{k: round(float(v), 4) for k, v in numbers.items()}}


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for row in rows for k in row))
    temporary = path.with_name(path.name + ".part")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def band_share_db(path, low=6500, high=8000):
    """Mean PSD of low..high relative to 0..high in dB. Comparable across sample rates."""
    samples, rate = sf.read(str(path), dtype="float32", always_2d=True)
    mono = samples.mean(axis=1, dtype=np.float64)
    size = 2 * round(rate * 0.032)  # Same 64 ms window at every sample rate.
    padded = np.pad(mono, (0, max(size - len(mono), 0)))
    windows = np.lib.stride_tricks.sliding_window_view(padded, size)[::size // 2]
    psd = (np.abs(np.fft.rfft(windows * np.hanning(size), axis=1)) ** 2).mean(axis=0)
    freqs = np.fft.rfftfreq(size, 1 / rate)
    band, whole = psd[(freqs >= low) & (freqs < high)].mean(), psd[freqs < high].mean()
    return 10 * math.log10(max(band, 1e-20) / max(whole, 1e-20))
