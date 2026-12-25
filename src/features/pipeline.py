"""Waveform in, features out. The input is a waveform and its rate, never a label or a source."""
import hashlib
import json
from pathlib import Path

import numpy as np
import yaml

from .cepstrum import delta, lfcc, mfcc
from .filterbanks import log_energies, triangular_filters
from .lpc import RESIDUAL_STATISTICS, lpc, residual_statistics
from .stft import stft

DEFAULT = Path(__file__).resolve().parents[2] / "configs" / "features.yaml"
GROUPS = ("F1", "F2", "F3", "F4", "F5", "F6", "F7")


def load_config(path=DEFAULT):
    config = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    config["config_hash"] = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:16]
    return config


def feature_names(config):
    """Column names of the full vector (F7), in storage order."""
    n = config["cepstrum"]["coefficients"]
    frame_names = [f"{kind}_{part}_c{i:02d}" for kind in ("mfcc", "lfcc") for part in ("static", "delta", "delta2") for i in range(n)]
    frame_names += [f"lpc_a{i:02d}" for i in range(1, config["lpc"]["order"] + 1)]
    frame_names += [f"lpc_{name}" for name in RESIDUAL_STATISTICS]
    # Each block (MFCC, LFCC, LPC, residual) stores all means, then all standard deviations.
    blocks = [[f for f in frame_names if f.startswith(p)] for p in ("mfcc", "lfcc", "lpc_a")]
    blocks.append([f"lpc_{name}" for name in RESIDUAL_STATISTICS])
    return [f"{name}_{stat}" for block in blocks for stat in ("mean", "std") for name in block]


def is_energy_related(name):
    """C0 (static and dynamic) and the residual energy follow the signal level or its changes."""
    return "_c00_" in name or name.startswith("lpc_log_residual_energy")


def select_columns(names, group, exclude_energy=False):
    """Column indices of one feature group, in storage order."""
    residual = tuple(f"lpc_{s}" for s in RESIDUAL_STATISTICS)
    rules = {"F1": lambda n: n.startswith("mfcc_static"), "F2": lambda n: n.startswith("mfcc"),
             "F3": lambda n: n.startswith("lfcc_static"), "F4": lambda n: n.startswith("lfcc"),
             "F5": lambda n: n.startswith("lpc_a"), "F6": lambda n: n.startswith(residual), "F7": lambda n: True}
    return [i for i, n in enumerate(names) if rules[group](n) and not (exclude_energy and is_energy_related(n))]


def aggregate(values):
    """Mean and population standard deviation over frames."""
    return np.concatenate([values.mean(axis=0), values.std(axis=0)])


def analyse(samples, rate, config):
    """Frame-level results; used by the vector below and by the figures."""
    s = config["stft"]
    if rate != s["rate_hz"]:
        raise ValueError(f"expected {s['rate_hz']} Hz audio, got {rate}")
    transform = stft(samples, rate, s["frame_length"], s["frame_shift"], s["fft_size"])
    prediction = lpc(samples, rate, s["frame_length"], s["frame_shift"], config["lpc"])
    m = config["log_mel"]
    weights = triangular_filters(transform.frequencies, m["filters"], m["low_hz"], m["high_hz"], "mel")
    return {"stft": transform, "mfcc": mfcc(transform, config["cepstrum"]), "lfcc": lfcc(transform, config["cepstrum"]),
            "lpc": prediction, "log_mel": log_energies(transform.power, weights, m["log_floor"])}


def classical_vector(frames, config):
    parts, half = [], config["delta"]["half_window"]
    for kind in ("mfcc", "lfcc"):
        first = delta(frames[kind], half)
        parts.append(aggregate(np.concatenate([frames[kind], first, delta(first, half)], axis=1)))
    prediction = frames["lpc"]
    if not prediction.valid.any():
        raise ValueError("no frame is loud and stable enough for LPC")
    parts.append(aggregate(prediction.polynomial[prediction.valid, 1:]))
    parts.append(aggregate(residual_statistics(prediction)))
    return np.concatenate(parts)


def extract(samples, rate, config):
    """Return (classical vector, log-Mel matrix (frames, 80) as float32, frame counts)."""
    frames = analyse(samples, rate, config)
    prediction = frames["lpc"]
    counts = {"frames": len(prediction.valid), "lpc_silent_frames": int(prediction.silent.sum()),
              "lpc_unstable_frames": int(prediction.unstable.sum())}
    return classical_vector(frames, config), frames["log_mel"].astype(np.float32), counts
