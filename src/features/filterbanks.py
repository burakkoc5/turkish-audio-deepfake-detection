"""Triangular filter banks with Mel or linear spacing."""
import numpy as np


def hz_to_mel(hz):
    return 2595 * np.log10(1 + np.asarray(hz, dtype=float) / 700)


def mel_to_hz(mel):
    return 700 * (10 ** (np.asarray(mel, dtype=float) / 2595) - 1)


def filter_edges(count, low, high, scale):
    """count + 2 edge frequencies in Hz, equally spaced on the chosen scale."""
    if scale == "mel":
        return mel_to_hz(np.linspace(hz_to_mel(low), hz_to_mel(high), count + 2))
    if scale == "linear":
        return np.linspace(low, high, count + 2)
    raise ValueError(f"unknown scale: {scale}")


def triangular_filters(frequencies, count, low, high, scale):
    """Weights of shape (count, bins): unit peak, linear in Hz between the edges."""
    edges = filter_edges(count, low, high, scale)
    left, centre, right = edges[:-2, None], edges[1:-1, None], edges[2:, None]
    weights = np.maximum(0, np.minimum((frequencies - left) / (centre - left), (right - frequencies) / (right - centre)))
    if not (weights.sum(axis=1) > 0).all():
        raise ValueError("a filter contains no FFT bin")
    return weights


def log_energies(power, weights, floor):
    """ln(max(sum_k H[m, k] P[t, k], floor))."""
    return np.log(np.maximum(power @ weights.T, floor))
